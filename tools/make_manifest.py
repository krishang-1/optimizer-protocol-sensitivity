#!/usr/bin/env python3
"""Expand a YAML/JSON study design into manifest.jsonl (one run spec per line).

Design schema (see README_CLOUD.md / examples/design_example.yaml):

  name: my-study
  shuffle_seed: 0            # stable pseudo-random order (spreads cost over shards); null = design order
  base: {...}                # fields shared by every run (model, batch_size, eval_every, wd, betas, ...)
  stages:
    tune:
      optimizers:
        adamw: {grid: {lr: [...], wd: [...]}, fixed: {betas: [0.9, 0.95]}}
        muon:  {candidates: [{lr: .., aux_lr: ..}, ...]}
      factors: {schedule: [cosine, wsd]}   # protocol factors, full cartesian product
      budgets: [2.0e7]                     # token budgets (-> token_budget)
      seeds: [0]
    final:
      from_stage: tune
      select: {metric: final_val_loss, mode: min, group_by: [optimizer], at_budget: max}
      seeds: [1, 2, 3]
      budgets: [1.0e8]                     # optional; default keeps the tuned budget

Manifest lines are PURE specs (the real optstudy rejects unknown keys such as run_id/stage). The run_id of each line is
optstudy.run.run_id_of(spec) when optstudy is importable (so ids equal the result file names the runner writes), and
is recorded together with the stage in the sidecar <out>.index.json; merge/shard tools read ids from that sidecar.
Without optstudy a fallback sha1 id is used (loudly flagged). Identical specs always get identical ids, independent of
ordering, so resuming/merging across sessions is safe.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import (get_dotted, get_id_fn, load_structured, load_throughput, make_run_id,  # noqa: E402
                    write_index, write_manifest)

ID_MODE = "auto"
_TUNABLE = ("lr", "aux_lr", "wd", "grad_clip", "warmup_frac")

_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _coerce(o):
    """PyYAML (YAML 1.1) reads 3e-4 / 2.0e7 as *strings*; turn numeric-looking strings into numbers."""
    if isinstance(o, str) and _NUM.match(o.strip()):
        f = float(o)
        return int(f) if re.fullmatch(r"[+-]?\d+", o.strip()) else f
    if isinstance(o, list):
        return [_coerce(x) for x in o]
    if isinstance(o, dict):
        return {k: _coerce(v) for k, v in o.items()}
    return o


REQUIRED = ("optimizer", "lr", "seed", "token_budget")
RECOMMENDED = ("wd", "schedule", "warmup_frac", "final_lr_frac", "batch_size", "model", "eval_every")


def _as_budget(b):
    return int(b) if isinstance(b, (int, float)) and float(b).is_integer() else b


def _product(d: dict) -> list[dict]:
    if not d:
        return [{}]
    keys = list(d)
    vals = []
    for k in keys:
        v = d[k]
        vals.append(v if isinstance(v, list) else [v])
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def _candidates(opt_cfg: dict) -> list[dict]:
    opt_cfg = opt_cfg or {}
    fixed = opt_cfg.get("fixed", {})
    out = []
    if "grid" in opt_cfg:
        out += [{**fixed, **c} for c in _product(opt_cfg["grid"])]
    if "candidates" in opt_cfg:
        out += [{**fixed, **c} for c in opt_cfg["candidates"]]
    if not out:
        out = [dict(fixed)]
    return out


def expand_stage(design: dict, stage: str) -> list[dict]:
    """Expand a non-selection stage (explicit optimizers x candidates x factors x budgets x seeds)."""
    st = design["stages"][stage]
    base = design.get("base", {})
    budgets = st.get("budgets") or [base.get("token_budget")]
    seeds = st.get("seeds", [0])
    factors = _product(st.get("factors", {}))
    specs = []
    for opt, ocfg in st["optimizers"].items():
        # per-optimizer `budgets` (e.g. from the equal-time report: each optimizer's own token budget for an equal-wall-clock rerun)
        obudgets = (ocfg or {}).get("budgets") or budgets
        for cand in _candidates(ocfg):
            for fac in factors:
                for b in obudgets:
                    for seed in seeds:
                        s = {**base, **fac, **cand, "optimizer": opt, "token_budget": _as_budget(b),
                             "seed": seed, "stage": stage}
                        s["run_id"] = make_run_id(s, ID_MODE)
                        specs.append(s)
    return specs


def _metric(res: dict, key: str):
    v = get_dotted(res, key)
    if v is None:
        v = get_dotted(res, "summary." + key)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def select_best(design: dict, stage: str, results_dir: Path, tuned: list[dict],
                allow_missing: bool = False):
    """Pick best config per group from the tuning stage's results. Returns (final_specs, report)."""
    st = design["stages"][stage]
    sel = st.get("select", {})
    metric = sel.get("metric", "final_val_loss")
    mode = sel.get("mode", "min")
    group_by = sel.get("group_by", ["optimizer"])
    agg = sel.get("seed_agg", "mean")
    at_budget = sel.get("at_budget", "max")
    src = st["from_stage"]
    src_cfg = design["stages"][src]

    ignore = {"seed", "run_id", "stage"}
    scores: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    cfg_of: dict[str, dict] = {}
    n_missing = n_failed = n_diverged = 0
    for s in tuned:
        p = results_dir / f"{s['run_id']}.json"
        if not p.exists():
            n_missing += 1
            continue
        try:
            res = json.loads(p.read_text())
        except json.JSONDecodeError:
            n_failed += 1
            continue
        status = str(res.get("status", "ok")).lower()
        cfg = {k: x for k, x in s.items() if k not in ignore}
        ck = json.dumps(cfg, sort_keys=True)
        if status == "diverged":
            # a diverged run is a legitimate (terminal) outcome: it scores worst for this candidate
            v = math.inf if mode == "min" else -math.inf
            n_diverged += 1
        elif status not in ("complete", "completed", "done", "ok"):
            n_failed += 1
            continue
        else:
            v = _metric(res, metric)
            if v is None:
                n_failed += 1
                continue
        cfg_of[ck] = cfg
        scores[tuple(cfg.get(g) for g in group_by)][ck].append(v)
    if (n_missing or n_failed) and not allow_missing:
        raise SystemExit(f"stage '{stage}': {n_missing} tuning runs missing and {n_failed} failed/non-finite in "
                         f"{results_dir}. Finish/merge them first, or pass --allow-missing.")

    report = {"metric": metric, "mode": mode, "groups": {}, "warnings": [], "n_diverged_candidates": n_diverged}
    chosen = []
    # choose budget level to compare at
    for gkey, cfgs in scores.items():
        budgets = sorted({cfg_of[ck]["token_budget"] for ck in cfgs})
        ab = max(budgets) if at_budget == "max" else (min(budgets) if at_budget == "min" else at_budget)
        cands = {ck: vs for ck, vs in cfgs.items() if cfg_of[ck]["token_budget"] == ab}
        if not cands:
            raise SystemExit(f"group {gkey}: no tuning results at budget {ab}")
        f = (lambda vs: sum(vs) / len(vs)) if agg == "mean" else (lambda vs: sorted(vs)[len(vs) // 2])
        ranked = sorted(cands.items(), key=lambda kv: f(kv[1]), reverse=(mode == "max"))
        best_ck, best_vs = ranked[0]
        if not math.isfinite(f(best_vs)):
            raise SystemExit(f"group {gkey}: every tuning candidate diverged; widen/lower the lr grid")
        best = cfg_of[best_ck]
        gname = "/".join(map(str, gkey))
        report["groups"][gname] = {"best_run_config": best, "score": f(best_vs), "n_seeds": len(best_vs),
                                   "n_candidates": len(ranked), "at_budget": ab,
                                   "top3": [{"score": (f(v) if math.isfinite(f(v)) else None), "cfg": cfg_of[k]}
                                            for k, v in ranked[:3]]}
        # edge-of-grid warning for every tuned dimension (grid AND candidates; audit B2: a best value on the edge of the
        # swept range means the optimum may lie outside it, i.e. the optimizer may be under-tuned)
        opt = best["optimizer"]
        for p in sorted({k for ck in cands for k in cfg_of[ck] if k in _TUNABLE or k.startswith("opt_extra")}):
            vals = sorted({cfg_of[ck].get(p) for ck in cands if isinstance(cfg_of[ck].get(p), (int, float))
                           and not isinstance(cfg_of[ck].get(p), bool)})
            if len(vals) > 2 and best.get(p) in (vals[0], vals[-1]):
                report["warnings"].append(f"{gname}: best {p}={best.get(p)} is at the edge of the swept range "
                                          f"{vals[0]}..{vals[-1]} -> extend the grid before trusting it")
        if len(ranked) > 1 and abs(f(ranked[0][1]) - f(ranked[1][1])) < 1e-12:
            report["warnings"].append(f"{gname}: tie between top-2 configs; picked first deterministically")
        chosen.append(best)

    seeds = st.get("seeds", [0])
    budgets = st.get("budgets")
    specs = []
    for best in chosen:
        for b in (budgets or [best["token_budget"]]):
            for seed in seeds:
                s = {**best, "token_budget": _as_budget(b), "seed": seed, "stage": stage}
                s["run_id"] = make_run_id(s, ID_MODE)
                specs.append(s)
    return specs, report


def build(design: dict, stages: list[str], results_dir: Path | None, allow_missing=False):
    allspecs: list[dict] = []
    reports = {}
    cache: dict[str, list[dict]] = {}

    def get(stage):
        if stage in cache:
            return cache[stage]
        st = design["stages"][stage]
        if "from_stage" in st:
            if results_dir is None:
                raise SystemExit(f"stage '{stage}' needs stage-1 results: pass --results DIR (merged results)")
            tuned = get(st["from_stage"])
            cache[stage], reports[stage] = select_best(design, stage, results_dir, tuned, allow_missing)
        else:
            cache[stage] = expand_stage(design, stage)
        return cache[stage]

    for stg in stages:
        allspecs += get(stg)
    # dedupe identical run_ids
    seen, uniq, dups = set(), [], 0
    for s in allspecs:
        if s["run_id"] in seen:
            dups += 1
            continue
        seen.add(s["run_id"])
        uniq.append(s)
    return uniq, reports, dups


def order(specs: list[dict], shuffle_seed) -> list[dict]:
    if shuffle_seed is None:
        return specs
    return sorted(specs, key=lambda s: hashlib.sha1(f"{shuffle_seed}:{s['run_id']}".encode()).hexdigest())


def balance(specs: list[dict], nshards: int, tps: dict[str, float]) -> list[dict]:
    """Reorder so that `index mod N` yields cost-balanced, equal-cardinality shards (LPT greedy)."""
    def cost(s):
        t = tps.get(s["optimizer"])
        if not t:
            raise SystemExit(f"--balance needs throughput for optimizer '{s['optimizer']}'")
        return float(s["token_budget"]) / t
    n = len(specs)
    cap = [n // nshards + (1 if i < n % nshards else 0) for i in range(nshards)]
    load = [0.0] * nshards
    bins: list[list[dict]] = [[] for _ in range(nshards)]
    for s in sorted(specs, key=lambda s: (-cost(s), s["run_id"])):
        k = min((i for i in range(nshards) if len(bins[i]) < cap[i]), key=lambda i: (load[i], i))
        bins[k].append(s)
        load[k] += cost(s)
    out = [None] * n
    for k, b in enumerate(bins):
        for j, s in enumerate(b):
            out[j * nshards + k] = s
    assert all(o is not None for o in out)
    return out


def dry_run_report(specs: list[dict]) -> str:
    lines = [f"total runs: {len(specs)}"]
    by = Counter((s.get("stage"), s["optimizer"]) for s in specs)
    tok = defaultdict(float)
    for s in specs:
        tok[(s.get("stage"), s["optimizer"])] += float(s["token_budget"])
    lines.append(f"{'stage':<10}{'optimizer':<16}{'runs':>6}{'tokens(total)':>18}")
    for (stg, opt), c in sorted(by.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        lines.append(f"{str(stg):<10}{opt:<16}{c:>6}{tok[(stg, opt)]:>18.3e}")
    by_stage = Counter(s.get("stage") for s in specs)
    lines.append("per stage: " + ", ".join(f"{k}={v}" for k, v in sorted(by_stage.items(), key=str)))
    lines.append(f"all tokens: {sum(tok.values()):.3e}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("design")
    ap.add_argument("--stage", default="all", help="stage name, comma list, or 'all' (design order)")
    ap.add_argument("--results", help="merged results dir holding stage-1 <run_id>.json (for selection stages)")
    ap.add_argument("--out", default="manifest.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="print counts per stage/optimizer, write nothing")
    ap.add_argument("--allow-missing", action="store_true", help="select best config even if some tuning runs are missing")
    ap.add_argument("--balance", type=int, metavar="N", help="order runs so index mod N is cost-balanced (needs --throughput)")
    ap.add_argument("--throughput", help="json {optimizer: tokens_per_s} (from the notebook benchmark)")
    ap.add_argument("--keep-meta", action="store_true",
                    help="embed run_id/stage keys in manifest lines (the real optstudy REJECTS unknown keys; default: "
                         "pure specs + <out>.index.json sidecar holding run_id/stage per line)")
    ap.add_argument("--corpus", help="corpus .npz snapshot: its fingerprint is pinned into every spec (`data_fingerprint`, hence into every run id) "
                                     "and token budgets are checked against its train size (build it with tools/build_corpus.py)")
    ap.add_argument("--allow-unpinned-data", action="store_true", help="development only: do not pin a corpus fingerprint")
    ap.add_argument("--no-lint", action="store_true", help="do not abort on design-lint errors (they are still printed)")
    ap.add_argument("--allow-small-eval", action="store_true", help="allow eval_seqs < 512")
    ap.add_argument("--id-mode", choices=["auto", "real", "fallback"], default="auto",
                    help="run_id source: real = optstudy.run.run_id_of (matches runner's result filenames)")
    a = ap.parse_args(argv)
    global ID_MODE
    ID_MODE = a.id_mode
    id_source = get_id_fn(a.id_mode)[1]

    design = _coerce(load_structured(a.design))
    all_stages = list(design["stages"])
    stages = all_stages if a.stage == "all" else a.stage.split(",")
    for s in stages:
        if s not in design["stages"]:
            raise SystemExit(f"unknown stage {s}; have {all_stages}")
    if a.stage == "all" and any("from_stage" in design["stages"][s] for s in stages) and not a.results:
        # staged design without results: only emit the non-selection stages
        stages = [s for s in stages if "from_stage" not in design["stages"][s]]
        print(f"note: no --results given, emitting only independent stages {stages}", file=sys.stderr)

    import lint_design
    info = None
    if a.corpus:
        info = common.corpus_info(a.corpus)
        pinned = design.setdefault("base", {}).get("data_fingerprint")
        if pinned is not None and pinned != info["fingerprint"]:
            raise SystemExit(f"design pins data_fingerprint={pinned} but {a.corpus} has {info['fingerprint']}")
        design["base"]["data_fingerprint"] = info["fingerprint"]
        print(f"corpus {a.corpus}: fingerprint {info['fingerprint']}, train {info['train_tokens']:,} tokens "
              f"(budget check against epochs_allowed), val {info['val_tokens']:,}, test {info['test_tokens']:,}")
    elif not a.allow_unpinned_data and "data_fingerprint" not in design.get("base", {}):
        raise SystemExit("no --corpus given: the data fingerprint would not be part of the run ids, so sessions could silently use "
                         "different corpora (audit B1). Pass --corpus corpus.npz (tools/build_corpus.py) or --allow-unpinned-data for development.")
    errs, warns = lint_design.lint(design, info, a.allow_small_eval)
    for w_ in warns:
        print(f"WARNING[lint] {w_}", file=sys.stderr)
    for e_ in errs:
        print(f"ERROR[lint] {e_}", file=sys.stderr)
    if errs and not a.no_lint:
        raise SystemExit(f"design lint failed with {len(errs)} error(s); fix the design or pass --no-lint")

    specs, reports, dups = build(design, stages, Path(a.results) if a.results else None, a.allow_missing)
    for s in specs:
        miss = [k for k in REQUIRED if k not in s]
        if miss:
            raise SystemExit(f"run {s['run_id']} lacks required fields {miss}")
    spec_errs = lint_design.check_specs(specs, info, a.allow_small_eval)
    if spec_errs:
        for e_ in spec_errs:
            print(f"ERROR[lint] {e_}", file=sys.stderr)
        if not a.no_lint:
            raise SystemExit(f"{len(spec_errs)} generated run(s) violate the budget/eval rules; see above")
    miss_rec = sorted({k for s in specs for k in RECOMMENDED if k not in s})
    if miss_rec:
        print(f"warning: no run sets {miss_rec} (relying on optstudy defaults)", file=sys.stderr)
    if dups:
        print(f"warning: dropped {dups} duplicate (identical-spec) runs", file=sys.stderr)

    specs = order(specs, design.get("shuffle_seed", 0))
    if a.balance:
        if not a.throughput:
            raise SystemExit("--balance requires --throughput")
        specs = balance(specs, a.balance, load_throughput(a.throughput))

    print(dry_run_report(specs))
    for stg, rep in reports.items():
        for w in rep["warnings"]:
            print(f"WARNING[{stg}] {w}", file=sys.stderr)
    if a.dry_run:
        return 0
    write_manifest(a.out, specs, keep_meta=a.keep_meta)
    write_index(a.out, specs, id_source, {"design": str(a.design)})
    print(f"run_id source: {id_source}")
    if reports:
        Path(str(a.out) + ".selection.json").write_text(json.dumps(reports, indent=2, sort_keys=True))
    print(f"wrote {a.out} ({len(specs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
