"""Tune-on-tuning-seeds / report-on-fresh-seeds selection within a protocol cell (audit M6) and grid-edge warnings (B2)."""
from __future__ import annotations
import json
import numpy as np
from collections import defaultdict


def hp_label(rec) -> str:
    parts = [f"lr={rec['lr']:g}"]
    if rec.get("aux_lr") is not None:
        parts.append(f"aux_lr={rec['aux_lr']:g}")
    parts.append(f"wd={rec['wd']:g}")
    parts.append(f"betas={tuple(rec['betas'])}")
    if rec.get("opt_extra"):
        parts.append(json.dumps(rec["opt_extra"], sort_keys=True))
    return " ".join(parts)


def edge_warnings(optimizer: str, best_hp: dict, candidates: list[dict]) -> list[str]:
    """Warn when a tuned hyperparameter's best value is the smallest or largest tried (post-hoc: the optimum may lie
    outside the grid, so the optimizer may be under-tuned).  Only hps that take >= 3 distinct values are checked
    (with 2 values every value is an edge)."""
    out = []
    for k in sorted({k for c in candidates for k in c}):
        vals = sorted({c[k] for c in candidates if c.get(k) is not None and isinstance(c.get(k), (int, float))})
        if len(vals) >= 3 and best_hp.get(k) in (vals[0], vals[-1]):
            side = "lowest" if best_hp[k] == vals[0] else "highest"
            out.append(f"{optimizer}: best {k}={best_hp[k]:g} is the {side} of {len(vals)} values tried "
                       f"({vals[0]:g}..{vals[-1]:g}); the optimum may lie outside the grid, so the optimizer may be under-tuned")
    return out


def _hp_numeric(r) -> dict:
    d = {"lr": r["lr"], "aux_lr": r.get("aux_lr"), "wd": r["wd"]}
    for k, v in (r.get("opt_extra") or {}).items():
        if k != "scaler_init":
            d["x." + k] = v
    return d


def select_for_cell(recs, tune_seeds=None, report_seeds=None) -> dict:
    """recs: records of ONE cell.  Returns {optimizer: info} with
       best_hp_id, label, tune_seeds, report_seeds, in_sample, n_candidates, tune_loss (mean val over tuning seeds,
       optimistic), report_runs (the best hp's runs on report seeds), warnings.
    Seed roles: given explicitly, or inferred per optimizer: tuning seeds = seeds run for >= 2 hp candidates (the grid
    seeds), report seeds = other seeds of the selected hp.  With no fresh seeds the report falls back to the tuning seeds
    and is flagged in_sample=True (optimistic: winner's curse, audit M6)."""
    out = {}
    for o in sorted({r["optimizer"] for r in recs}):
        rs = [r for r in recs if r["optimizer"] == o]
        by_hp = defaultdict(dict)
        for r in rs:
            by_hp[r["hp_id"]][r["seed"]] = r
        warns = []
        if tune_seeds is not None:
            ts = set(tune_seeds)
        else:
            cnt = defaultdict(int)
            for hp, d in by_hp.items():
                for s in d:
                    cnt[s] += 1
            ts = {s for s, c in cnt.items() if c >= 2} if len(by_hp) > 1 else {r["seed"] for r in rs}
        cands = {hp: {s: r for s, r in d.items() if s in ts} for hp, d in by_hp.items()}
        cands = {hp: d for hp, d in cands.items() if d}
        full = max((len(d) for d in cands.values()), default=0)
        short = [hp for hp, d in cands.items() if len(d) < full]
        if short:
            warns.append(f"{len(short)} candidate(s) lack some tuning seeds and were excluded from selection")
            cands = {hp: d for hp, d in cands.items() if len(d) == full}
        if not cands:
            out[o] = dict(best_hp_id=None, warnings=warns + ["no candidate with tuning-seed runs"]); continue
        score = {hp: float(np.mean([r["loss"] for r in d.values()])) for hp, d in cands.items()}
        best = min(score, key=score.get)
        tune_used = sorted(next(iter(cands.values())))
        if report_seeds is not None:
            rseeds = set(report_seeds)
        else:
            rseeds = set(by_hp[best]) - set(tune_used)
        report_runs = [by_hp[best][s] for s in sorted(rseeds) if s in by_hp[best]]
        in_sample = False
        if len(by_hp) == 1:
            report_runs = [by_hp[best][s] for s in sorted(by_hp[best])]
        elif not report_runs:
            in_sample = True
            report_runs = [by_hp[best][s] for s in tune_used]
            warns.append("no fresh report seeds for the selected config: selection and reporting use the SAME seeds, so the "
                         "reported loss is optimistically biased (winner's curse). Run the 'final' stage on disjoint seeds.")
        elif report_seeds is not None and len(report_runs) < len(rseeds):
            warns.append(f"selected config has runs for only {len(report_runs)} of {len(rseeds)} requested report seeds")
        cand_hps = [_hp_numeric(next(iter(d.values()))) for d in cands.values()]
        warns += edge_warnings(o, _hp_numeric(next(iter(cands[best].values()))), cand_hps)
        out[o] = dict(best_hp_id=best, label=hp_label(next(iter(cands[best].values()))), tune_seeds=tune_used,
                      report_seeds=sorted(r["seed"] for r in report_runs), in_sample=in_sample, n_candidates=len(cands),
                      tune_loss=score[best], report_runs=report_runs, grid=cands, warnings=warns)
    return out
