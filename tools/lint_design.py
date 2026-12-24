#!/usr/bin/env python3
"""Design linter: refuse designs that cannot support a fair optimizer comparison (audit B2, B3, M6).

Errors (exit 1):
  E-count   optimizers of a tuning stage have different numbers of candidates
  E-dims    optimizers do not tune the same dimensions (e.g. Muon gets lr x aux_lr, AdamW only lr) or the same number of
            values per dimension
  E-eval    eval_seqs < 512 (a few KB of validation text makes selection overfit the eval windows)
  E-epochs  a token budget exceeds epochs_allowed x train tokens of the corpus (needs --corpus)
  E-seeds   a selection stage reuses tuning seeds as report seeds
  E-lr      an optimizer has no `lr` dimension
Warnings: fewer than 3 values for a tuned dimension (a grid-edge optimum cannot be detected), < 5 report seeds, no data
fingerprint pinned.
The post-hoc half (is the selected value on a grid edge?) lives in make_manifest.select_best and in the analysis report.

    python tools/lint_design.py design.yaml [--corpus corpus.npz] [--allow-small-eval]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

MIN_EVAL_SEQS = 512
TUNE_DIMS_NOTE = ("every optimizer needs the same tuning dimensions: lr, aux_lr (AdamW: the lr of the embedding/head/norm group "
                  "that Muon/SOAP also route away from the matrix optimizer) and wd, whichever of these the design tunes for any of them")


def stage_candidates(design: dict, stage: str):
    from make_manifest import _candidates
    st = design["stages"][stage]
    return {o: _candidates(c) for o, c in st["optimizers"].items()}


def dims_of(cands: list[dict]) -> dict[str, list]:
    """tuned dimensions of one optimizer: key -> sorted distinct values (only keys taking > 1 value)."""
    keys = sorted({k for c in cands for k in c})
    out = {}
    for k in keys:
        vals = []
        for c in cands:
            v = c.get(k)
            if v not in vals:
                vals.append(v)
        if len(vals) > 1:
            out[k] = vals
    return out


def lint(design: dict, corpus: dict | None = None, allow_small_eval: bool = False) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    base = design.get("base", {})
    for sname, st in design["stages"].items():
        if "from_stage" in st:
            src = design["stages"][st["from_stage"]]
            overlap = set(st.get("seeds", [0])) & set(src.get("seeds", [0]))
            if overlap:
                errors.append(f"E-seeds: stage '{sname}' reports on seeds {sorted(overlap)} that stage '{st['from_stage']}' used for tuning; "
                              f"use disjoint seeds (the selected config's loss is optimistically biased otherwise)")
            if len(st.get("seeds", [0])) < 5:
                warnings.append(f"stage '{sname}': {len(st.get('seeds', [0]))} report seeds < 5; paired intervals are unreliable below 5 seeds")
            continue
        cands = stage_candidates(design, sname)
        counts = {o: len(c) for o, c in cands.items()}
        if len(set(counts.values())) > 1:
            errors.append(f"E-count: stage '{sname}' optimizers have unequal numbers of candidates {counts}; tuning effort must be equal. {TUNE_DIMS_NOTE}")
        if max(counts.values()) <= 1:       # fixed-config stage (nothing is tuned): no tuning-dimension rules
            es = st.get("eval_seqs", base.get("eval_seqs", MIN_EVAL_SEQS))
            if es < MIN_EVAL_SEQS and not allow_small_eval:
                errors.append(f"E-eval: eval_seqs={es} < {MIN_EVAL_SEQS}")
            continue
        dims = {o: dims_of(c) for o, c in cands.items()}
        shapes = {o: {k: len(v) for k, v in d.items()} for o, d in dims.items()}
        if len({json.dumps(s, sort_keys=True) for s in shapes.values()}) > 1:
            errors.append(f"E-dims: stage '{sname}' optimizers tune different dimensions/value counts {shapes}. {TUNE_DIMS_NOTE}")
        for o, d in dims.items():
            if "lr" not in d:
                errors.append(f"E-lr: stage '{sname}' optimizer '{o}' does not tune lr")
            for k, v in d.items():
                if len(v) < 3:
                    warnings.append(f"stage '{sname}' optimizer '{o}': dimension {k} has only {len(v)} values; an optimum on the grid edge cannot be detected")
        es = st.get("eval_seqs", base.get("eval_seqs", MIN_EVAL_SEQS))
        if es < MIN_EVAL_SEQS and not allow_small_eval:
            errors.append(f"E-eval: eval_seqs={es} < {MIN_EVAL_SEQS}")
        if corpus:
            eps = st.get("epochs_allowed", base.get("epochs_allowed", 1.0))
            for b in (st.get("budgets") or [base.get("token_budget")]) + [b for c in st["optimizers"].values() for b in (c or {}).get("budgets", [])]:
                if b is not None and eps is not None and float(b) > eps * corpus["train_tokens"]:
                    errors.append(f"E-epochs: stage '{sname}' budget {float(b):.3g} tokens = {float(b) / corpus['train_tokens']:.2f} epochs of the "
                                  f"{corpus['train_tokens']:,}-token train split > epochs_allowed={eps}")
    if "data_fingerprint" not in base and not corpus:
        warnings.append("no data_fingerprint pinned (pass --corpus to make_manifest): different sessions could silently use different corpora")
    if corpus:
        es = base.get("eval_seqs", MIN_EVAL_SEQS)
        L = (base.get("model") or {}).get("seq_len", 128)
        if corpus["val_tokens"] < es * L:
            warnings.append(f"val split ({corpus['val_tokens']:,} tokens) is shorter than eval_seqs*seq_len ({es * L:,}): eval windows overlap")
    return errors, warnings


def check_specs(specs: list[dict], corpus: dict | None, allow_small_eval: bool = False) -> list[str]:
    """Per-run checks on the expanded manifest (covers selection stages whose specs only exist after tuning)."""
    errs, seen = [], set()
    for s in specs:
        es = s.get("eval_seqs", MIN_EVAL_SEQS)
        if es < MIN_EVAL_SEQS and not allow_small_eval and "eval" not in seen:
            seen.add("eval"); errs.append(f"E-eval: eval_seqs={es} < {MIN_EVAL_SEQS} (run {s.get('run_id', '?')})")
        eps = s.get("epochs_allowed", 1.0)
        if corpus and eps is not None and float(s["token_budget"]) > eps * corpus["train_tokens"]:
            key = ("ep", s["token_budget"])
            if key not in seen:
                seen.add(key)
                errs.append(f"E-epochs: token_budget {float(s['token_budget']):.3g} = {float(s['token_budget']) / corpus['train_tokens']:.2f} epochs "
                            f"of the {corpus['train_tokens']:,}-token train split > epochs_allowed={eps}")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("design")
    ap.add_argument("--corpus")
    ap.add_argument("--allow-small-eval", action="store_true")
    a = ap.parse_args(argv)
    from make_manifest import _coerce
    design = _coerce(common.load_structured(a.design))
    info = common.corpus_info(a.corpus) if a.corpus else None
    errors, warnings = lint(design, info, a.allow_small_eval)
    for w in warnings:
        print("WARNING:", w, file=sys.stderr)
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    print(f"design lint: {len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
