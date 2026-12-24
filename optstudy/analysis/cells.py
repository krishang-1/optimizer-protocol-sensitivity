"""Protocol cells (audit M1).  A cell is the full set of protocol factors a run was made under, taken from the run's
spec: schedule, token budget, batch size, precision, model, warmup/final-lr/decay fractions, grad clip, eval windows,
data fingerprint and tag.  Everything the analysis reports is computed WITHIN a cell; cells are only compared through
explicit cross-cell statistics (rank flips), never pooled.  One run per (cell, optimizer, hp, seed) is enforced."""
from __future__ import annotations
import json
from collections import defaultdict

CELL_KEYS = ("schedule", "token_budget", "batch_size", "precision", "model_tag", "warmup_frac", "final_lr_frac",
             "decay_frac", "grad_clip", "eval_seqs", "data_fingerprint", "tag")


def cell_of(rec) -> tuple:
    return tuple(json.dumps(rec.get(k), sort_keys=True) if isinstance(rec.get(k), (dict, list)) else rec.get(k) for k in CELL_KEYS)


def varying_cell_keys(recs) -> list[str]:
    cells = {r["cell"] for r in recs}
    return [k for i, k in enumerate(CELL_KEYS) if len({c[i] for c in cells}) > 1]


def cell_label(cell, varying=None) -> str:
    """Short label showing only the factors that vary between cells (all of them if `varying` is None and there is one cell)."""
    keys = varying if varying else ["schedule", "token_budget", "batch_size", "precision"]
    return ", ".join(f"{k}={cell[CELL_KEYS.index(k)]}" for k in keys)


def group_by_cell(recs) -> dict:
    out = defaultdict(list)
    for r in recs:
        out[r["cell"]].append(r)
    return dict(sorted(out.items(), key=lambda kv: tuple(map(str, kv[0]))))


def check_unique(recs):
    """Raise ValueError if two runs share (cell, optimizer, hp, seed): they would silently overwrite each other in
    paired {seed: loss} dicts or be averaged as if they were separate seeds."""
    seen = {}
    for r in recs:
        k = (r["cell"], r["optimizer"], r["hp_id"], r["seed"])
        if k in seen:
            raise ValueError(f"duplicate run for optimizer={r['optimizer']} seed={r['seed']} hp={r['hp_id']} cell="
                             f"{cell_label(r['cell'], list(CELL_KEYS))}: runs {seen[k]} and {r['run_id']}")
        seen[k] = r["run_id"]
