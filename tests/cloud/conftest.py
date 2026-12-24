import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STUB = Path(__file__).resolve().parent / "stub"
TOOLS = ROOT / "tools"
# stub FIRST so `import optstudy.run` (also inside tools' id function) resolves to the stand-in
for p in (str(TOOLS), str(STUB)):
    if p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(STUB))
os.environ["PYTHONPATH"] = str(STUB) + os.pathsep + os.environ.get("PYTHONPATH", "")


def tiny_design(n_lr=3, seeds=(0,), optimizers=("adamw",), budget=3840, nested=None):
    base = {"model": {"seq_len": 16}, "batch_size": 8, "eval_every": 10, "warmup_frac": 0.05,
            "final_lr_frac": 0.1, "schedule": "cosine", "wd": 0.1, "betas": [0.9, 0.95]}
    lrs = [1e-4, 1e-3, 1e-2, 1e-1][:n_lr] if n_lr <= 4 else [10 ** (-4 + i * 0.5) for i in range(n_lr)]
    d = {"name": "t", "shuffle_seed": 0, "base": base, "stages": {
        "tune": {"optimizers": {o: {"grid": {"lr": lrs}} for o in optimizers}, "budgets": [budget], "seeds": list(seeds)}}}
    if nested:
        d["stages"]["final"] = {"from_stage": "tune", "select": {"metric": "final_val_loss", "mode": "min",
                                "group_by": ["optimizer"], "at_budget": "max"}, "seeds": list(nested)}
    return d


def write_tiny_corpus(path, train=300_000, val=100_000, test=100_000, seed=0):
    """Small random byte corpus snapshot (numpy only) for the tool tests; returns its fingerprint."""
    import numpy as np
    rng = np.random.default_rng(seed)
    np.savez(path, train=rng.integers(0, 256, train, dtype=np.uint8), val=rng.integers(0, 256, val, dtype=np.uint8),
             test=rng.integers(0, 256, test, dtype=np.uint8))
    import common
    return common.corpus_info(path)["fingerprint"]


@pytest.fixture
def design_file(tmp_path):
    def _mk(**kw):
        p = tmp_path / "design.json"
        p.write_text(json.dumps(tiny_design(**kw)))
        return p
    return _mk


@pytest.fixture(autouse=True)
def _cwd_is_tmp(tmp_path, monkeypatch):
    """`python -m optstudy.run` puts the cwd first on sys.path; never let it find the real package in the repo root
    (these tests use the stand-in in tests/cloud/stub)."""
    monkeypatch.chdir(tmp_path)
