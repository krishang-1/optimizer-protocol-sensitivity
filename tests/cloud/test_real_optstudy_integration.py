"""Optional: the same tools against the REAL optstudy package (read-only use of /home/claude/work/optstudy, CPU, tiny)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import merge_results as mr
import runner_lib as rl
from conftest import TOOLS, write_tiny_corpus

REAL = Path(os.environ.get("OPTSTUDY_REAL_DIR", str(Path(__file__).resolve().parents[2])))
pytestmark = pytest.mark.skipif(not (REAL / "optstudy" / "run.py").exists(), reason="real optstudy not present")

ENV = {**os.environ, "PYTHONPATH": str(REAL), "OPTSTUDY_ID_MODE": "real"}
DESIGN = {"base": {"model": {"preset": "tiny"}, "batch_size": 4, "eval_every": 10, "eval_seqs": 8, "warmup_frac": 0.1},
          "stages": {"tune": {"optimizers": {"adamw": {"grid": {"lr": [0.001, 0.003]}}}, "budgets": [10240], "seeds": [0]}}}


def test_real_runner_manifest_ids_resume_merge(tmp_path):
    (tmp_path / "d.json").write_text(json.dumps(DESIGN))
    write_tiny_corpus(tmp_path / "corpus.npz")
    r = subprocess.run([sys.executable, str(TOOLS / "make_manifest.py"), str(tmp_path / "d.json"), "--out", str(tmp_path / "m.jsonl"),
                        "--id-mode", "real",
                        "--corpus", str(tmp_path / "corpus.npz"), "--allow-small-eval"], env=ENV, capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "optstudy.run.run_id_of" in r.stdout
    corpus = ["--corpus", str(tmp_path / "corpus.npz")]
    # 1) real runner interrupted by its own test hook (rc 75), leaving a checkpoint
    r = subprocess.run([sys.executable, "-m", "optstudy.run", "--manifest", str(tmp_path / "m.jsonl"), "--shard", "0/1",
                        "--out", str(tmp_path / "res"), "--resume", "--interrupt-after", "5", *corpus],
                       env=ENV, capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 75, r.stdout + r.stderr
    rep = mr.merge([tmp_path / "res"], tmp_path / "m.jsonl", tmp_path / "mg0")
    assert rep["counts"].get("partial", 0) >= 1 and not rep["complete"]
    # 2) supervisor continues with --resume and finishes; ids written by the runner == ids in our manifest
    cmd = rl.build_cmd(tmp_path / "m.jsonl", 0, 1, tmp_path / "res", " ".join(corpus))
    s = rl.run_supervised(cmd, tmp_path / "res", tmp_path / "persist", env={"PYTHONPATH": str(REAL)}, expected=2, poll_s=0.5)
    assert s["reason"] == "complete" and s["done"] == 2
    rep = mr.merge([tmp_path / "persist"], tmp_path / "m.jsonl", tmp_path / "mg")
    assert rep["complete"] and rep["counts"] == {"done": 2}, rep["counts"]
    # 3) throughput benchmark with the real runner
    b = rl.benchmark(tmp_path / "m.jsonl", None, steps=5, workdir=tmp_path / "bench", extra=" ".join(corpus),
                     env={"PYTHONPATH": str(REAL)})
    assert b["tokens_per_s"]["adamw"] > 0
