"""Execute the generated notebooks end-to-end (ipykernel) against the stub optstudy: platform=local simulation of
Colab (Drive replaced by a folder) and Kaggle (/kaggle/working replaced by a folder)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

import common
import merge_results as mr
import runner_lib as rl
import shard_and_zip as sz
from conftest import ROOT, STUB, TOOLS
from test_shard_merge import make

SLOW = {"default": 128 / 0.1}      # 0.1 s per step


@pytest.fixture(scope="module")
def nbs(tmp_path_factory):
    d = tmp_path_factory.mktemp("nbs")
    subprocess.run([sys.executable, str(TOOLS / "build_notebooks.py"), "--out-dir", str(d)], check=True)
    return d


def test_notebooks_are_valid_and_have_required_pieces(nbs):
    for name in ("colab", "kaggle"):
        nb = nbformat.read(nbs / f"{name}_runner.ipynb", as_version=4)
        nbformat.validate(nb)
        code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        first = next(c for c in nb.cells if c.cell_type == "code")
        assert "SETTINGS" in first.source and "SHARD" in first.source and "SESSION_HOURS" in first.source
        for needle in ("nvidia-smi", "pip", "git clone", "zipfile", "optstudy.run", "--resume", "run_supervised",
                       "heartbeat", "zip_results", "benchmark", "env_info"):
            assert needle in code, (name, needle)
        # settings live ONLY in the first code cell: later cells must not define user settings
        assert code.count("SESSION_HOURS       =") == 1
    assert "drive.mount" in (nbs / "colab_runner.ipynb").read_text()
    assert "Commit" in (nbs / "kaggle_runner.ipynb").read_text()


def execute(nb_path, workdir, overrides, env, timeout=300):
    nb = nbformat.read(nb_path, as_version=4)
    old = dict(os.environ)
    os.environ.update(env)
    os.environ["OPTSTUDY_NB_OVERRIDES"] = json.dumps(overrides)
    try:
        client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(workdir)}})
        client.execute()
    finally:
        os.environ.clear(); os.environ.update(old)
    return "\n".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))


def common_overrides(tmp, shard, n, **kw):
    o = {"STUDY_NAME": "e2e", "SHARD": shard, "NSHARDS": n, "CODE_SOURCE": "zip", "CODE_ZIP": str(tmp / "optstudy.zip"),
         "MANIFEST": str(tmp / "manifest.jsonl"), "CORPUS": str(tmp / "corpus.npz"), "REQUIRE_GPU": False, "INSTALL_PINS": False,
         "STOP_MARGIN_MIN": 0, "SYNC_EVERY_MIN": 0.05, "STALL_MIN": 1.0}
    o.update(kw)
    return o


def test_colab_and_kaggle_shard_resume_merge_cycle(nbs, tmp_path):
    m, specs = make(tmp_path, n_lr=4, seeds=(0, 1, 2))            # 12 runs, 30 steps each
    sz.cmd_bundle(STUB, tmp_path / "optstudy.zip")
    drive = tmp_path / "drive"
    # ---------------- Colab session 1: runs out of time (clean stop) -----------------------------------
    work1 = tmp_path / "vm1"; work1.mkdir()
    out1 = execute(nbs / "colab_runner.ipynb", work1,
                   common_overrides(tmp_path, 0, 2, PLATFORM="colab", PERSIST_DIR=str(drive / "s0"), SESSION_HOURS=0.0052),
                   {"STUB_TPS": json.dumps(SLOW), "OPTSTUDY_WORK": str(work1 / "w")})
    assert "time_limit" in out1 and "Stopped cleanly" in out1, out1[-3000:]
    done1 = rl.count_done(drive / "s0")
    assert 0 < done1 < 6, done1
    hb = json.loads((drive / "s0/heartbeat.json").read_text())
    assert hb["state"].startswith("finished") and hb["shard"] == 0
    assert any((drive / "s0").glob("results_e2e_shard0_of_2.zip"))
    # ---------------- Colab session 2: new VM (fresh work dir), crash once, resumes and completes ------------------
    shutil.rmtree(work1)
    work2 = tmp_path / "vm2"; work2.mkdir()
    out2 = execute(nbs / "colab_runner.ipynb", work2,
                   common_overrides(tmp_path, 0, 2, PLATFORM="colab", PERSIST_DIR=str(drive / "s0"), SESSION_HOURS=1.0),
                   {"STUB_TPS": json.dumps(SLOW), "STUB_DIE_AT": "10", "OPTSTUDY_WORK": str(work2 / "w")})
    assert f"restored" in out2 and "ALL RUNS OF THIS SHARD ARE DONE" in out2, out2[-3000:]
    assert rl.count_done(drive / "s0") == 6
    assert '"restarts": 1' in out2
    # ---------------- Kaggle session for shard 1 (no persist dir: output folder is the persistence) --------------------
    kout = tmp_path / "kaggle_out" / "results_shard1_of_2"
    work3 = tmp_path / "vm3"; work3.mkdir()
    out3 = execute(nbs / "kaggle_runner.ipynb", work3,
                   common_overrides(tmp_path, 1, 2, PLATFORM="kaggle", PERSIST_DIR=str(kout), RESUME_FROM=[]),
                   {"OPTSTUDY_WORK": str(work3 / "w")})
    assert "ALL RUNS OF THIS SHARD ARE DONE" in out3 and "Commit" in out3, out3[-3000:]
    assert rl.count_done(kout) == 6
    kzip = kout.parent / "results_e2e_shard1_of_2.zip"
    assert kzip.exists()
    # ---------------- bring results back: merge the Drive folder (shard 0) + the Kaggle zip (shard 1) -------------------
    rep = mr.merge([drive / "s0", kzip], m, tmp_path / "merged")
    assert rep["complete"], rep["counts"]
    # every curve is gap/duplicate free, including the ones that survived a hard stop + a crash
    for s in specs:
        rows = [json.loads(l) for l in (tmp_path / "merged" / f"{s['run_id']}.curve.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [10, 20, 30]


def test_notebook_git_source_benchmark_and_bench_only(nbs, tmp_path):
    m, _ = make(tmp_path, n_lr=1, seeds=(0,), )
    repo = tmp_path / "repo"
    shutil.copytree(STUB, repo, ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    for c in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *c], check=True, env=env)
    work = tmp_path / "vm"; work.mkdir()
    o = common_overrides(tmp_path, 0, 1, PLATFORM="local", CODE_SOURCE="git", REPO_URL=str(repo), RUN_BENCHMARK=True,
                         BENCH_ONLY=True, BENCH_STEPS=20, SESSION_HOURS=1)
    out = execute(nbs / "colab_runner.ipynb", work, o, {"STUB_TPS": json.dumps({"default": 6400}), "OPTSTUDY_WORK": str(work / "w")})
    assert "tokens/s" in out and "BENCH_ONLY=True" in out
    res = work / "w/results_shard0_of_1/throughput.json"
    assert common.load_throughput(res)["adamw"] == pytest.approx(6400, rel=0.2)
    # the benchmark output feeds plan_compute directly
    r = subprocess.run([sys.executable, str(TOOLS / "plan_compute.py"), "--manifest", str(m), "--throughput", str(res)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "sessions needed" in r.stdout


def test_notebook_fails_loudly_without_gpu_or_code(nbs, tmp_path):
    m, _ = make(tmp_path)
    work = tmp_path / "vm"; work.mkdir()
    from nbclient.exceptions import CellExecutionError
    with pytest.raises(CellExecutionError, match="No GPU"):
        execute(nbs / "colab_runner.ipynb", work, common_overrides(tmp_path, 0, 1, PLATFORM="local", REQUIRE_GPU=True),
                {"OPTSTUDY_WORK": str(work / "w")})
    with pytest.raises(CellExecutionError, match="optstudy.zip not found"):
        execute(nbs / "colab_runner.ipynb", work, common_overrides(tmp_path, 0, 1, PLATFORM="local"),
                {"OPTSTUDY_WORK": str(work / "w")})
