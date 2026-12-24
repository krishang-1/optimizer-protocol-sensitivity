import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import common
import make_manifest as mm
import merge_results as mr
import shard_and_zip as sz
from conftest import ROOT, STUB, tiny_design, write_tiny_corpus


def make(tmp_path, n_lr=4, seeds=(0, 1)):
    d = tmp_path / "d.json"
    d.write_text(json.dumps(tiny_design(n_lr=n_lr, seeds=seeds)))
    m = tmp_path / "manifest.jsonl"
    write_tiny_corpus(tmp_path / "corpus.npz")
    mm.main([str(d), "--out", str(m), "--corpus", str(tmp_path / "corpus.npz")])
    return m, common.load_manifest_with_ids(m)


def run_stub(m, out, shard="0/1", env=None, check=True):
    r = subprocess.run([sys.executable, "-m", "optstudy.run", "--manifest", str(m), "--shard", shard, "--out", str(out),
                        "--resume"], capture_output=True, text=True, env={**os.environ, **(env or {})})
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


# ------------------------------------------------------------------ sharding
def test_shards_disjoint_cover_and_mod_rule(tmp_path):
    m, specs = make(tmp_path)
    info = sz.cmd_shards(m, 3, tmp_path / "sh")
    ids = [s["run_id"] for s in specs]
    got = set()
    for i in range(3):
        sh = info["shards"][str(i)]["run_ids"]
        assert sh == [ids[k] for k in range(len(ids)) if k % 3 == i]
        assert not (got & set(sh))
        got |= set(sh)
    assert got == set(ids)
    assert "run_id" not in (tmp_path / "sh/shard_0_of_3.jsonl").read_text()


def test_shard_assignment_matches_the_runner(tmp_path):
    """runner shard i/N must execute exactly the ids our tools predict"""
    m, specs = make(tmp_path)
    out = tmp_path / "res"
    run_stub(m, out, "1/3")
    done = {p.name[:-5] for p in out.glob("*.json") if not p.name.endswith(".error.json")}
    assert done == {s["run_id"] for k, s in enumerate(specs) if k % 3 == 1}


def test_bundle_excludes_pycache_and_git(tmp_path):
    src = tmp_path / "src"
    (src / "optstudy" / "__pycache__").mkdir(parents=True)
    (src / "optstudy" / ".git").mkdir()
    (src / "optstudy" / "__init__.py").write_text("")
    (src / "optstudy" / "run.py").write_text("x=1")
    (src / "optstudy" / "__pycache__" / "run.cpython-313.pyc").write_bytes(b"x")
    (src / "optstudy" / ".git" / "config").write_text("x")
    (src / "pyproject.toml").write_text("[project]")
    z = tmp_path / "o.zip"
    sz.cmd_bundle(src, z)
    names = zipfile.ZipFile(z).namelist()
    assert sorted(names) == ["optstudy/__init__.py", "optstudy/run.py", "pyproject.toml"]
    with pytest.raises(SystemExit):
        sz.cmd_bundle(tmp_path / "nope", z)


def test_zip_results_skips_ckpt_and_tmp(tmp_path):
    r = tmp_path / "r"
    (r / "ckpt").mkdir(parents=True)
    for n in ("a.json", "a.curve.jsonl", "heartbeat.json", "b.ckpt", "ckpt/c.json", "x.json.tmp123", ".hidden"):
        (r / n).write_text("{}")
    sz.cmd_zip_results(r, tmp_path / "o.zip")
    assert sorted(zipfile.ZipFile(tmp_path / "o.zip").namelist()) == ["a.curve.jsonl", "a.json", "heartbeat.json"]
    sz.cmd_zip_results(r, tmp_path / "o2.zip", with_ckpt=True)
    assert "b.ckpt" in zipfile.ZipFile(tmp_path / "o2.zip").namelist()


def test_kit(tmp_path):
    m, _ = make(tmp_path)
    subprocess.run([sys.executable, str(ROOT / "tools/build_notebooks.py"), "--out-dir", str(tmp_path / "nbs")], check=True)
    sz.main(["kit", "--src", str(STUB), "--manifest", str(m), "--nshards", "2", "--out-dir", str(tmp_path / "kit")])
    names = {p.name for p in (tmp_path / "kit").iterdir()}
    assert {"optstudy.zip", "manifest.jsonl", "manifest.jsonl.index.json", "shards", "tools"} <= names


# ------------------------------------------------------------------ merge
def test_merge_two_sessions_complete_with_duplicates(tmp_path):
    m, specs = make(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    run_stub(m, a, "0/2")
    run_stub(m, b, "1/2")
    # overlapping duplicate: copy one finished run of a into b (identical)
    rid = specs[0]["run_id"]
    shutil.copy(a / f"{rid}.json", b / f"{rid}.json"); shutil.copy(a / f"{rid}.curve.jsonl", b / f"{rid}.curve.jsonl")
    r = mr.merge([a, b], m, tmp_path / "merged")
    assert r["complete"] and r["counts"] == {"done": len(specs)}
    assert [d["identical"] for d in r["duplicates"]] == [True]
    assert (tmp_path / "merged/coverage.md").exists()
    assert (tmp_path / "merged/remaining.jsonl").read_text() == ""
    assert {p.name[:-5] for p in (tmp_path / "merged").glob("*.json")} >= {s["run_id"] for s in specs}
    assert len(list((tmp_path / "merged").glob("*.curve.jsonl"))) == len(specs)


def test_merge_zip_source_and_cli_strict(tmp_path):
    m, specs = make(tmp_path)
    a = tmp_path / "a"
    run_stub(m, a, "0/2")
    sz.cmd_zip_results(a, tmp_path / "a.zip")
    rc = mr.main([str(tmp_path / "a.zip"), "--manifest", str(m), "--out", str(tmp_path / "mg"), "--strict"])
    assert rc == 2   # shard 1 missing
    cov = json.loads((tmp_path / "mg/coverage.json").read_text())
    assert cov["counts"]["done"] == len(specs[0::2]) and cov["counts"]["missing"] == len(specs[1::2])
    rem = [json.loads(l) for l in (tmp_path / "mg/remaining.jsonl").read_text().splitlines()]
    assert len(rem) == len(specs[1::2]) and all("run_id" not in s for s in rem)
    # the remaining manifest can be run directly (with its sidecar ids) and merged back in
    run_stub(tmp_path / "mg/remaining.jsonl", tmp_path / "b", "0/1")
    r = mr.merge([tmp_path / "a.zip", tmp_path / "b"], m, tmp_path / "mg2")
    assert r["complete"]


def test_merge_detects_all_failure_modes(tmp_path):
    m, specs = make(tmp_path, n_lr=4, seeds=(0, 1, 2))     # 12 runs
    out = tmp_path / "a"
    run_stub(m, out)
    ids = [s["run_id"] for s in specs]
    cur = lambda r: out / f"{r}.curve.jsonl"
    js = lambda r: out / f"{r}.json"
    (out / "x").mkdir()
    # 0: missing entirely
    js(ids[0]).unlink(); cur(ids[0]).unlink()
    # 1: partial = curve + checkpoint, no json
    js(ids[1]).unlink(); (out / f"{ids[1]}.ckpt").write_text("{}")
    # 2: failed (runner error file)
    js(ids[2]).unlink(); cur(ids[2]).unlink(); (out / f"{ids[2]}.error.json").write_text(json.dumps({"error": "Traceback\nRuntimeError: CUDA OOM"}))
    # 3: diverged (terminal)
    j = json.loads(js(ids[3]).read_text()); j["status"] = "diverged"; j["diverged_step"] = 7; js(ids[3]).write_text(json.dumps(j))
    # 4: spec mismatch (lr edited)
    j = json.loads(js(ids[4]).read_text()); j["spec"]["lr"] = 0.5; js(ids[4]).write_text(json.dumps(j))
    # 5: truncated json (killed sync)
    js(ids[5]).write_text(js(ids[5]).read_text()[:20])
    # 6: truncated curve row
    cur(ids[6]).write_text(cur(ids[6]).read_text()[:-15])
    # 7: ok status but steps_done < steps_planned
    j = json.loads(js(ids[7]).read_text()); j["steps_done"] = 3; js(ids[7]).write_text(json.dumps(j))
    # 8: final json but curve missing
    cur(ids[8]).unlink()
    # unexpected run
    (out / "deadbeefdeadbeef.json").write_text(json.dumps({"run_id": "deadbeefdeadbeef", "status": "ok"}))
    # conflicting duplicate of run 9 in another source
    b = tmp_path / "b"; b.mkdir()
    shutil.copy(js(ids[9]), b / js(ids[9]).name); shutil.copy(cur(ids[9]), b / cur(ids[9]).name)
    j = json.loads((b / js(ids[9]).name).read_text()); j["final_val_loss"] += 0.5; (b / js(ids[9]).name).write_text(json.dumps(j))
    rows = [json.loads(l) for l in (b / cur(ids[9]).name).read_text().splitlines()]; rows[-1]["val_loss"] += 0.5   # self-consistent but different
    (b / cur(ids[9]).name).write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    r = mr.merge([out, b], m, tmp_path / "mg")
    st = {i: r["runs"][ids[i]]["status"] for i in range(12)}
    assert st[0] == "missing" and st[1] == "partial" and st[2] == "failed" and st[3] == "diverged"
    assert st[4] == "mismatch" and st[5] == "corrupt" and st[6] == "corrupt" and st[7] == "partial" and st[8] == "corrupt"
    assert st[9] == "done" and st[10] == "done" and st[11] == "done"
    assert any(not d["identical"] and d["run_id"] == ids[9] for d in r["duplicates"])
    assert any("DIFFER" in n for n in r["runs"][ids[9]]["notes"])
    assert "deadbeefdeadbeef" in r["unexpected_runs"]
    assert "OOM" in " ".join(r["runs"][ids[2]]["notes"])
    assert not r["complete"]
    assert any("conflicting duplicate" in i for i in r["integrity_issues"])
    rem = {json.loads(l)["seed"] for l in (tmp_path / "mg/remaining.jsonl").read_text().splitlines()}
    n_rem = len((tmp_path / "mg/remaining.jsonl").read_text().splitlines())
    assert n_rem == 8       # everything except the 3 done + 1 diverged (terminal): 12 - 4
    assert "diverged" in (tmp_path / "mg/coverage.md").read_text()


def test_merge_prefers_complete_over_partial_and_keeps_partial_curve(tmp_path):
    m, specs = make(tmp_path, n_lr=1, seeds=(0,))
    rid = specs[0]["run_id"]
    a, b = tmp_path / "a", tmp_path / "b"
    run_stub(m, a)
    b.mkdir()
    (b / f"{rid}.curve.jsonl").write_text('{"step": 10}\n')
    r = mr.merge([b, a], m, tmp_path / "mg")
    assert r["runs"][rid]["status"] == "done"
    r = mr.merge([b], m, tmp_path / "mg2")
    assert r["runs"][rid]["status"] == "partial" and (tmp_path / "mg2/partial" / f"{rid}.curve.jsonl").exists()


def test_merge_rejects_zip_slip(tmp_path):
    m, _ = make(tmp_path, n_lr=1, seeds=(0,))
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../evil.json", "{}")
    with pytest.raises(ValueError, match="unsafe"):
        mr.merge([z], m, tmp_path / "mg")
    assert not (tmp_path / "evil.json").exists()


def test_merge_is_idempotent(tmp_path):
    m, specs = make(tmp_path)
    a = tmp_path / "a"
    run_stub(m, a)
    r1 = mr.merge([a], m, tmp_path / "mg")
    r2 = mr.merge([tmp_path / "mg", a], m, tmp_path / "mg2")
    assert r1["counts"] == r2["counts"] and r2["complete"]
