import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import common
import runner_lib as rl
from test_shard_merge import make

SLOW = {"default": 128 / 0.02}   # 0.02 s per step for the tiny stub specs (8 x 16 tokens)


def cmd_for(m, out, shard=0, n=1):
    return rl.build_cmd(m, shard, n, out)


def test_sync_dir_atomic_incremental_never_deletes(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "sub").mkdir(parents=True)
    (a / "x.json").write_text("1"); (a / "sub/y.ckpt").write_text("22"); (a / ".hid").write_text("h"); (a / "z.json.tmp9").write_text("t")
    assert rl.sync_dir(a, b) == 2
    assert rl.sync_dir(a, b) == 0
    (b / "only_in_b.json").write_text("keep")
    (a / "x.json").write_text("111")
    assert rl.sync_dir(a, b) == 1 and (b / "x.json").read_text() == "111" and (b / "only_in_b.json").exists()
    assert not list(b.rglob(".*tmp*")) and not (b / ".hid").exists()
    assert rl.sync_dir(a, a) == 0 and rl.sync_dir(tmp_path / "nope", b) == 0


def test_sync_quiet_period_skips_files_being_written(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); (a / "fresh.json").write_text("1")
    assert rl.sync_dir(a, b, quiet_s=60) == 0
    assert rl.sync_dir(a, b, quiet_s=0) == 1


def test_clean_run_completes_and_writes_heartbeat(tmp_path):
    m, specs = make(tmp_path)
    out, persist = tmp_path / "out", tmp_path / "persist"
    exp = rl.expected_runs(m, 0, 1)
    assert exp == len(specs)
    s = rl.run_supervised(cmd_for(m, out), out, persist, expected=exp, poll_s=0.1)
    assert s["reason"] == "complete" and s["done"] == exp and s["restarts"] == 0
    hb = json.loads((persist / "heartbeat.json").read_text())
    assert hb["state"] == "finished:complete" and hb["done"] == exp
    assert rl.count_done(persist) == exp                       # results synced to persistent storage


def test_crash_is_restarted_and_resumes_from_checkpoint(tmp_path, monkeypatch):
    m, specs = make(tmp_path, n_lr=2, seeds=(0,))
    monkeypatch.setenv("STUB_TPS", json.dumps(SLOW)); monkeypatch.setenv("STUB_DIE_AT", "17")
    out = tmp_path / "out"
    s = rl.run_supervised(cmd_for(m, out), out, tmp_path / "p", expected=2, poll_s=0.1, backoff_s=0.1)
    assert s["reason"] == "complete" and s["restarts"] == 1 and s["done"] == 2
    # resume correctness: curve has no duplicate / missing eval rows (30 steps, eval every 10 -> steps 10,20,30)
    for sp in specs:
        rows = [json.loads(l) for l in (out / f"{sp['run_id']}.curve.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [10, 20, 30]
    assert "simulated crash" in (out / "runner.log").read_text()


def test_hang_is_detected_by_stall_watchdog(tmp_path, monkeypatch):
    m, _ = make(tmp_path, n_lr=1, seeds=(0,))
    monkeypatch.setenv("STUB_TPS", json.dumps(SLOW)); monkeypatch.setenv("STUB_HANG_ONCE", "12")
    out = tmp_path / "out"
    t0 = time.time()
    s = rl.run_supervised(cmd_for(m, out), out, None, expected=1, poll_s=0.1, backoff_s=0.1, stall_s=2.0)
    assert s["reason"] == "complete" and s["restarts"] == 1 and time.time() - t0 < 60


def test_deadline_stops_cleanly_and_next_session_finishes(tmp_path, monkeypatch):
    m, specs = make(tmp_path, n_lr=4, seeds=(0, 1))           # 8 runs x 30 steps x 0.02 s = ~5 s
    monkeypatch.setenv("STUB_TPS", json.dumps(SLOW))
    out, persist = tmp_path / "out", tmp_path / "persist"
    s = rl.run_supervised(cmd_for(m, out), out, persist, deadline_ts=time.time() + 2.5, expected=8, poll_s=0.1)
    assert s["reason"] == "time_limit" and 0 < s["done"] < 8
    assert json.loads((persist / "heartbeat.json").read_text())["state"] == "finished:time_limit"
    assert rl.count_done(persist) == s["done"]
    # simulate a brand-new VM: local dir lost, persistent copy restored, then continue
    out2 = tmp_path / "out2"
    assert rl.sync_dir(persist, out2) > 0
    s2 = rl.run_supervised(cmd_for(m, out2), out2, persist, expected=8, poll_s=0.1)
    assert s2["reason"] == "complete" and s2["done"] == 8
    assert rl.count_done(persist) == 8


def test_deadline_in_the_past_does_not_start_runner(tmp_path):
    m, _ = make(tmp_path)
    s = rl.run_supervised(cmd_for(m, tmp_path / "o"), tmp_path / "o", None, deadline_ts=time.time() - 1, expected=8)
    assert s["reason"] == "time_limit" and s["done"] == 0


def test_gives_up_on_permanently_failing_runs(tmp_path, monkeypatch):
    m, specs = make(tmp_path, n_lr=3, seeds=(0,))
    monkeypatch.setenv("STUB_FAIL_SUBSTR", specs[1]["run_id"][:8])
    out = tmp_path / "out"
    s = rl.run_supervised(cmd_for(m, out), out, None, expected=3, poll_s=0.1, backoff_s=0.05, max_no_progress=2)
    assert s["reason"] == "complete_with_errors" and s["done"] == 2 and s["errors"] == 1


def test_supervisor_itself_killed_9_then_restarted(tmp_path):
    """Colab VM disappears (supervisor and runner SIGKILLed): rerunning continues from synced state."""
    m, specs = make(tmp_path, n_lr=4, seeds=(0, 1))
    out, persist = tmp_path / "out", tmp_path / "persist"
    script = tmp_path / "sup.py"
    script.write_text(textwrap.dedent(f"""
        import sys; sys.path.insert(0, {str(rl.__file__).rsplit('/',1)[0]!r})
        import runner_lib as rl
        rl.run_supervised(rl.build_cmd({str(m)!r}, 0, 1, {str(out)!r}), {str(out)!r}, {str(persist)!r}, sync_every_s=0.5,
                          expected=8, poll_s=0.1)
    """))
    env = {**os.environ, "STUB_TPS": json.dumps(SLOW)}
    p = subprocess.Popen([sys.executable, str(script)], env=env, start_new_session=True)
    t0 = time.time()
    while rl.count_done(persist) < 2 and time.time() - t0 < 30:
        time.sleep(0.2)
    os.killpg(p.pid, signal.SIGKILL); p.wait()
    n_before = rl.count_done(persist)
    assert 2 <= n_before < 8
    # new "VM": fresh local dir, restore from persistent storage, run supervisor again
    out2 = tmp_path / "out2"
    rl.sync_dir(persist, out2)
    s = rl.run_supervised(rl.build_cmd(m, 0, 1, out2), out2, persist, expected=8, poll_s=0.1)
    assert s["reason"] == "complete" and rl.count_done(persist) == 8


def test_benchmark_reports_tokens_per_second(tmp_path, monkeypatch):
    m, _ = make(tmp_path, n_lr=1, seeds=(0,))
    monkeypatch.setenv("STUB_TPS", json.dumps({"default": 6400}))      # 6400 tokens/s -> 20 steps of 128 tokens = 0.4 s
    b = rl.benchmark(m, None, steps=20, workdir=tmp_path / "bench")
    assert b["tokens_per_s"]["adamw"] == pytest.approx(6400, rel=0.15)
    assert common.load_throughput  # plan_compute can read the wrapper
    p = tmp_path / "throughput.json"; p.write_text(json.dumps(b))
    assert common.load_throughput(p)["adamw"] == pytest.approx(6400, rel=0.15)


def test_get_code_zip_and_git_and_errors(tmp_path):
    from shard_and_zip import cmd_bundle
    from conftest import STUB
    cmd_bundle(STUB, tmp_path / "optstudy.zip")
    d = rl.get_code("zip", tmp_path / "code", zip_candidates=[tmp_path / "missing.zip", tmp_path / "optstudy.zip"])
    assert (d / "optstudy" / "run.py").exists()
    with pytest.raises(FileNotFoundError):
        rl.get_code("zip", tmp_path / "c2", zip_candidates=[tmp_path / "nope.zip"])
    repo = tmp_path / "repo"
    import shutil
    shutil.copytree(STUB, repo, ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    for c in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *c], check=True, env=env)
    d = rl.get_code("git", tmp_path / "gitcode", repo_url=str(repo), ref="main")
    assert (d / "optstudy" / "__init__.py").exists()
    with pytest.raises(RuntimeError, match="clone failed"):
        rl.get_code("git", tmp_path / "g2", repo_url=str(tmp_path / "norepo"), ref="main")
    with pytest.raises(RuntimeError, match="checkout"):
        rl.get_code("git", tmp_path / "g3", repo_url=str(repo), ref="no-such-ref")
