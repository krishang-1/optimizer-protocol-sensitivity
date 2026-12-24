import json, os, subprocess, sys, math
import numpy as np, pytest, torch
import optstudy.run as R

BASE = dict(optimizer="adamw", lr=3e-3, seed=1, aux_lr=3e-3, batch_size=4, token_budget=128 * 4 * 40, eval_every=10, eval_seqs=16)


def curve(out, rid):
    return [json.loads(l) for l in open(os.path.join(out, rid + ".curve.jsonl"))]


def test_run_id_deterministic_and_normalised():
    a = R.run_id_of(BASE); assert a == R.run_id_of(dict(reversed(list(BASE.items()))))
    assert a == R.run_id_of({**BASE, "warmup_frac": 0.05, "model": {"preset": "tiny"}})  # defaults explicit == implicit
    assert a != R.run_id_of({**BASE, "seed": 2}) and a != R.run_id_of({**BASE, "lr": 1e-3})
    with pytest.raises(ValueError): R.run_id_of({**BASE, "lrr": 1})
    with pytest.raises(ValueError): R.run_id_of({"optimizer": "adamw", "seed": 0})


def test_lr_schedules():
    f = lambda s, k: R.lr_factor(s, 100, k, 0.1, 0.1)
    assert f(0, "cosine") == pytest.approx(0.1) and f(9, "cosine") == pytest.approx(1.0) and f(10, "cosine") == pytest.approx(1.0)
    assert f(99, "cosine") == pytest.approx(0.1, abs=0.01) and abs(f(55, "cosine") - 0.55) < 0.02
    assert f(50, "constant") == 1.0 and f(79, "wsd") == 1.0 and f(99, "wsd") < 0.2 and f(90, "wsd") < f(85, "wsd")


def test_loss_scaler():
    s = R.LossScaler(True, init_scale=1024., growth_interval=2)
    s.update(True); assert s.scale == 512
    s.update(False); s.update(False); assert s.scale == 1024
    assert R.LossScaler(False).scale == 1.0


def test_run_outputs_and_schema(tmp_path):
    s = R.run_one(BASE, str(tmp_path), resume=False); rid = s["run_id"]
    assert s["status"] == "ok" and s["steps_done"] == 40 and s["final_val_loss"] < s["init_val_loss"] - 0.2
    rows = curve(tmp_path, rid); assert [r["step"] for r in rows] == [0, 10, 20, 30, 40]
    for k in ("step", "tokens", "wall_clock_train_seconds", "train_loss", "val_loss", "optimizer_step_seconds", "forward_backward_seconds", "peak_mem"):
        assert k in rows[-1] and rows[-1][k] is not None
    ts = [r["wall_clock_train_seconds"] for r in rows]; assert ts == sorted(ts) and ts[-1] > 0
    assert rows[-1]["tokens"] == 40 * 4 * 128
    assert s["param_counts"]["hidden_2d"] > 0 and not os.path.exists(tmp_path / (rid + ".ckpt"))


def test_paired_init_and_data_across_optimizers(tmp_path):
    a = R.run_one(BASE, str(tmp_path)); b = R.run_one({**BASE, "optimizer": "sgdm", "lr": 1e-2}, str(tmp_path))
    assert a["init_val_loss"] == b["init_val_loss"]  # same seed -> identical init & eval windows


@pytest.mark.parametrize("extra", [dict(), dict(optimizer="sgdm", lr=3e-2), dict(precision="fp16", schedule="wsd")])
def test_interrupt_resume_reproduces_curve(tmp_path, extra):
    spec = {**BASE, **extra}
    full = R.run_one(spec, str(tmp_path / "full"), resume=False)
    part = str(tmp_path / "part")
    with pytest.raises(R.Interrupted):
        R.run_one(spec, part, resume=True, interrupt_at=27, ckpt_every=10)   # last ckpt at step 20
    rid = full["run_id"]; assert os.path.exists(os.path.join(part, rid + ".ckpt")) and not os.path.exists(os.path.join(part, rid + ".json"))
    res = R.run_one(spec, part, resume=True, ckpt_every=10)
    assert res["resumed_times"] == 1
    a, b = curve(tmp_path / "full", rid), curve(part, rid)
    assert [r["step"] for r in a] == [r["step"] for r in b]
    for ra, rb in zip(a, b):
        assert ra["val_loss"] == pytest.approx(rb["val_loss"], abs=1e-6, rel=0)
        if ra["train_loss"] is not None: assert ra["train_loss"] == pytest.approx(rb["train_loss"], abs=1e-6)
    assert res["final_val_loss"] == pytest.approx(full["final_val_loss"], abs=1e-6)
    assert res["final_test_loss"] == pytest.approx(full["final_test_loss"], abs=1e-6)


def test_double_interrupt(tmp_path):
    full = R.run_one(BASE, str(tmp_path / "f"), resume=False); p = str(tmp_path / "p")
    for k in (13, 25):
        with pytest.raises(R.Interrupted): R.run_one(BASE, p, resume=True, interrupt_at=k, ckpt_every=10)
    res = R.run_one(BASE, p, resume=True, ckpt_every=10)
    assert res["resumed_times"] == 2 and res["final_val_loss"] == pytest.approx(full["final_val_loss"], abs=1e-6)


def test_nan_recorded_not_crash(tmp_path, monkeypatch):
    orig = R.lr_factor
    monkeypatch.setattr(R, "lr_factor", lambda s, *a, **k: float("nan") if s == 5 else orig(s, *a, **k))
    s = R.run_one(BASE, str(tmp_path), resume=False)
    assert s["status"] == "diverged" and s["final_val_loss"] is None and s["diverged_step"] is not None
    json.dumps(s, allow_nan=False)
    rows = curve(tmp_path, s["run_id"]); assert rows[-1]["val_loss"] is None


def test_fp16_overflow_skips_and_recovers(tmp_path):
    spec = {**BASE, "precision": "fp16", "opt_extra": {"scaler_init": 2.0 ** 28}}
    s = R.run_one(spec, str(tmp_path), resume=False)
    assert s["status"] == "ok" and s["skipped_steps"] > 0 and math.isfinite(s["final_val_loss"])
    assert curve(tmp_path, s["run_id"])[-1]["loss_scale"] < 2.0 ** 28


def test_fp16_hopeless_marked_diverged(tmp_path):
    s = R.run_one({**BASE, "precision": "fp16", "opt_extra": {"scaler_init": 1e38}}, str(tmp_path), resume=False)
    # either recovers after <20 halvings (impossible from 1e38 to 6e4: needs ~40) -> diverged by fp16_overflow
    assert s["status"] == "diverged" and s["diverge_reason"] == "fp16_overflow"


def test_sharding_and_manifest(tmp_path):
    m = tmp_path / "m.jsonl"
    specs = [{**BASE, "seed": i} for i in range(7)]
    m.write_text("\n".join(json.dumps(s) for s in specs) + "\n\n" + json.dumps(specs[0]) + "\n")  # dup + blank
    sp = R.read_manifest(str(m)); assert len(sp) == 7
    shards = [R.shard_of(sp, i, 3) for i in range(3)]
    assert [len(x) for x in shards] == [3, 2, 2] and sorted(sum(([s["seed"] for s in x] for x in shards), [])) == list(range(7))
    assert [s["seed"] for s in shards[1]] == [1, 4]


def test_cli_resume_skips_and_continues(tmp_path):
    m = tmp_path / "m.jsonl"
    specs = [{**BASE, "seed": i, "token_budget": 128 * 4 * 20} for i in range(2)]
    m.write_text("\n".join(json.dumps(s) for s in specs) + "\n"); out = str(tmp_path / "res")
    cmd = [sys.executable, "-m", "optstudy.run", "--manifest", str(m), "--out", out, "--resume", "--shard", "0/1", "--ckpt-every", "10"]
    env = {**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.dirname(__file__)))}
    r = subprocess.run(cmd + ["--interrupt-after", "13"], env=env, capture_output=True, text=True); assert r.returncode == 75, r.stderr
    r = subprocess.run(cmd, env=env, capture_output=True, text=True); assert r.returncode == 0, r.stderr
    assert len([f for f in os.listdir(out) if f.endswith(".json")]) == 2 and "[done]" in r.stdout
    r = subprocess.run(cmd, env=env, capture_output=True, text=True); assert r.stdout.count("[skip]") == 2
