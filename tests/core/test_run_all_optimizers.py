"""Every registered study optimizer through the REAL `python -m optstudy.run` path (CPU, tiny, 1 thread):
(a) interrupt (--interrupt-after) + resume reproduces the uninterrupted curve within 1e-6 (fp32),
(b) optimizer-step timing is recorded, (c) two fresh processes with the same seed give identical results,
plus fp16-autocast (CPU emulation), schedules incl. Schedule-Free under constant/cosine/wsd, and error handling."""
import json, math, os, subprocess, sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV = {**os.environ, "PYTHONPATH": ROOT, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
STEPS = 40
BASE = dict(seed=3, batch_size=4, token_budget=128 * 4 * STEPS, eval_every=10, eval_seqs=16, warmup_frac=0.1)
SPECS = {
    "adamw": dict(optimizer="adamw", lr=3e-3, wd=0.01, aux_lr=3e-3, betas=[0.9, 0.95]),
    "muon": dict(optimizer="muon", lr=2e-2, wd=0.01, aux_lr=3e-3, betas=[0.9, 0.95], opt_extra={"ns_dtype": "bf16"}),
    "soap": dict(optimizer="soap", lr=3e-3, wd=0.01, aux_lr=3e-3, betas=[0.95, 0.95], opt_extra={"precondition_frequency": 5}),
    "sf_adamw": dict(optimizer="sf_adamw", lr=3e-3, wd=0.0, aux_lr=3e-3, betas=[0.9, 0.999], schedule="constant"),
}
OPTS = list(SPECS)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("c") / "corpus.npz")
    r = subprocess.run([sys.executable, "-m", "optstudy.data", "build", p], env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return p


def spec_of(name, **kw):
    return {**BASE, **SPECS[name], **kw}


def cli(tmp, manifest_specs, out, corpus, *extra, expect=0):
    m = tmp / f"m_{abs(hash(out))}.jsonl"
    m.write_text("\n".join(json.dumps(s) for s in manifest_specs) + "\n")
    r = subprocess.run([sys.executable, "-m", "optstudy.run", "--manifest", str(m), "--out", str(out), "--corpus", corpus,
                        "--ckpt-every", "10", *extra], env=ENV, capture_output=True, text=True, timeout=600)
    assert r.returncode == expect, (r.returncode, r.stdout[-1500:], r.stderr[-3000:])
    return r


def rows(out):
    (f,) = [x for x in os.listdir(out) if x.endswith(".curve.jsonl")]
    return [json.loads(l) for l in open(os.path.join(out, f))]


def summ(out):
    (f,) = [x for x in os.listdir(out) if x.endswith(".json") and not x.endswith(".error.json")]
    return json.load(open(os.path.join(out, f)))


@pytest.mark.parametrize("name", OPTS)
def test_interrupt_resume_timing_and_two_process_determinism(tmp_path, corpus, name):
    s = spec_of(name)
    full, full2, part = tmp_path / "full", tmp_path / "full2", tmp_path / "part"
    cli(tmp_path, [s], full, corpus)
    cli(tmp_path, [s], full2, corpus)                                       # (c) second fresh process, same seed
    cli(tmp_path, [s], part, corpus, "--resume", "--interrupt-after", "27", expect=75)   # last ckpt = step 20
    assert [f for f in os.listdir(part) if f.endswith(".ckpt")] and not [f for f in os.listdir(part) if f.endswith(".json")]
    cli(tmp_path, [s], part, corpus, "--resume")
    A, B, C = rows(full), rows(part), rows(full2)
    assert [r["step"] for r in A] == [0, 10, 20, 30, 40] == [r["step"] for r in B]
    # (a) interrupted+resumed == uninterrupted, <= 1e-6
    for ra, rb in zip(A, B):
        assert abs(ra["val_loss"] - rb["val_loss"]) <= 1e-6, (name, ra["step"], ra["val_loss"], rb["val_loss"])
        if ra["train_loss"] is not None:
            assert abs(ra["train_loss"] - rb["train_loss"]) <= 1e-6
    sa, sb, sc = summ(full), summ(part), summ(full2)
    assert sb["resumed_times"] == 1 and sa["status"] == sb["status"] == "ok"
    assert abs(sa["final_val_loss"] - sb["final_val_loss"]) <= 1e-6 and abs(sa["final_test_loss"] - sb["final_test_loss"]) <= 1e-6
    assert sa["final_val_loss"] < sa["init_val_loss"] - 0.5, "optimizer did not train"
    # (b) timing recorded (and positive) on every post-init row, and consistent with the summary
    for r in A[1:]:
        assert r["optimizer_step_seconds"] > 0 and r["forward_backward_seconds"] > 0
    assert A[0]["optimizer_step_seconds"] is None
    assert sa["train_seconds"] > 0
    # (c) identical across two fresh processes (bitwise for the loss quantities)
    for ra, rc in zip(A, C):
        assert ra["val_loss"] == rc["val_loss"] and ra["train_loss"] == rc["train_loss"], (name, ra["step"])
    assert sa["final_val_loss"] == sc["final_val_loss"] and sa["final_test_loss"] == sc["final_test_loss"]
    assert sa["run_id"] == sc["run_id"] == sb["run_id"]


@pytest.mark.parametrize("name", OPTS)
def test_fp16_autocast_trains_or_records_diverged_without_crashing(tmp_path, corpus, name):
    s = spec_of(name, precision="fp16")
    cli(tmp_path, [s], tmp_path / "o", corpus)       # exit code 0: no crash
    S = summ(tmp_path / "o")
    assert S["status"] in ("ok", "diverged")
    json.dumps(S, allow_nan=False)
    if S["status"] == "ok":
        assert math.isfinite(S["final_val_loss"]) and S["final_val_loss"] < S["init_val_loss"] - 0.3
    else:
        assert S["diverge_reason"] and S["final_val_loss"] is None


@pytest.mark.parametrize("name", OPTS)
def test_fp16_interrupt_resume_exact(tmp_path, corpus, name):
    s = spec_of(name, precision="fp16", token_budget=128 * 4 * 30)
    cli(tmp_path, [s], tmp_path / "f", corpus)
    cli(tmp_path, [s], tmp_path / "p", corpus, "--resume", "--interrupt-after", "17", expect=75)
    cli(tmp_path, [s], tmp_path / "p", corpus, "--resume")
    a, b = summ(tmp_path / "f"), summ(tmp_path / "p")
    assert a["status"] == b["status"]
    if a["status"] == "ok":
        assert abs(a["final_val_loss"] - b["final_val_loss"]) <= 1e-6


@pytest.mark.parametrize("name", ["adamw", "muon", "soap"])
def test_fp16_forced_overflow_skips_step_and_recovers(tmp_path, corpus, name):
    s = spec_of(name, precision="fp16", opt_extra={**SPECS[name].get("opt_extra", {}), "scaler_init": 2.0 ** 28})
    cli(tmp_path, [s], tmp_path / "o", corpus)
    S = summ(tmp_path / "o"); assert S["status"] == "ok" and S["skipped_steps"] > 0 and math.isfinite(S["final_val_loss"])


@pytest.mark.parametrize("schedule", ["constant", "cosine", "wsd"])
def test_schedule_free_runs_under_every_schedule(tmp_path, corpus, schedule):
    s = spec_of("sf_adamw", schedule=schedule)
    cli(tmp_path, [s], tmp_path / "o", corpus)
    S = summ(tmp_path / "o"); R = rows(tmp_path / "o")
    assert S["status"] == "ok" and S["final_val_loss"] < S["init_val_loss"] - 0.5
    lf = [r["lr_factor"] for r in R[1:]]
    if schedule == "constant":
        assert all(f == 1.0 for f in lf)            # warmup is over by the first eval (step 10 > 4 warmup steps)
    else:
        assert lf[-1] < 0.2


def test_sf_eval_swap_is_active(tmp_path, corpus):
    """Schedule-Free evaluates at the averaged iterate x, not the gradient point y (exact resume is covered above)."""
    import torch
    from optstudy.optimizers import build
    from optstudy.model import TransformerLM
    torch.manual_seed(0); m = TransformerLM({"preset": "tiny"}); h = build("sf_adamw", m, dict(lr=3e-3, aux_lr=3e-3, betas=(0.9, 0.999)))
    for i in range(5):
        x = torch.randint(0, 256, (4, 32)); h.zero_grad(); torch.nn.functional.cross_entropy(m(x).view(-1, 256), x.view(-1)).backward(); h.step()
    x = torch.randint(0, 256, (8, 64))
    with torch.no_grad():
        l_y = torch.nn.functional.cross_entropy(m(x).view(-1, 256), x.view(-1)).item()
        h.eval_mode(); l_x = torch.nn.functional.cross_entropy(m(x).view(-1, 256), x.view(-1)).item(); h.train_mode()
    assert l_x != l_y


def test_unknown_hp_key_in_manifest_fails_at_read_time_not_mid_sweep(tmp_path, corpus):
    bad = spec_of("muon", opt_extra={"ns_dtyp": "fp32"})
    m = tmp_path / "m.jsonl"; m.write_text(json.dumps(bad) + "\n")
    r = subprocess.run([sys.executable, "-m", "optstudy.run", "--manifest", str(m), "--out", str(tmp_path / "o"), "--corpus", corpus],
                       env=ENV, capture_output=True, text=True)
    assert r.returncode != 0 and "ns_dtyp" in r.stderr


def test_sgdm_and_adamw_torch_also_work_through_runner(tmp_path, corpus):
    for o, lr in (("sgdm", 3e-2), ("adamw_torch", 3e-3)):
        s = spec_of("adamw", optimizer=o, lr=lr, token_budget=128 * 4 * 20)
        cli(tmp_path, [s], tmp_path / o, corpus)
        assert summ(tmp_path / o)["status"] == "ok"
