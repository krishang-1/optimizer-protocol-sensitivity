"""Audit fixes in the runner: B1 (data pinning), B3 (epoch budget, eval size, corpus must exist), M5 (resume provenance,
orphans), GPU/provenance fields."""
import json, os, subprocess, sys
import numpy as np, pytest, torch
import optstudy.run as R
import optstudy.data as D

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV = {**os.environ, "PYTHONPATH": ROOT, "OMP_NUM_THREADS": "1"}
BASE = dict(optimizer="adamw", lr=3e-3, seed=1, aux_lr=3e-3, batch_size=4, token_budget=128 * 4 * 20, eval_every=10, eval_seqs=8)


def make_corpus(path, seed=0, train=60_000, val=20_000, test=20_000):
    rng = np.random.default_rng(seed)
    c = D.Corpus(*(rng.integers(0, 256, n, dtype=np.uint8) for n in (train, val, test)), {})
    D.save_corpus(c, str(path)); return str(path), c.fingerprint


def test_fingerprint_in_run_id_and_summary_and_verified(tmp_path):
    pa, fa = make_corpus(tmp_path / "a.npz", 0); pb, fb = make_corpus(tmp_path / "b.npz", 1)
    assert fa != fb
    ra, rb = R.run_id_of({**BASE, "data_fingerprint": fa}), R.run_id_of({**BASE, "data_fingerprint": fb})
    assert ra != rb and ra != R.run_id_of(BASE)
    s = R.run_one({**BASE, "data_fingerprint": fa}, str(tmp_path / "o"), corpus_path=pa, resume=False)
    assert s["data_fingerprint"] == fa and s["spec"]["data_fingerprint"] == fa
    with pytest.raises(R.DataMismatch, match="pins data_fingerprint"):
        R.run_one({**BASE, "data_fingerprint": fa}, str(tmp_path / "o2"), corpus_path=pb, resume=False)


def test_missing_corpus_file_is_an_error_not_a_silent_rebuild(tmp_path):
    with pytest.raises(FileNotFoundError, match="refusing to silently build"):
        D.get_corpus(str(tmp_path / "nope.npz"))
    m = tmp_path / "m.jsonl"; m.write_text(json.dumps(BASE) + "\n")
    r = subprocess.run([sys.executable, "-m", "optstudy.run", "--manifest", str(m), "--out", str(tmp_path / "o"),
                        "--corpus", str(tmp_path / "nope.npz")], env=ENV, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 4 and "does not exist" in r.stdout and not (tmp_path / "nope.npz").exists()


def test_epoch_budget_check(tmp_path):
    assert D.check_epoch_budget(1000, 1000, 1.0) == 1.0
    with pytest.raises(ValueError, match="epochs_allowed"):
        D.check_epoch_budget(1001, 1000, 1.0)
    assert D.check_epoch_budget(5000, 1000, None) == 5.0 and D.check_epoch_budget(3000, 1000, 3.0) == 3.0
    p, _ = make_corpus(tmp_path / "c.npz", train=30_000)
    big = {**BASE, "token_budget": 128 * 4 * 80}          # 40,960 tokens > 30,000 train bytes
    with pytest.raises(ValueError, match="epochs"):
        R.run_one(big, str(tmp_path / "o"), corpus_path=p, resume=False)
    s = R.run_one({**big, "epochs_allowed": 2.0}, str(tmp_path / "o2"), corpus_path=p, resume=False)
    assert s["status"] == "ok" and s["epochs"] == pytest.approx(40960 / 30000)


def test_eval_default_is_512_windows():
    assert R.SPEC_DEFAULTS["eval_seqs"] >= 512 and R.MIN_EVAL_SEQS == 512


def test_summary_records_hardware_and_code(tmp_path):
    p, _ = make_corpus(tmp_path / "c.npz")
    s = R.run_one(BASE, str(tmp_path / "o"), corpus_path=p, resume=False)
    for k in ("gpu_name", "gpu_count", "cuda_version", "host", "cpu", "code_hash", "torch", "device", "train_tokens"):
        assert k in s
    assert s["gpu_name"] is None and s["code_hash"] == R.code_hash()


def test_hardware_info_names_the_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=None: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    info = R.hardware_info(torch.device("cuda"))
    assert info["gpu_name"] == "Tesla T4" and info["gpu_count"] == 2


def interrupted(tmp_path, spec, corpus, out):
    with pytest.raises(R.Interrupted):
        R.run_one(spec, out, corpus_path=corpus, resume=True, interrupt_at=13, ckpt_every=10)


def test_resume_with_different_corpus_fails_loudly(tmp_path):
    pa, _ = make_corpus(tmp_path / "a.npz", 0); pb, _ = make_corpus(tmp_path / "b.npz", 1)
    out = str(tmp_path / "o"); interrupted(tmp_path, BASE, pa, out)
    with pytest.raises(R.ResumeMismatch, match="corpus fingerprint"):
        R.run_one(BASE, out, corpus_path=pb, resume=True)
    s = R.run_one(BASE, out, corpus_path=pa, resume=True)            # same corpus: fine
    assert s["status"] == "ok" and s["resumed_times"] == 1


def test_resume_with_changed_torch_or_code_fails_unless_allowed(tmp_path, monkeypatch):
    pa, _ = make_corpus(tmp_path / "a.npz")
    out = str(tmp_path / "o"); interrupted(tmp_path, BASE, pa, out)
    monkeypatch.setattr(R, "_CODE_HASH", "deadbeef0000")
    with pytest.raises(R.ResumeMismatch, match="code hash"):
        R.run_one(BASE, out, corpus_path=pa, resume=True)
    s = R.run_one(BASE, out, corpus_path=pa, resume=True, allow_env_change=True)
    assert s["status"] == "ok"
    out2 = str(tmp_path / "o2"); monkeypatch.setattr(R, "_CODE_HASH", None); interrupted(tmp_path, BASE, pa, out2)
    monkeypatch.setattr(torch, "__version__", "0.0.0+fake")
    with pytest.raises(R.ResumeMismatch, match="torch"):
        R.run_one(BASE, out2, corpus_path=pa, resume=True)


def test_checkpoint_without_provenance_is_refused(tmp_path):
    pa, _ = make_corpus(tmp_path / "a.npz")
    out = str(tmp_path / "o"); interrupted(tmp_path, BASE, pa, out)
    ck = [f for f in os.listdir(out) if f.endswith(".ckpt")][0]
    d = torch.load(os.path.join(out, ck), weights_only=False); del d["spec"]; del d["fingerprint"]
    torch.save(d, os.path.join(out, ck))
    with pytest.raises(R.ResumeMismatch, match="no spec record"):
        R.run_one(BASE, out, corpus_path=pa, resume=True)


def test_resume_after_spec_change_fails_loudly_via_orphan_check(tmp_path):
    pa, _ = make_corpus(tmp_path / "a.npz")
    m = tmp_path / "m.jsonl"; out = tmp_path / "res"
    m.write_text(json.dumps(BASE) + "\n")
    cmd = [sys.executable, "-m", "optstudy.run", "--manifest", str(m), "--out", str(out), "--resume", "--corpus", pa, "--ckpt-every", "10"]
    r = subprocess.run(cmd + ["--interrupt-after", "13"], env=ENV, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 75, r.stdout + r.stderr
    m.write_text(json.dumps({**BASE, "lr": 1e-3}) + "\n")         # the design was edited after the interruption
    r = subprocess.run(cmd, env=ENV, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 3 and "belong to no run of this manifest" in r.stdout
    assert not [f for f in os.listdir(out) if f.endswith(".json")]  # nothing was started
    r = subprocess.run(cmd + ["--ignore-orphans"], env=ENV, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0


def test_orphan_detection_ignores_runs_of_the_manifest(tmp_path):
    (tmp_path / "abc.ckpt").write_text("x"); (tmp_path / "def.curve.jsonl").write_text("x"); (tmp_path / "def.json").write_text("{}")
    assert R.find_orphans(str(tmp_path), {"abc", "def"}) == []
    assert R.find_orphans(str(tmp_path), {"zzz"}) == ["abc.ckpt", "def.curve.jsonl"]
