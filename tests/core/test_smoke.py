import os, subprocess, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_smoke_pipeline_small(tmp_path):
    env = {**os.environ, "PYTHONPATH": ROOT}
    r = subprocess.run([sys.executable, "-m", "optstudy.smoke", "--out", str(tmp_path / "s"), "--steps", "20"], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    rep = (tmp_path / "s" / "report.md").read_text()
    for k in ("Paired differences", "Seed noise", "Rank-flip", "Default regret"): assert k in rep
    js = [f for f in os.listdir(tmp_path / "s" / "results") if f.endswith(".json")]; assert len(js) == 12
    assert sum(json.load(open(tmp_path / "s" / "results" / f))["resumed_times"] for f in js) == 2  # two deliberate interruptions resumed
    assert all((tmp_path / "s" / n).exists() for n in ("fig1_curves.png", "fig2_tuning_budget.png", "fig3_lr_sensitivity.png"))
