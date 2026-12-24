"""End-to-end smoke: 2 optimizers x 2 lrs x 3 seeds, deliberate interruption, resume, analysis.
    python -m optstudy.smoke --out smoke/ [--steps 200]"""
import argparse, json, os, shutil, subprocess, sys
from .optimizers import LIBRARY_DEFAULTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def manifest(steps, bs=8, L=128):
    specs = []
    grid = {"adamw": [LIBRARY_DEFAULTS["adamw"]["lr"], 6e-3], "sgdm": [LIBRARY_DEFAULTS["sgdm"]["lr"], 6e-2]}
    for seed in range(3):
        for opt, lrs in grid.items():
            for lr in lrs:
                specs.append(dict(optimizer=opt, lr=lr, wd=LIBRARY_DEFAULTS[opt]["wd"], aux_lr=3e-3 if opt == "sgdm" else None,
                                  seed=seed, batch_size=bs, token_budget=steps * bs * L, eval_every=max(10, steps // 8), eval_seqs=32,
                                  model={"preset": "tiny"}, schedule="cosine", warmup_frac=0.05, final_lr_frac=0.1))
    return specs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="smoke"); ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--interrupt-after", type=int, default=None)
    a = ap.parse_args(); out = os.path.abspath(a.out)
    if os.path.exists(out): shutil.rmtree(out)
    os.makedirs(out); man = os.path.join(out, "manifest.jsonl"); res = os.path.join(out, "results")
    with open(man, "w") as f:
        for s in manifest(a.steps): f.write(json.dumps(s) + "\n")
    env = {**os.environ, "PYTHONPATH": ROOT}
    cmd = [sys.executable, "-m", "optstudy.run", "--manifest", man, "--out", res, "--resume", "--ckpt-every", str(max(10, a.steps // 8))]
    ia = a.interrupt_after or (a.steps // 2 + 7)
    for k in (0, 1):  # deliberately interrupt the first unfinished run of shard 0/2 and of shard 1/2, then resume everything
        r = subprocess.run(cmd + ["--shard", f"{k}/2", "--interrupt-after", str(ia)], env=env, capture_output=True, text=True)
        assert r.returncode == 75, (r.returncode, r.stdout, r.stderr); print(r.stdout.strip())
    procs = [subprocess.Popen(cmd + ["--shard", f"{k}/2"], env=env) for k in (0, 1)]
    assert all(p.wait() == 0 for p in procs)
    from .analysis.report import make_report
    make_report(res, out); print("report:", os.path.join(out, "report.md"))


if __name__ == "__main__":
    main()
