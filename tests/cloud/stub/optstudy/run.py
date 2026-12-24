"""Fake `python -m optstudy.run --manifest M --shard i/N --out DIR --resume` mirroring the REAL runner's file contract.

  * manifest JSONL (blank / '#' lines skipped, identical run_ids de-duplicated); line k -> shard k % N
  * run_id_of(spec) = sha1(canonical raw spec)[:16]  (same algorithm as tools/common.fallback_run_id)
  * unknown spec keys raise (like the real one: 'run_id'/'stage' keys are rejected)
  * writes <out>/<rid>.json (summary, atomic; status "ok" | "diverged"), <out>/<rid>.curve.jsonl,
    checkpoint <out>/<rid>.ckpt; failures write <out>/<rid>.error.json; exit 0 ok / 1 some failed / 75 interrupted
  * --resume skips finished runs, continues from the checkpoint; the curve is truncated to the checkpoint step.
Fault injection via env: STUB_TPS (json {opt: tokens/s}; default 1e6), STUB_DIE_AT=<n steps> (os._exit(137), once per
out dir), STUB_HANG_ONCE=<n steps> (sleeps once), STUB_FAIL_SUBSTR (rid containing it raises), STUB_DIVERGE_OPT,
STUB_CKPT_EVERY (default 10), STUB_SLOW (extra s/step), STUB_LOG_ARGS=<file> (append argv).
"""
import argparse, hashlib, json, math, os, signal, sys, time
from pathlib import Path

KNOWN = {"optimizer", "lr", "wd", "aux_lr", "betas", "schedule", "warmup_frac", "final_lr_frac", "decay_frac",
         "batch_size", "token_budget", "model", "seed", "eval_every", "eval_seqs", "precision", "grad_clip",
         "opt_extra", "tag", "data_fingerprint", "epochs_allowed"}
DEFAULTS = dict(wd=0.0, aux_lr=None, betas=[0.9, 0.95], schedule="cosine", warmup_frac=0.05, final_lr_frac=0.0,
                batch_size=8, token_budget=204800, model={"preset": "tiny"}, seed=0, eval_every=50)
BEST_LR = {"adamw": 1e-3, "muon": 2e-2, "soap": 1e-3, "sf_adamw": 3e-3}


def run_id_of(spec):
    core = {k: v for k, v in spec.items() if k not in ("run_id", "stage")}
    return hashlib.sha1(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def norm(spec):
    bad = set(spec) - KNOWN
    if bad:
        raise ValueError(f"unknown spec keys: {sorted(bad)}")
    for k in ("optimizer", "lr", "seed"):
        if spec.get(k) is None:
            raise ValueError(f"spec missing required key {k!r}")
    return {**DEFAULTS, **spec}


def seq_len_of(spec):
    m = spec["model"]
    return int(m.get("seq_len", 128))


def loss_at(spec, step):
    best = BEST_LR.get(spec["optimizer"], 1e-3)
    pen = 0.15 * abs(math.log10(spec["lr"] / best))
    h = int(hashlib.sha1(f"{spec['seed']}".encode()).hexdigest()[:6], 16) / 0xFFFFFF
    return 3.0 + pen + 0.01 * h + 5.0 / (1 + 0.05 * step)


def atomic(path, text):
    tmp = f"{path}.tmp{os.getpid()}"
    Path(tmp).write_text(text)
    os.replace(tmp, path)


def read_manifest(path):
    specs, seen = [], set()
    for ln, line in enumerate(open(path), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        s = json.loads(line)
        rid = run_id_of(norm(s))
        if rid not in seen:
            seen.add(rid); specs.append(s)
    return specs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="optstudy.run")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)
    if os.environ.get("STUB_LOG_ARGS"):
        with open(os.environ["STUB_LOG_ARGS"], "a") as f:
            f.write(json.dumps(sys.argv[1:]) + "\n")
    signal.signal(signal.SIGTERM, lambda *_: os._exit(143))
    i, n = map(int, a.shard.split("/"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mine = [s for k, s in enumerate(read_manifest(a.manifest)) if k % n == i]
    print(f"[optstudy-stub] shard {i}/{n}: {len(mine)} runs", flush=True)
    tps_map = json.loads(os.environ.get("STUB_TPS", "{}"))
    ck_every = int(os.environ.get("STUB_CKPT_EVERY", "10"))
    die_at = int(os.environ.get("STUB_DIE_AT", "0"))
    hang_at = int(os.environ.get("STUB_HANG_ONCE", "0"))
    slow = float(os.environ.get("STUB_SLOW", "0"))
    fail_sub = os.environ.get("STUB_FAIL_SUBSTR", "")
    div_opt = os.environ.get("STUB_DIVERGE_OPT", "")
    executed, failures = 0, 0
    for spec0 in mine:
        spec = norm(spec0)
        rid = run_id_of(spec0)
        jpath, cpath, kpath = out / f"{rid}.json", out / f"{rid}.curve.jsonl", out / f"{rid}.ckpt"
        if a.resume and jpath.exists():
            print(f"[skip] {rid}", flush=True); continue
        try:
            if fail_sub and fail_sub in rid:
                raise RuntimeError("injected failure")
            tps = float(tps_map.get(spec["optimizer"], tps_map.get("default", 1e6)))
            L = seq_len_of(spec)
            tok_step = spec["batch_size"] * L
            steps = max(1, int(spec["token_budget"]) // tok_step)
            start, rows = 0, []
            if a.resume and kpath.exists():
                try:
                    start = json.loads(kpath.read_text())["step"]
                except Exception:
                    start = 0
            if start and cpath.exists():
                for l in cpath.read_text().split("\n"):
                    try:
                        if json.loads(l)["step"] <= start:
                            rows.append(l)
                    except Exception:
                        continue
            else:
                start = 0
            atomic(cpath, "".join(r + "\n" for r in rows))
            ev = int(spec["eval_every"])
            t0 = time.time()
            with open(cpath, "a") as cf:
                for step in range(start + 1, steps + 1):
                    time.sleep(tok_step / tps + slow)
                    executed += 1
                    if step % ev == 0 or step == steps:
                        cf.write(json.dumps({"step": step, "tokens": step * tok_step, "train_loss": loss_at(spec, step),
                                             "val_loss": loss_at(spec, step) + 0.01}) + "\n"); cf.flush()
                    if step % ck_every == 0:
                        atomic(kpath, json.dumps({"step": step}))
                    if die_at and executed >= die_at and not (out / ".stub_died").exists():
                        (out / ".stub_died").write_text("x"); print("STUB: simulated crash", flush=True); os._exit(137)
                    if hang_at and executed >= hang_at and not (out / ".stub_hung").exists():
                        (out / ".stub_hung").write_text("x"); print("STUB: simulated hang", flush=True); time.sleep(3600)
            diverged = bool(div_opt) and spec["optimizer"] == div_opt
            res = {"run_id": rid, "spec": spec, "status": "diverged" if diverged else "ok",
                   "final_val_loss": None if diverged else loss_at(spec, steps) + 0.01,
                   "steps_done": steps, "steps_planned": steps, "tokens": steps * tok_step,
                   "train_seconds": time.time() - t0 + steps * 0.0, "resumed_times": 1 if start else 0,
                   "data_fingerprint": spec.get("data_fingerprint") or os.environ.get("STUB_FINGERPRINT")}
            atomic(jpath, json.dumps(res))
            if kpath.exists():
                kpath.unlink()
            print(f"[done] {rid} {spec['optimizer']} status={res['status']}", flush=True)
        except Exception as e:
            failures += 1
            atomic(out / f"{rid}.error.json", json.dumps({"spec": spec0, "error": repr(e)}))
            print(f"[error] {rid}: {e!r}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
