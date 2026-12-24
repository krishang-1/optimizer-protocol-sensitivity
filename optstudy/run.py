"""Experiment runner.

    python -m optstudy.run --manifest manifest.jsonl --shard i/N --out results/ --resume

Shard rule: manifest line index k (0-based, after de-duplicating identical run_ids, blank lines skipped)
belongs to shard i iff k % N == i (shard index is 0-based).
Outputs per run: <out>/<run_id>.json (summary), <out>/<run_id>.curve.jsonl (one row per eval point).
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, resource, sys, time, traceback, platform
import numpy as np
import torch
import torch.nn.functional as F

from .data import get_corpus, get_batch, eval_windows, check_epoch_budget
from .model import TransformerLM, resolve_config, param_counts
from .optimizers import build as build_opt, validate_hp

SPEC_DEFAULTS = dict(
    lr=None, wd=0.0, aux_lr=None, betas=[0.9, 0.95], schedule="cosine", warmup_frac=0.05,
    final_lr_frac=0.0, decay_frac=0.2, batch_size=8, token_budget=204800, model={"preset": "tiny"},
    seed=0, eval_every=50, eval_seqs=512, precision="fp32", grad_clip=1.0, opt_extra={}, tag="",
    data_fingerprint=None,   # if set: the corpus snapshot must have this fingerprint (part of the run id)
    epochs_allowed=1.0,      # run_one refuses token_budget > epochs_allowed * train_tokens (None disables)
)
MIN_EVAL_SEQS = 512          # tools/make_manifest.py and tools/lint_design.py require >= this for real studies
REQUIRED = ("optimizer", "lr", "seed")
MAX_CONSEC_SKIPS = 20


def normalize_spec(spec: dict) -> dict:
    unknown = set(spec) - set(SPEC_DEFAULTS) - {"optimizer"}
    if unknown:
        raise ValueError(f"unknown spec keys: {sorted(unknown)}")
    for k in REQUIRED:
        if spec.get(k) is None:
            raise ValueError(f"spec missing required key {k!r}")
    s = json.loads(json.dumps({**SPEC_DEFAULTS, **spec}))  # deep copy, JSON-normalised
    s["model"] = resolve_config(s["model"])
    assert s["schedule"] in ("cosine", "wsd", "constant"), s["schedule"]
    ex = {k: v for k, v in s["opt_extra"].items() if k != "scaler_init"}   # scaler_init = fp16 test hook
    dup = set(ex) & {"lr", "wd", "aux_lr", "betas"}
    if dup:
        raise ValueError(f"opt_extra must not repeat top-level spec keys {sorted(dup)}")
    validate_hp(s["optimizer"], ex)   # unknown optimizer / hp key -> ValueError at manifest time, not hours into a sweep
    assert s["precision"] in ("fp32", "fp16"), s["precision"]
    return s


def run_id_of(spec: dict) -> str:
    """sha1 of the canonical JSON of the NORMALISED spec (defaults filled, presets resolved)."""
    s = normalize_spec(spec)
    return hashlib.sha1(json.dumps(s, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def lr_factor(step, total, kind, warmup_frac, final_frac, decay_frac=0.2):
    w = int(round(warmup_frac * total))
    if w > 0 and step < w:
        return (step + 1) / w
    if kind == "constant":
        return 1.0
    if kind == "cosine":
        p = (step - w) / max(1, total - w)
        return final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    if kind == "wsd":
        d0 = int(round(total * (1 - decay_frac)))
        if step < d0:
            return 1.0
        p = (step - d0) / max(1, total - d0)
        return 1.0 - (1.0 - final_frac) * min(1.0, p)
    raise ValueError(kind)


class LossScaler:
    """Dynamic loss scaler (device independent, so it can be unit-tested on CPU)."""

    def __init__(self, enabled, init_scale=2.0 ** 16, growth=2.0, backoff=0.5, growth_interval=2000):
        self.enabled, self.scale, self.growth, self.backoff = enabled, (init_scale if enabled else 1.0), growth, backoff
        self.interval, self.good = growth_interval, 0

    def update(self, found_inf):
        if not self.enabled:
            return
        if found_inf:
            self.scale = max(self.scale * self.backoff, 1.0 / 1024); self.good = 0
        else:
            self.good += 1
            if self.good % self.interval == 0:
                self.scale *= self.growth

    def state_dict(self):
        return dict(scale=self.scale, good=self.good)

    def load_state_dict(self, d):
        self.scale, self.good = d["scale"], d["good"]


class Interrupted(Exception):
    pass


class ResumeMismatch(RuntimeError):
    """A checkpoint exists for this run id but was made under a different spec/corpus/torch/code."""


class DataMismatch(RuntimeError):
    """The corpus loaded is not the one the spec pins (`data_fingerprint`)."""


_CODE_HASH = None


def code_hash() -> str:
    """sha1 over the source of the optstudy package (no git needed): recorded in checkpoints and results."""
    global _CODE_HASH
    if _CODE_HASH is None:
        root = os.path.dirname(os.path.abspath(__file__)); h = hashlib.sha1()
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d != "__pycache__")
            for fn in sorted(fns):
                if fn.endswith(".py"):
                    h.update(os.path.relpath(os.path.join(dp, fn), root).encode()); h.update(open(os.path.join(dp, fn), "rb").read())
        _CODE_HASH = h.hexdigest()[:12]
    return _CODE_HASH


def hardware_info(device) -> dict:
    """GPU model name etc. for the result summary (needed to compare/normalise wall-clock across sessions)."""
    info = dict(gpu_name=None, gpu_count=None, cuda_version=None, host=platform.node(), cpu=platform.processor() or platform.machine())
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        info.update(gpu_name=torch.cuda.get_device_name(idx), gpu_count=torch.cuda.device_count(), cuda_version=torch.version.cuda)
    return info


def _peak_mem(device):
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated())
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024  # process RSS peak, bytes


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def _num(x):
    return None if x is None or not math.isfinite(x) else float(x)


@torch.no_grad()
def evaluate(model, handle, arrs, spec, device, autocast_ctx):
    """Mean token CE on the fixed evaluation windows.  Handle is put in eval mode (Schedule-Free averaged iterate)."""
    handle.eval_mode(); model.eval()
    x, y = arrs
    tot, n = 0.0, 0
    for i in range(0, len(x), 32):
        xb, yb = x[i:i + 32].to(device), y[i:i + 32].to(device)
        with autocast_ctx():
            logits = model(xb)
        tot += F.cross_entropy(logits.float().view(-1, logits.shape[-1]), yb.view(-1), reduction="sum").item()
        n += yb.numel()
    model.train(); handle.train_mode()
    return tot / n


def run_one(spec, out_dir, corpus_path=None, device="cpu", resume=True, ckpt_every=None,
            interrupt_at=None, keep_ckpt=False, verbose=False, allow_env_change=False):
    """Run (or resume) one spec.  `interrupt_at=k` raises Interrupted right after step k completes
    (simulated crash: anything after the last checkpoint is lost)."""
    spec = normalize_spec(spec)
    rid = run_id_of(spec)
    os.makedirs(out_dir, exist_ok=True)
    sum_path, curve_path, ckpt_path = (os.path.join(out_dir, rid + s) for s in (".json", ".curve.jsonl", ".ckpt"))
    dev = torch.device(device)
    corpus = get_corpus(corpus_path)
    if spec["data_fingerprint"] is not None and spec["data_fingerprint"] != corpus.fingerprint:
        raise DataMismatch(f"spec pins data_fingerprint={spec['data_fingerprint']} but the corpus"
                           f"{' ' + corpus_path if corpus_path else ' (stdlib build)'} has {corpus.fingerprint}")
    check_epoch_budget(spec["token_budget"], len(corpus["train"]), spec["epochs_allowed"])
    mc = spec["model"]; L = mc["seq_len"]; bs = spec["batch_size"]
    total = max(1, spec["token_budget"] // (bs * L))
    eval_every = spec["eval_every"]; ck_every = ckpt_every or eval_every

    torch.manual_seed(spec["seed"]); np.random.seed(spec["seed"]); random.seed(spec["seed"])
    model = TransformerLM(mc).to(dev)  # init depends on seed only -> paired across optimizers
    counts = param_counts(model)
    hp = dict(lr=spec["lr"], wd=spec["wd"], aux_lr=spec["aux_lr"], betas=tuple(spec["betas"]),
              **{k: v for k, v in spec["opt_extra"].items() if k != "scaler_init"})
    handle = build_opt(spec["optimizer"], model, hp)
    fp16 = spec["precision"] == "fp16"
    scaler = LossScaler(fp16, **spec.get("scaler", {})) if fp16 else LossScaler(False)
    if fp16 and "scaler_init" in spec.get("opt_extra", {}):  # test hook, e.g. force overflow
        scaler.scale = float(spec["opt_extra"]["scaler_init"])

    def autocast_ctx():
        if fp16:
            return torch.autocast(device_type=dev.type, dtype=torch.float16)
        return torch.autocast(device_type=dev.type, enabled=False)

    val_arrs = eval_windows(corpus["val"], spec["eval_seqs"], L)
    train_arr = corpus["train"]
    params = [p for p in model.parameters()]

    step, train_s, n_rows, skipped, consec = 0, 0.0, 0, 0, 0
    resumed_times = 0
    if resume and os.path.exists(ckpt_path) and os.path.exists(curve_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        _check_resume(ck, rid, spec, corpus.fingerprint, allow_env_change)
        model.load_state_dict(ck["model"]); handle.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        step, train_s, n_rows, skipped, consec = ck["step"], ck["train_s"], ck["n_rows"], ck["skipped"], ck["consec"]
        resumed_times = ck["resumed_times"] + 1
        torch.set_rng_state(ck["rng"]["torch"]); np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        if dev.type == "cuda" and ck["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state(ck["rng"]["cuda"])
        # drop curve rows written after the checkpoint (they will be regenerated)
        with open(curve_path) as f:
            rows = f.readlines()[:n_rows]
        with open(curve_path, "w") as f:
            f.writelines(rows)
        curve_f = open(curve_path, "a")
        init_val = json.loads(rows[0])["val_loss"]
    else:
        for p in (sum_path, ckpt_path):
            if os.path.exists(p):
                os.remove(p)
        curve_f = open(curve_path, "w")
        init_val = None

    def write_row(row):
        nonlocal n_rows
        curve_f.write(json.dumps(row, allow_nan=False) + "\n"); curve_f.flush(); n_rows += 1

    def save_ckpt():
        ck = dict(run_id=rid, spec=spec, fingerprint=corpus.fingerprint, torch=torch.__version__, code_hash=code_hash(),
                  step=step, train_s=train_s, n_rows=n_rows, skipped=skipped, consec=consec,
                  resumed_times=resumed_times, model=model.state_dict(), opt=handle.state_dict(),
                  scaler=scaler.state_dict(),
                  rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                           cuda=torch.cuda.get_rng_state() if dev.type == "cuda" else None))
        torch.save(ck, ckpt_path + ".tmp"); os.replace(ckpt_path + ".tmp", ckpt_path)

    status, diverged_step, diverge_reason = "ok", None, None
    t_total0 = time.perf_counter()
    model.train(); handle.train_mode()
    if step == 0:
        init_val = evaluate(model, handle, val_arrs, spec, dev, autocast_ctx)
        write_row(dict(step=0, tokens=0, wall_clock_train_seconds=0.0, train_loss=None, val_loss=_num(init_val),
                       optimizer_step_seconds=None, forward_backward_seconds=None, peak_mem=_peak_mem(dev),
                       lr_factor=0.0, loss_scale=scaler.scale if fp16 else None, skipped_steps=0))
        save_ckpt()

    acc_loss, acc_n, acc_fb, acc_opt, acc_steps = 0.0, 0, 0.0, 0.0, 0
    last_val = None
    while step < total:
        f = lr_factor(step, total, spec["schedule"], spec["warmup_frac"], spec["final_lr_frac"], spec["decay_frac"])
        handle.set_lr_factor(f)
        _sync(dev); t0 = time.perf_counter()
        x, y = get_batch(train_arr, spec["seed"], step, bs, L)
        x, y = x.to(dev), y.to(dev)
        handle.zero_grad()
        with autocast_ctx():
            logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.view(-1))
        loss_val = loss.item()  # also the per-step sync point
        finite = math.isfinite(loss_val)
        if finite:
            (loss * scaler.scale).backward()
        _sync(dev); t1 = time.perf_counter()
        did_step = False
        if finite:
            if fp16:
                inv = 1.0 / scaler.scale
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(inv)
            gn = torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"] if spec["grad_clip"] > 0 else float("inf"))
            finite = bool(torch.isfinite(gn))
        if finite:
            handle.step(); did_step = True
        _sync(dev); t2 = time.perf_counter()
        train_s += t2 - t0
        step += 1
        acc_fb += t1 - t0; acc_opt += t2 - t1; acc_steps += 1
        if finite:
            consec = 0; acc_loss += loss_val; acc_n += 1
            scaler.update(False)
        else:
            if not fp16:
                status, diverged_step, diverge_reason = "diverged", step, "nonfinite_loss_or_grad"
            else:
                skipped += 1; consec += 1; scaler.update(True)
                if consec >= MAX_CONSEC_SKIPS:
                    status, diverged_step, diverge_reason = "diverged", step, "fp16_overflow"
            handle.zero_grad()
        if status == "diverged":
            break
        if interrupt_at is not None and step == interrupt_at:
            curve_f.close(); raise Interrupted(step)
        if step % eval_every == 0 or step == total:
            last_val = evaluate(model, handle, val_arrs, spec, dev, autocast_ctx)
            if not math.isfinite(last_val):
                status, diverged_step, diverge_reason = "diverged", step, "nonfinite_val"
            write_row(dict(step=step, tokens=step * bs * L, wall_clock_train_seconds=train_s,
                           train_loss=_num(acc_loss / acc_n) if acc_n else None, val_loss=_num(last_val),
                           optimizer_step_seconds=acc_opt / acc_steps, forward_backward_seconds=acc_fb / acc_steps,
                           peak_mem=_peak_mem(dev), lr_factor=f, loss_scale=scaler.scale if fp16 else None,
                           skipped_steps=skipped))
            acc_loss, acc_n, acc_fb, acc_opt, acc_steps = 0.0, 0, 0.0, 0.0, 0
            if status == "diverged":
                break
            if step % ck_every == 0 and step < total:
                save_ckpt()
    if status == "diverged" and not (diverge_reason == "nonfinite_val"):  # val-nonfinite already has a row
        write_row(dict(step=step, tokens=step * bs * L, wall_clock_train_seconds=train_s, train_loss=None,
                       val_loss=None, optimizer_step_seconds=acc_opt / max(1, acc_steps),
                       forward_backward_seconds=acc_fb / max(1, acc_steps), peak_mem=_peak_mem(dev),
                       lr_factor=None, loss_scale=scaler.scale if fp16 else None, skipped_steps=skipped))
    curve_f.close()

    test_loss = None
    if status == "ok":
        test_loss = evaluate(model, handle, eval_windows(corpus["test"], spec["eval_seqs"], L), spec, dev, autocast_ctx)
    summary = dict(
        run_id=rid, spec=spec, status=status, diverged_step=diverged_step, diverge_reason=diverge_reason,
        init_val_loss=_num(init_val), final_val_loss=_num(last_val) if status == "ok" else None,
        final_test_loss=_num(test_loss), steps_done=step, steps_planned=total, tokens=step * bs * L,
        train_seconds=train_s, session_seconds=time.perf_counter() - t_total0, skipped_steps=skipped,
        resumed_times=resumed_times, param_counts=counts, data_fingerprint=corpus.fingerprint,
        train_tokens=int(len(corpus["train"])), epochs=spec["token_budget"] / len(corpus["train"]),
        code_hash=code_hash(), **hardware_info(dev),
        device=str(dev), torch=torch.__version__, python=platform.python_version(),
        peak_mem_kind="cuda_max_allocated" if dev.type == "cuda" else "process_rss_peak",
        peak_mem=_peak_mem(dev))
    _atomic_json(sum_path, summary)
    if os.path.exists(ckpt_path) and not keep_ckpt:
        os.remove(ckpt_path)
    return summary


def _check_resume(ck, rid, spec, fingerprint, allow_env_change=False):
    """Loud failure when a checkpoint was written under different conditions than the resuming process."""
    problems = []
    if ck.get("run_id") != rid:
        problems.append(f"run_id {ck.get('run_id')} != {rid}")
    if ck.get("spec") != spec:
        problems.append("spec differs from the checkpoint's spec" if "spec" in ck else "checkpoint has no spec record")
    if ck.get("fingerprint") != fingerprint:
        problems.append(f"corpus fingerprint {ck.get('fingerprint')} (checkpoint) != {fingerprint} (now)")
    if not allow_env_change:
        if ck.get("torch") != torch.__version__:
            problems.append(f"torch {ck.get('torch')} (checkpoint) != {torch.__version__} (now)")
        if ck.get("code_hash") != code_hash():
            problems.append(f"code hash {ck.get('code_hash')} (checkpoint) != {code_hash()} (now)")
    if problems:
        raise ResumeMismatch(f"refusing to resume {rid}: " + "; ".join(problems) +
                             " (delete the .ckpt/.curve.jsonl to restart the run, or pass --allow-env-change for torch/code drift)")


def find_orphans(out_dir, manifest_ids):
    """Checkpoint / unfinished-curve files in `out_dir` whose run id is not in the manifest (typically: the design or
    spec was edited after an interruption, so the old partial run would silently be abandoned)."""
    orphans = []
    for fn in sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []:
        rid = fn.split(".")[0]
        if fn.endswith(".ckpt") and rid not in manifest_ids:
            orphans.append(fn)
        elif fn.endswith(".curve.jsonl") and rid not in manifest_ids:
            orphans.append(fn)
    return orphans


def read_manifest(path):
    specs, seen = [], set()
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                s = json.loads(line)
                rid = run_id_of(s)
            except Exception as e:
                raise ValueError(f"{path}:{ln}: {e}") from e
            if rid not in seen:
                seen.add(rid); specs.append(s)
    return specs


def shard_of(specs, i, n):
    return [s for k, s in enumerate(specs) if k % n == i]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="optstudy.run")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--shard", default="0/1", help="i/N, 0-based; run k goes to shard k %% N")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="skip finished runs, continue interrupted ones from checkpoint")
    ap.add_argument("--corpus", default=None, help="path to a corpus .npz snapshot (must exist; see tools/build_corpus.py). "
                    "Without it the machine's stdlib is used: a DEVELOPMENT corpus that differs between machines.")
    ap.add_argument("--build-corpus", action="store_true", help="if --corpus does not exist, build the stdlib corpus there (dev/test only)")
    ap.add_argument("--allow-env-change", action="store_true", help="resume checkpoints made under another torch/code version")
    ap.add_argument("--ignore-orphans", action="store_true", help="do not fail on checkpoints/curves of runs absent from the manifest")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--ckpt-every", type=int, default=None, help="steps between checkpoints (default: eval_every)")
    ap.add_argument("--keep-ckpt", action="store_true")
    ap.add_argument("--interrupt-after", type=int, default=None, help="TEST ONLY: simulate crash after step k of the first unfinished run")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    dev = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    i, n = map(int, a.shard.split("/"))
    assert 0 <= i < n
    all_specs = read_manifest(a.manifest)
    mine = shard_of(all_specs, i, n)
    os.makedirs(a.out, exist_ok=True)
    if a.corpus and not os.path.exists(a.corpus):
        if not a.build_corpus:
            print(f"[optstudy] ERROR: --corpus {a.corpus} does not exist; build it (tools/build_corpus.py) or pass "
                  f"--build-corpus for a development stdlib corpus", flush=True)
            sys.exit(4)
        from .data import build_corpus, save_corpus
        save_corpus(build_corpus(), a.corpus)
    if a.resume and not a.ignore_orphans:
        orph = find_orphans(a.out, {run_id_of(s) for s in all_specs})
        if orph:
            print(f"[optstudy] ERROR: {len(orph)} checkpoint/curve file(s) in {a.out} belong to no run of this manifest "
                  f"(was the design/spec edited after an interruption?): {orph[:5]}. Refusing to resume; remove them or "
                  f"pass --ignore-orphans.", flush=True)
            sys.exit(3)
    failures = 0
    print(f"[optstudy] shard {i}/{n}: {len(mine)} runs, device={dev}", flush=True)
    for s in mine:
        rid = run_id_of(s)
        if a.resume and os.path.exists(os.path.join(a.out, rid + ".json")):
            print(f"[skip] {rid}", flush=True); continue
        try:
            r = run_one(s, a.out, a.corpus, dev, resume=a.resume, ckpt_every=a.ckpt_every,
                        interrupt_at=a.interrupt_after, keep_ckpt=a.keep_ckpt, allow_env_change=a.allow_env_change)
            print(f"[done] {rid} {s['optimizer']} lr={s['lr']} seed={s['seed']} status={r['status']} "
                  f"val={r['final_val_loss']} t={r['train_seconds']:.1f}s", flush=True)
        except Interrupted as e:
            print(f"[interrupted] {rid} at step {e}", flush=True); sys.exit(75)
        except (ResumeMismatch, DataMismatch) as e:
            print(f"[FATAL] {rid}: {e}", flush=True)
            _atomic_json(os.path.join(a.out, rid + ".error.json"), dict(spec=s, error=f"{type(e).__name__}: {e}"))
            sys.exit(5)
        except Exception:
            failures += 1
            traceback.print_exc()
            _atomic_json(os.path.join(a.out, rid + ".error.json"), dict(spec=s, error=traceback.format_exc()))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
