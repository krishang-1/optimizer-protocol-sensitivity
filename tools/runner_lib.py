"""Runtime helpers embedded in the Colab/Kaggle notebooks (also importable locally, so it is unit-testable).

Pure standard library. Everything here is non-GPU logic: restore/sync of results to persistent storage, a
restart-safe supervisor around `python -m optstudy.run`, heartbeat, session-deadline handling, benchmark and zipping.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

CKPT_DIRS = {"ckpt", "ckpts", "checkpoint", "checkpoints"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_write(path, text: str) -> None:
    path = str(path)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- file sync
def _iter_files(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and ".tmp" not in p.name and not p.name.startswith("."):
            yield p


def sync_dir(src, dst, quiet_s: float = 0.0) -> int:
    """Copy new/changed files src -> dst (atomic per file: copy to a hidden temp name, then rename).
    Files modified less than `quiet_s` seconds ago are skipped (they may be mid-write) unless quiet_s == 0.
    Returns number of files copied. Never deletes anything."""
    src, dst = Path(src), Path(dst)
    if not src.exists():
        return 0
    if src.resolve() == dst.resolve():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    n, now = 0, time.time()
    for p in _iter_files(src):
        st = p.stat()
        if quiet_s and now - st.st_mtime < quiet_s:
            continue
        q = dst / p.relative_to(src)
        try:
            qs = q.stat()
            if qs.st_size == st.st_size and int(qs.st_mtime) >= int(st.st_mtime):
                continue
        except FileNotFoundError:
            pass
        q.parent.mkdir(parents=True, exist_ok=True)
        tmp = q.parent / f".{q.name}.tmp{os.getpid()}"
        try:
            shutil.copy2(p, tmp)
            os.replace(tmp, q)
            n += 1
        except OSError as e:  # e.g. Drive hiccup: next sync retries
            log(f"sync warning for {p.name}: {e}")
            try:
                tmp.unlink()
            except OSError:
                pass
    return n


def count_done(out) -> int:
    out = Path(out)
    if not out.exists():
        return 0
    return sum(1 for p in out.glob("*.json")
               if not p.name.endswith(".error.json") and p.name not in ("heartbeat.json", "env_info.json")
               and not p.name.startswith(".") and ".tmp" not in p.name)


def count_errors(out) -> int:
    out = Path(out)
    return len(list(out.glob("*.error.json"))) if out.exists() else 0


def activity_sig(out):
    """(file count, newest mtime, total size) of run files: changes whenever the runner makes progress."""
    n, m, s = 0, 0.0, 0
    out = Path(out)
    if not out.exists():
        return (0, 0.0, 0)
    for p in out.rglob("*"):
        if p.is_file() and p.name != "heartbeat.json" and not p.name.startswith("."):
            st = p.stat()
            n += 1
            m = max(m, st.st_mtime)
            s += st.st_size
    return (n, m, s)


def expected_runs(manifest, shard: int, nshards: int):
    """Number of runs in this shard (de-duplicated like the runner), or None if unknown."""
    try:
        from optstudy.run import read_manifest  # type: ignore
        return len([1 for k, _ in enumerate(read_manifest(manifest)) if k % nshards == shard])
    except Exception:
        pass
    try:
        lines = [l for l in Path(manifest).read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
        return len([1 for k in range(len(lines)) if k % nshards == shard])
    except OSError:
        return None


# ----------------------------------------------------------------------------- heartbeat
def write_heartbeat(path, **fields) -> None:
    fields.update(ts=time.time(), iso=time.strftime("%Y-%m-%dT%H:%M:%S%z"), pid=os.getpid())
    try:
        atomic_write(path, json.dumps(fields, indent=1, default=str))
    except OSError as e:
        log(f"heartbeat write failed: {e}")


# ----------------------------------------------------------------------------- supervisor
def build_cmd(manifest, shard, nshards, out, extra: str = "", python: str | None = None, corpus=None) -> list[str]:
    """`corpus` (path of the corpus snapshot) is passed as --corpus to EVERY shard/session (audit B1)."""
    cmd = [python or sys.executable, "-m", "optstudy.run", "--manifest", str(manifest),
           "--shard", f"{shard}/{nshards}", "--out", str(out), "--resume"]
    if corpus is not None:
        cmd += ["--corpus", str(corpus)]
    return cmd + (shlex.split(extra) if extra else [])


def corpus_fingerprint(path) -> str:
    """Same algorithm as optstudy.data (sha1 over uint8 train, val, test; 16 hex chars), numpy only."""
    import hashlib
    import numpy as np
    z = np.load(str(path))
    h = hashlib.sha1()
    for k in ("train", "val", "test"):
        h.update(np.ascontiguousarray(z[k], dtype=np.uint8).tobytes())
    return h.hexdigest()[:16]


def check_manifest_corpus(manifest, corpus, allow_unpinned: bool = False) -> str:
    """Refuse to start when the corpus snapshot is not the one the manifest was built for.  Returns the fingerprint."""
    fp = corpus_fingerprint(corpus)
    pins = set()
    for l in Path(manifest).read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            pins.add(json.loads(l).get("data_fingerprint"))
    if pins - {None, fp}:
        raise RuntimeError(f"corpus {corpus} has fingerprint {fp} but the manifest pins {sorted(p for p in pins if p)}: "
                           f"wrong corpus file for this manifest")
    if None in pins and not allow_unpinned:
        raise RuntimeError("manifest runs do not pin a data_fingerprint (rebuild the manifest with make_manifest.py --corpus corpus.npz) "
                           "or set ALLOW_UNPINNED_DATA=True for development")
    return fp


def _kill_group(proc: subprocess.Popen, grace_s: float) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    t0 = time.time()
    while proc.poll() is None and time.time() - t0 < grace_s:
        time.sleep(0.2)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def _pump(stream, logf):
    for line in iter(stream.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
        try:
            logf.write(line)
            logf.flush()
        except ValueError:
            pass


def run_supervised(cmd, out, persist=None, deadline_ts: float | None = None, sync_every_s: float = 300.0,
                   stall_s: float = 1500.0, max_no_progress: int = 3, backoff_s: float = 5.0,
                   expected: int | None = None, heartbeat_extra: dict | None = None, env: dict | None = None,
                   poll_s: float = 1.0, term_grace_s: float = 60.0, log_name: str = "runner.log") -> dict:
    """Run `cmd` until finished, restarting it after crashes/hangs; stop cleanly before `deadline_ts`.

    Returns {"reason": complete|complete_with_errors|time_limit|gave_up|interrupted, restarts, done, expected, ...}.
    Syncs `out` -> `persist` every `sync_every_s` seconds, after every process exit and in the final step.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hb_path = out / "heartbeat.json"
    persist = Path(persist) if persist else None
    if persist:
        persist.mkdir(parents=True, exist_ok=True)
    proc_env = dict(os.environ, PYTHONUNBUFFERED="1", **(env or {}))
    t_start = time.time()
    restarts = no_progress = 0
    reason, rc = None, None
    last_sync = time.time()
    state = "starting"

    def heartbeat(state_, **kw):
        write_heartbeat(hb_path, state=state_, done=count_done(out), errors=count_errors(out), expected=expected,
                        restarts=restarts, elapsed_s=round(time.time() - t_start, 1),
                        seconds_to_deadline=(round(deadline_ts - time.time(), 1) if deadline_ts else None),
                        last_rc=rc, **(heartbeat_extra or {}), **kw)

    def do_sync(final=False):
        if persist:
            n = sync_dir(out, persist, quiet_s=0.0 if final else 2.0)
            if n:
                log(f"synced {n} file(s) -> {persist}")

    logf = open(out / log_name, "a", encoding="utf-8")
    try:
        while reason is None:
            if deadline_ts and time.time() >= deadline_ts:
                reason = "time_limit"
                break
            done_before = count_done(out)
            log(f"starting runner (restart #{restarts}): {' '.join(shlex.quote(c) for c in cmd)}")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                    env=proc_env, start_new_session=True)
            th = threading.Thread(target=_pump, args=(proc.stdout, logf), daemon=True)
            th.start()
            sig, sig_t = activity_sig(out), time.time()
            killed_for = None
            while proc.poll() is None:
                time.sleep(poll_s)
                now = time.time()
                new_sig = activity_sig(out)
                if new_sig != sig:
                    sig, sig_t = new_sig, now
                heartbeat("running", child_pid=proc.pid, last_activity_s=round(now - sig_t, 1))
                if now - last_sync >= sync_every_s:
                    do_sync()
                    last_sync = now
                if deadline_ts and now >= deadline_ts:
                    log("session deadline reached: stopping the runner cleanly (SIGTERM, then SIGKILL)")
                    _kill_group(proc, term_grace_s)
                    killed_for = "time_limit"
                    break
                if stall_s and now - sig_t > stall_s:
                    log(f"no file activity for {now - sig_t:.0f}s (> stall limit): killing hung runner")
                    _kill_group(proc, 10)
                    killed_for = "stall"
                    break
            th.join(timeout=5)
            rc = proc.poll()
            do_sync(final=True)
            last_sync = time.time()
            done_now = count_done(out)
            if killed_for == "time_limit":
                reason = "time_limit"
            elif rc == 0:
                reason = "complete"
            else:
                progressed = done_now > done_before
                no_progress = 0 if progressed else no_progress + 1
                log(f"runner exited rc={rc} ({killed_for or 'crash/exit'}); done {done_before} -> {done_now}; "
                    f"no-progress restarts {no_progress}/{max_no_progress}")
                if no_progress >= max_no_progress:
                    reason = "gave_up"
                    if rc == 1 and expected is not None and done_now + count_errors(out) >= expected:
                        reason = "complete_with_errors"
                    break
                restarts += 1
                heartbeat("restarting")
                time.sleep(min(backoff_s * max(no_progress, 1), 60))
        return {"reason": reason, "restarts": restarts, "done": count_done(out), "errors": count_errors(out),
                "expected": expected, "last_rc": rc, "elapsed_s": time.time() - t_start}
    except KeyboardInterrupt:
        reason = "interrupted"
        try:
            _kill_group(proc, 15)  # noqa: F821
        except Exception:
            pass
        return {"reason": reason, "restarts": restarts, "done": count_done(out), "errors": count_errors(out),
                "expected": expected, "last_rc": rc, "elapsed_s": time.time() - t_start}
    finally:
        heartbeat("finished:" + str(reason))
        do_sync(final=True)
        logf.close()
        do_sync(final=True)


# ----------------------------------------------------------------------------- benchmark
def tokens_per_step(spec: dict) -> int:
    bs = int(spec.get("batch_size", 8))
    m = spec.get("model") or {"preset": "tiny"}
    try:
        from optstudy.model import resolve_config  # type: ignore
        L = int(resolve_config(m)["seq_len"])
    except Exception:
        L = int(m.get("seq_len", 128)) if isinstance(m, dict) else 128
    return bs * L


def benchmark(manifest, optimizers=None, steps: int = 100, workdir="bench", python=None, extra: str = "",
              env=None, timeout_s: float = 3600.0, corpus=None) -> dict:
    """Run ~`steps` training steps per optimizer using the manifest's own spec for that optimizer; return
    {optimizer: tokens/s}. Uses the runner's recorded `train_seconds` (falls back to wall time)."""
    specs = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip() and not l.startswith("#")]
    first = {}
    for s in specs:
        first.setdefault(s["optimizer"], s)
    names = list(optimizers) if optimizers else list(first)
    workdir = Path(workdir)
    res, detail = {}, {}
    for name in names:
        if name not in first:
            log(f"benchmark: optimizer {name!r} not in manifest, skipped")
            continue
        spec = {k: v for k, v in first[name].items() if k not in ("run_id", "stage")}
        tps_step = tokens_per_step(spec)
        spec.update(token_budget=steps * tps_step, seed=987654, eval_every=max(steps, 1))
        d = workdir / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        (d / "m.jsonl").write_text(json.dumps(spec, sort_keys=True) + "\n")
        cmd = [python or sys.executable, "-m", "optstudy.run", "--manifest", str(d / "m.jsonl"), "--shard", "0/1",
               "--out", str(d / "out")] + (["--corpus", str(corpus)] if corpus is not None else []) + (shlex.split(extra) if extra else [])
        t0 = time.time()
        p = subprocess.run(cmd, env=dict(os.environ, **(env or {})), capture_output=True, text=True, timeout=timeout_s)
        wall = time.time() - t0
        js = list((d / "out").glob("*.json")) if (d / "out").exists() else []
        js = [j for j in js if not j.name.endswith(".error.json")]
        if p.returncode != 0 or not js:
            log(f"benchmark {name}: FAILED rc={p.returncode}\n{p.stdout[-800:]}\n{p.stderr[-800:]}")
            continue
        r = json.loads(js[0].read_text())
        toks = r.get("tokens") or steps * tps_step
        sec = r.get("train_seconds") or wall
        res[name] = toks / sec
        detail[name] = {"tokens": toks, "train_seconds": sec, "wall_s": wall, "status": r.get("status")}
        log(f"benchmark {name:<12} {res[name]:12.0f} tokens/s  ({toks} tokens in {sec:.1f}s, status={r.get('status')})")
    out = {"tokens_per_s": res, "detail": detail, "steps": steps, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return out


# ----------------------------------------------------------------------------- zip / env
def zip_results(out, zip_path, with_ckpt: bool = False) -> int:
    out, zip_path = Path(out), Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(".zip.tmp")
    n = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if not p.is_file() or ".tmp" in p.name or p.name.startswith("."):
                continue
            rel = p.relative_to(out)
            if (p.name.endswith(".ckpt") or CKPT_DIRS & {x.lower() for x in rel.parts[:-1]}) and not with_ckpt:
                continue
            z.write(p, rel.as_posix())
            n += 1
    tmp.replace(zip_path)
    return n


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": sys.platform}
    for mod in ("torch", "numpy", "scipy", "matplotlib"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import torch  # type: ignore
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
            info["n_gpu"] = torch.cuda.device_count()
    except Exception:
        info["cuda_available"] = False
    return info


# ----------------------------------------------------------------------------- code acquisition
def find_first(candidates):
    import glob
    for c in candidates:
        if not c:
            continue
        hits = sorted(glob.glob(str(c)))
        if hits:
            return Path(hits[0])
    return None


def get_code(source: str, code_dir, repo_url=None, ref="main", zip_candidates=(), token=None) -> Path:
    """Return a directory to put on sys.path that contains the `optstudy/` package."""
    code_dir = Path(code_dir)
    if source == "installed":
        return code_dir
    if source == "zip":
        z = find_first(zip_candidates)
        if z is None:
            raise FileNotFoundError(f"optstudy.zip not found in any of {list(map(str, zip_candidates))}; upload it "
                                    "(Colab: Files sidebar or Drive; Kaggle: add as a Dataset)")
        if code_dir.exists():
            shutil.rmtree(code_dir)
        code_dir.mkdir(parents=True)
        with zipfile.ZipFile(z) as zf:
            root = code_dir.resolve()
            for m in zf.infolist():
                t = (root / m.filename).resolve()
                if root != t and root not in t.parents:
                    raise ValueError(f"unsafe path in zip: {m.filename}")
            zf.extractall(code_dir)
        log(f"unzipped {z} -> {code_dir}")
    elif source == "git":
        url = repo_url
        if token and url.startswith("https://"):
            url = url.replace("https://", f"https://x-access-token:{token}@", 1)
        if code_dir.exists():
            shutil.rmtree(code_dir)
        shown = repo_url
        log(f"git clone {shown} (ref {ref})")
        r = subprocess.run(["git", "clone", "--quiet", url, str(code_dir)], capture_output=True, text=True)
        if r.returncode != 0:
            msg = (r.stderr or r.stdout).replace(token or "\0", "***")
            raise RuntimeError(f"git clone failed: {msg.strip()[-500:]}")
        r = subprocess.run(["git", "-C", str(code_dir), "checkout", "--quiet", ref], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"git checkout {ref} failed: {r.stderr.strip()[-300:]}")
        sha = subprocess.run(["git", "-C", str(code_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        log(f"code at commit {sha}")
    else:
        raise ValueError(f"CODE_SOURCE must be git|zip|installed, got {source!r}")
    if not (code_dir / "optstudy" / "__init__.py").exists():
        raise FileNotFoundError(f"{code_dir}/optstudy/__init__.py missing: the zip/repo must contain the optstudy package "
                                "at its top level")
    return code_dir


def file_sha(path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
