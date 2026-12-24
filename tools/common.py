"""Shared helpers for the optstudy cloud tools (stdlib + optional PyYAML)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

# Keys that are bookkeeping, not part of the run's identity (and NOT accepted by the real optstudy runner,
# which rejects unknown spec keys -> manifest lines are written without them unless --keep-meta).
META_KEYS = ("run_id", "stage")
ID_EXCLUDE = META_KEYS


def _plain(o: Any) -> Any:
    if isinstance(o, tuple):
        return [_plain(x) for x in o]
    if isinstance(o, list):
        return [_plain(x) for x in o]
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    return o


def canonical_json(obj: Any) -> str:
    return json.dumps(_plain(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def spec_hash(spec: dict, n: int = 10) -> str:
    core = {k: v for k, v in spec.items() if k not in ID_EXCLUDE}
    return hashlib.sha1(canonical_json(core).encode()).hexdigest()[:n]


def fallback_run_id(spec: dict) -> str:
    """Stand-in id used when the real optstudy cannot be imported: sha1(canonical raw spec)[:16].
    NOTE the real optstudy hashes the *normalised* spec (defaults filled), so ids differ from it."""
    return spec_hash(spec, 16)


_ID_FN = {}


def get_id_fn(mode: str = "auto"):
    """Return (fn, source). mode: auto | real | fallback (env OPTSTUDY_ID_MODE overrides 'auto').
    'real' uses optstudy.run.run_id_of so manifest ids equal the ids the runner writes results under."""
    mode = os.environ.get("OPTSTUDY_ID_MODE", mode) if mode == "auto" else mode
    if mode in _ID_FN:
        return _ID_FN[mode]
    res = None
    if mode in ("auto", "real"):
        try:
            from optstudy.run import run_id_of  # type: ignore
            res = (run_id_of, "optstudy.run.run_id_of")
        except Exception as e:  # torch missing, package missing, ...
            if mode == "real":
                raise SystemExit(f"--id-mode real but optstudy.run is not importable: {e!r}")
            import sys
            print(f"note: optstudy.run not importable ({type(e).__name__}); using FALLBACK run ids. Results "
                  f"produced by the real runner will use its own ids -> generate the manifest where optstudy "
                  f"imports (or keep the .index.json sidecar next to the manifest).", file=sys.stderr)
    if res is None:
        res = (fallback_run_id, "fallback-sha1-raw-spec")
    _ID_FN[mode] = res
    return res


def make_run_id(spec: dict, mode: str = "auto") -> str:
    """Stable id: depends only on spec content (not on list order or design layout)."""
    core = {k: v for k, v in spec.items() if k not in META_KEYS}
    return get_id_fn(mode)[0](core)


def strip_meta(spec: dict) -> dict:
    return {k: v for k, v in spec.items() if k not in META_KEYS}


def index_path(manifest) -> Path:
    return Path(str(manifest) + ".index.json")


def write_index(manifest, specs: list[dict], id_source: str, extra: dict | None = None) -> None:
    idx = {"manifest_sha": manifest_sha(manifest), "id_source": id_source, "n_runs": len(specs),
           "runs": [{"k": k, "run_id": s["run_id"], "stage": s.get("stage")} for k, s in enumerate(specs)]}
    idx.update(extra or {})
    atomic_write_text(index_path(manifest), json.dumps(idx, indent=1))


def load_manifest_with_ids(path, id_mode: str = "auto") -> list[dict]:
    """Manifest specs, each annotated with 'run_id' (and 'stage' if known).
    Order of preference for ids: spec's own run_id key > valid .index.json sidecar > recompute."""
    specs = read_manifest(path)
    seen, out = set(), []
    idx = None
    ip = index_path(path)
    if ip.exists():
        try:
            j = json.loads(ip.read_text())
            if j.get("manifest_sha") == manifest_sha(path) and len(j.get("runs", [])) == len(specs):
                idx = j["runs"]
        except (json.JSONDecodeError, OSError):
            idx = None
    for k, s in enumerate(specs):
        s = dict(s)
        if "run_id" not in s:
            if idx is not None:
                s["run_id"] = idx[k]["run_id"]
                if idx[k].get("stage") is not None:
                    s.setdefault("stage", idx[k]["stage"])
            else:
                s["run_id"] = make_run_id(s, id_mode)
        if s["run_id"] in seen:  # runner de-duplicates identical specs
            continue
        seen.add(s["run_id"])
        out.append(s)
    return out


def read_manifest(path: str | os.PathLike) -> list[dict]:
    specs = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                specs.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln}: bad JSON ({e})") from e
    return specs


def write_manifest(path: str | os.PathLike, specs: Iterable[dict], keep_meta: bool = True) -> None:
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for s in specs:
            if not keep_meta:
                s = strip_meta(s)
            f.write(json.dumps(_plain(s), sort_keys=True) + "\n")
    os.replace(tmp, path)


def manifest_sha(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def shard_indices(n_runs: int, shard: int, nshards: int) -> list[int]:
    """Contract: runs are assigned to shards by index mod N."""
    return [i for i in range(n_runs) if i % nshards == shard]


def parse_shard(s: str) -> tuple[int, int]:
    a, b = s.split("/")
    i, n = int(a), int(b)
    if not (0 <= i < n):
        raise ValueError(f"bad shard {s!r}")
    return i, n


def load_structured(path: str | os.PathLike) -> Any:
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".yaml", ".yml")):
        import yaml  # lazy
        return yaml.safe_load(text)
    return json.loads(text)


def get_dotted(d: dict, key: str, default=None):
    cur: Any = d
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_throughput(path: str | os.PathLike) -> dict[str, float]:
    d = json.loads(Path(path).read_text())
    if "tokens_per_s" in d and isinstance(d["tokens_per_s"], dict):
        d = d["tokens_per_s"]
    return {k: float(v) for k, v in d.items()}


# ----------------------------------------------------------------------------- corpus snapshots (numpy only)
def corpus_info(path) -> dict:
    """Fingerprint and split sizes of a corpus .npz snapshot, WITHOUT importing torch / optstudy.  The fingerprint
    algorithm is the one of optstudy.data (sha1 over the uint8 bytes of train, val, test; first 16 hex chars)."""
    import numpy as np
    z = np.load(path)
    h = hashlib.sha1()
    sizes = {}
    for k in ("train", "val", "test"):
        a = np.ascontiguousarray(z[k], dtype=np.uint8)
        h.update(a.tobytes())
        sizes[k] = int(a.size)
    return {"fingerprint": h.hexdigest()[:16], "train_tokens": sizes["train"], "val_tokens": sizes["val"],
            "test_tokens": sizes["test"]}
