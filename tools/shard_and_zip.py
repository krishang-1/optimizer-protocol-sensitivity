#!/usr/bin/env python3
"""Shard a manifest, bundle code + manifest for upload, and zip results.

  shard_and_zip.py shards  --manifest m.jsonl --nshards 4 --out-dir shards/
        writes shard_<i>_of_<N>.jsonl (INFORMATIONAL, e.g. for inspection: the runner always uses the full manifest + --shard i/N,
        so run_ids/ordering stay identical everywhere) and shards.json with run ids + counts per shard.
  shard_and_zip.py bundle  --src /path/to/optstudy_pkg_parent --out optstudy.zip
        zips the `optstudy/` package (no __pycache__/.git) for upload to Colab/Drive/Kaggle dataset.
  shard_and_zip.py kit     --src ... --manifest m.jsonl --nshards N --out-dir upload_kit/
        everything to upload in one folder (optstudy.zip, manifest.jsonl, tools, notebooks, shards.json).
  shard_and_zip.py zip-results --results results/ --out results_shard0.zip [--with-ckpt]
        zips run files (+ heartbeat) of a results dir for download / upload to chat.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import index_path, load_manifest_with_ids, manifest_sha, shard_indices, strip_meta  # noqa: E402

EXCLUDE_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints", ".pytest_cache", "node_modules", ".venv", "build", "dist"}
EXCLUDE_SUFFIX = (".pyc", ".pyo", ".so.dbg")


def cmd_shards(manifest: Path, n: int, out_dir: Path) -> dict:
    specs = load_manifest_with_ids(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"manifest_sha": manifest_sha(manifest), "n_runs": len(specs), "nshards": n, "shards": {}}
    seen = set()
    for i in range(n):
        idx = shard_indices(len(specs), i, n)
        with open(out_dir / f"shard_{i}_of_{n}.jsonl", "w") as f:
            for j in idx:
                f.write(json.dumps(strip_meta(specs[j]), sort_keys=True) + "\n")
        ids = [specs[j]["run_id"] for j in idx]
        assert not (seen & set(ids)), "shard overlap"
        seen |= set(ids)
        info["shards"][str(i)] = {"n_runs": len(ids), "run_ids": ids}
    assert len(seen) == len(specs), "some runs unassigned (duplicate run_ids?)"
    (out_dir / "shards.json").write_text(json.dumps(info, indent=2))
    return info


def cmd_bundle(src: Path, out: Path, pkg: str = "optstudy") -> int:
    pdir = src / pkg
    if not (pdir / "__init__.py").exists():
        raise SystemExit(f"{pdir}/__init__.py not found: --src must be the directory CONTAINING the '{pkg}' package")
    n = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pdir.rglob("*")):
            if p.is_dir() or EXCLUDE_DIRS & set(p.relative_to(src).parts) or p.name.endswith(EXCLUDE_SUFFIX):
                continue
            z.write(p, p.relative_to(src).as_posix())
            n += 1
        for extra in ("pyproject.toml", "requirements.txt", "setup.py", "setup.cfg"):
            if (src / extra).exists():
                z.write(src / extra, extra)
                n += 1
    return n


def cmd_zip_results(results: Path, out: Path, with_ckpt: bool = False) -> int:
    n = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(results.rglob("*")):
            if not p.is_file() or ".tmp" in p.name or p.name.startswith("."):
                continue
            rel = p.relative_to(results)
            is_ck = (bool({"ckpt", "ckpts", "checkpoint", "checkpoints"} & {x.lower() for x in rel.parts[:-1]})
                     or p.name.endswith(".ckpt"))
            if is_ck and not with_ckpt:
                continue
            z.write(p, rel.as_posix())
            n += 1
    tmp.replace(out)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shards"); s.add_argument("--manifest", required=True); s.add_argument("--nshards", type=int, required=True); s.add_argument("--out-dir", required=True)
    b = sub.add_parser("bundle"); b.add_argument("--src", required=True); b.add_argument("--out", required=True)
    k = sub.add_parser("kit"); k.add_argument("--src", required=True); k.add_argument("--manifest", required=True); k.add_argument("--nshards", type=int, required=True); k.add_argument("--out-dir", required=True); k.add_argument("--corpus", help="corpus.npz snapshot to ship in the kit (the notebooks require it)")
    z = sub.add_parser("zip-results"); z.add_argument("--results", required=True); z.add_argument("--out", required=True); z.add_argument("--with-ckpt", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "shards":
        info = cmd_shards(Path(a.manifest), a.nshards, Path(a.out_dir))
        print(f"{info['n_runs']} runs -> " + ", ".join(f"shard{i}:{v['n_runs']}" for i, v in info["shards"].items()))
    elif a.cmd == "bundle":
        print(f"zipped {cmd_bundle(Path(a.src), Path(a.out))} files -> {a.out}")
    elif a.cmd == "kit":
        out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
        n = cmd_bundle(Path(a.src), out / "optstudy.zip")
        shutil.copy2(a.manifest, out / "manifest.jsonl")
        if index_path(a.manifest).exists():
            shutil.copy2(index_path(a.manifest), out / "manifest.jsonl.index.json")
        cmd_shards(Path(a.manifest), a.nshards, out / "shards")
        if a.corpus:
            shutil.copy2(a.corpus, out / "corpus.npz")
            if Path(str(a.corpus) + ".meta.json").exists():
                shutil.copy2(str(a.corpus) + ".meta.json", out / "corpus.npz.meta.json")
        else:
            print("warning: no --corpus given: the notebooks refuse to run without corpus.npz next to the manifest", file=sys.stderr)
        here = Path(__file__).resolve().parent
        (out / "tools").mkdir(exist_ok=True)
        for t in here.glob("*.py"):
            shutil.copy2(t, out / "tools" / t.name)
        for nb in (here.parent / "notebooks").glob("*.ipynb"):
            shutil.copy2(nb, out / nb.name)
        if not list(out.glob("*.ipynb")):
            print("warning: no notebooks found; run tools/build_notebooks.py first", file=sys.stderr)
        print(f"kit in {out}: optstudy.zip ({n} files), manifest.jsonl, shards/, tools/, notebooks")
    else:
        print(f"zipped {cmd_zip_results(Path(a.results), Path(a.out), a.with_ckpt)} files -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
