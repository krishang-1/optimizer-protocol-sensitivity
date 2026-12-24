#!/usr/bin/env python3
"""Build a byte-level corpus snapshot (corpus.npz + corpus.meta.json) from a downloadable text dataset.

Why (docs/AUDIT.md B3): the default stdlib corpus is ~9 MB of repetitive code split by PATH hash; planned token budgets are
20-90 epochs of it, ~18% of validation 48-grams also occur in train, and identical files land in different splits.  This tool

  * DEDUPES BY CONTENT (sha1 of the document bytes, not its path/id),
  * SPLITS BY CONTENT HASH (a document and any exact duplicate always land in the same split, independent of source order),
  * optionally removes validation/test documents of which more than --max-overlap of the bytes lie in 64-byte windows that also occur in train (--decontaminate, default on),
  * writes train/val/test as uint8 arrays (documents separated by byte 0x00, same format as optstudy.data) and a meta file
    holding counts, the measured val/test contamination and the fingerprint (the same value optstudy.data computes).

Sources (run on Colab/Kaggle; nothing is downloaded by the tests):
    --hf NAME [--hf-config C] [--hf-split S] [--text-field text]   Hugging Face `datasets` (streaming), needs `pip install datasets`
    --url URL [--url URL ...]                                        plain-text / .gz files over http(s)/file
    --text-dir DIR                                                   local *.txt files (also used by the unit tests)
Examples:
    python tools/build_corpus.py --out corpus.npz --hf Salesforce/wikitext --hf-config wikitext-103-raw-v1 --max-bytes 300000000
    python tools/build_corpus.py --out corpus.npz --url https://example.org/book.txt

Budget rule: with `epochs_allowed: 1` a run may use at most train_tokens tokens (printed at the end).  Plan token budgets from that.
Needs only numpy (+ `datasets` for --hf).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

SEP = b"\x00"
SHINGLE = 64          # bytes per window for the decontamination check
STRIDE = 32           # train windows are indexed every STRIDE bytes; eval windows at every position


# ----------------------------------------------------------------------------- sources
def iter_text_dir(path):
    for p in sorted(Path(path).rglob("*.txt")):
        yield p.read_bytes()


def iter_urls(urls, opener=urllib.request.urlopen, max_bytes=None):
    """Each URL is one document-stream: split on blank lines into documents (paragraph-level for plain books)."""
    for u in urls:
        with opener(u) as r:
            raw = r.read() if max_bytes is None else r.read(max_bytes)
        if u.endswith(".gz"):
            raw = gzip.decompress(raw)
        for chunk in raw.replace(b"\r\n", b"\n").split(b"\n\n\n"):
            yield chunk


def iter_hf(name, config=None, split="train", text_field="text", loader=None, streaming=True):
    if loader is None:
        from datasets import load_dataset  # type: ignore
        loader = load_dataset
    ds = loader(name, config, split=split, streaming=streaming) if config else loader(name, split=split, streaming=streaming)
    for row in ds:
        t = row[text_field]
        if t:
            yield t.encode("utf-8", errors="ignore")


# ----------------------------------------------------------------------------- core
def content_hash(b: bytes) -> str:
    """Identity of a document = its bytes with surrounding whitespace removed and CRLF normalised."""
    return hashlib.sha1(b.replace(b"\r\n", b"\n").strip()).hexdigest()


def split_of_hash(h: str, val_frac: float, test_frac: float) -> str:
    u = int(h[:8], 16) / 2 ** 32
    return "val" if u < val_frac else ("test" if u < val_frac + test_frac else "train")


def _windows(b: bytes, stride: int):
    return (hash(b[i:i + SHINGLE]) for i in range(0, len(b) - SHINGLE + 1, stride))


def covered_fraction(b: bytes, train_windows: set) -> float:
    """Fraction of the bytes of `b` that lie inside a 64-byte window also present in train.  Train windows are indexed every
    STRIDE bytes and `b` is scanned at every position, so a shared region of >= SHINGLE+STRIDE-1 bytes is always detected
    (shorter shared regions may be missed: the figure is a lower bound)."""
    n = len(b) - SHINGLE + 1
    if n <= 0:
        return 0.0
    diff = np.zeros(len(b) + 1, dtype=np.int64)
    for i in range(n):
        if hash(b[i:i + SHINGLE]) in train_windows:
            diff[i] += 1; diff[i + SHINGLE] -= 1
    return float((np.cumsum(diff[:-1]) > 0).mean())


def build(docs, val_frac=0.005, test_frac=0.005, min_bytes=1, max_docs=None, max_bytes=None, decontaminate=True,
          max_overlap=0.2, source="unknown") -> tuple[dict, dict]:
    """docs: iterable of bytes.  Returns ({'train','val','test': uint8 arrays}, meta)."""
    if not (0 < val_frac + test_frac < 1):
        raise ValueError("val_frac + test_frac must be in (0, 1)")
    seen, by_split = {}, {"train": {}, "val": {}, "test": {}}
    n_in = n_dup = n_short = total = 0
    for d in docs:
        if max_docs and n_in >= max_docs:
            break
        if max_bytes and total >= max_bytes:
            break
        n_in += 1
        d = d.replace(SEP, b"").replace(b"\r\n", b"\n").strip()
        if len(d) < min_bytes:
            n_short += 1
            continue
        h = content_hash(d)
        if h in seen:
            n_dup += 1
            continue
        seen[h] = True
        total += len(d)
        by_split[split_of_hash(h, val_frac, test_frac)][h] = d
    # contamination: 64-byte windows of train, indexed at stride; eval documents checked at every position
    dropped = {"val": 0, "test": 0}
    if decontaminate and by_split["train"]:
        train_w = set()
        for d in by_split["train"].values():
            train_w.update(_windows(d, STRIDE))
        for sp in ("val", "test"):
            for h, d in list(by_split[sp].items()):
                if covered_fraction(d, train_w) > max_overlap:
                    del by_split[sp][h]; dropped[sp] += 1
    out, meta_splits = {}, {}
    for sp, dd in by_split.items():
        b = SEP.join(dd[h] for h in sorted(dd)) + (SEP if dd else b"")     # sorted by hash: independent of source order
        out[sp] = np.frombuffer(b, dtype=np.uint8).copy()
        meta_splits[sp] = {"docs": len(dd), "bytes": int(out[sp].size)}
    contamination = {}
    if out["train"].size >= SHINGLE:
        tw = set()
        tb = out["train"].tobytes()
        tw.update(_windows(tb, STRIDE))
        for sp in ("val", "test"):
            eb = out[sp].tobytes()
            contamination[sp] = covered_fraction(eb, tw) if len(eb) >= SHINGLE else None
    fp = hashlib.sha1()
    for sp in ("train", "val", "test"):
        fp.update(out[sp].tobytes())
    meta = {"source": source, "docs_read": n_in, "exact_duplicates_dropped": n_dup, "too_short_dropped": n_short,
            "decontaminated_docs_dropped": dropped, "splits": meta_splits, "val_frac": val_frac, "test_frac": test_frac,
            "split_rule": "sha1(document bytes) -> u in [0,1): u<val_frac val, <val_frac+test_frac test, else train",
            "window_overlap_with_train": contamination, "window_bytes": SHINGLE,
            "window_overlap_note": "fraction of val/test bytes inside a 64-byte window that also occurs in train (lower bound)", "fingerprint": fp.hexdigest()[:16],
            "train_tokens": meta_splits["train"]["bytes"]}
    return out, meta


def save(out_path, arrays, meta):
    out_path = Path(out_path)
    np.savez_compressed(out_path, **arrays)
    Path(str(out_path) + ".meta.json").write_text(json.dumps(meta, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hf"); g.add_argument("--url", action="append"); g.add_argument("--text-dir")
    ap.add_argument("--hf-config"); ap.add_argument("--hf-split", default="train"); ap.add_argument("--text-field", default="text")
    ap.add_argument("--val-frac", type=float, default=0.005); ap.add_argument("--test-frac", type=float, default=0.005)
    ap.add_argument("--min-bytes", type=int, default=1)
    ap.add_argument("--max-docs", type=int); ap.add_argument("--max-bytes", type=int)
    ap.add_argument("--no-decontaminate", action="store_true"); ap.add_argument("--max-overlap", type=float, default=0.2)
    a = ap.parse_args(argv)
    if a.hf:
        docs, src = iter_hf(a.hf, a.hf_config, a.hf_split, a.text_field), f"hf:{a.hf}:{a.hf_config}:{a.hf_split}"
    elif a.url:
        docs, src = iter_urls(a.url, max_bytes=a.max_bytes), "url:" + ",".join(a.url)
    else:
        docs, src = iter_text_dir(a.text_dir), f"dir:{a.text_dir}"
    arrays, meta = build(docs, a.val_frac, a.test_frac, a.min_bytes, a.max_docs, a.max_bytes, not a.no_decontaminate, a.max_overlap, src)
    save(a.out, arrays, meta)
    print(json.dumps(meta, indent=1))
    print(f"\nwrote {a.out} (+ .meta.json). Fingerprint {meta['fingerprint']}; train {meta['train_tokens']:,} tokens -> with epochs_allowed=1 "
          f"keep every token_budget <= {meta['train_tokens']:,}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
