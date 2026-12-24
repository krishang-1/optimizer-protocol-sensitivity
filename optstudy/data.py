"""Offline byte-level corpus built from the Python standard-library sources.

* vocab = 256 (raw bytes, no tokenizer).
* Split is BY FILE and decided by a hash of the relative path (sha1(relpath) mod 1000:
  <900 train, <950 val, else test) so a file can never be in two splits and the
  assignment does not change when other files appear/disappear.
* Files are visited in sorted relative-path order; each file's bytes are followed by
  a single 0x00 separator byte.
* PAIRED data order: batch(seed, step) is a pure function of (seed, step, batch_size,
  seq_len, split data).  It does not depend on the optimizer, model or any global RNG,
  so (a) every optimizer sees the identical batch sequence for a seed and (b) the
  "data-loader position" of a run is just its step counter (trivial exact resume).
* The stdlib differs between Python versions.  The stdlib corpus is a DEVELOPMENT/TEST corpus only (about 9 MB of
  highly repetitive code, split by path hash, ~18% of val 48-grams also occur in train; see docs/AUDIT.md B3).  For a
  real study build a content-hash-split snapshot with `tools/build_corpus.py` and pass `--corpus corpus.npz` to EVERY
  session.  `fingerprint` (sha1 of the three splits) is stored in every result, can be pinned in the spec
  (`data_fingerprint`, which is then part of the run id) and is verified by the runner, by resume and by merge.
"""
from __future__ import annotations
import hashlib, os, sys, sysconfig, functools
import numpy as np
import torch

VOCAB = 256
EXCLUDE_DIRS = {"site-packages", "dist-packages", "__pycache__"}


def stdlib_root() -> str:
    return sysconfig.get_paths()["stdlib"]


def list_files(root: str | None = None):
    root = root or stdlib_root()
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in EXCLUDE_DIRS)
        for fn in fns:
            if fn.endswith(".py"):
                out.append(os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, "/"))
    return sorted(out)


def split_of(relpath: str) -> str:
    u = int(hashlib.sha1(relpath.encode()).hexdigest()[:8], 16) % 1000
    return "train" if u < 900 else ("val" if u < 950 else "test")


class Corpus:
    def __init__(self, train, val, test, files):
        self.splits = {"train": train, "val": val, "test": test}
        self.files = files  # {split: [relpaths]}
        self.fingerprint = fingerprint_of_splits(train, val, test)

    def __getitem__(self, s):
        return self.splits[s]


def build_corpus(root: str | None = None, max_bytes_per_split: int | None = 40_000_000) -> Corpus:
    root = root or stdlib_root()
    bufs = {"train": [], "val": [], "test": []}
    files = {"train": [], "val": [], "test": []}
    sizes = {k: 0 for k in bufs}
    for rel in list_files(root):
        sp = split_of(rel)
        if max_bytes_per_split and sizes[sp] >= max_bytes_per_split:
            continue
        with open(os.path.join(root, rel), "rb") as f:
            b = f.read() + b"\x00"
        bufs[sp].append(b); files[sp].append(rel); sizes[sp] += len(b)
    arr = {k: np.frombuffer(b"".join(v), dtype=np.uint8).copy() for k, v in bufs.items()}
    return Corpus(arr["train"], arr["val"], arr["test"], files)


def save_corpus(c: Corpus, path: str):
    np.savez_compressed(path, train=c["train"], val=c["val"], test=c["test"])


def fingerprint_of_splits(train: np.ndarray, val: np.ndarray, test: np.ndarray) -> str:
    """Same value as Corpus.fingerprint (tools/build_corpus.py and tools/common.py reproduce it without torch)."""
    h = hashlib.sha1()
    for a in (train, val, test):
        h.update(np.ascontiguousarray(a, dtype=np.uint8).tobytes())
    return h.hexdigest()[:16]


def check_epoch_budget(token_budget: int, train_tokens: int, epochs_allowed: float | None) -> float:
    """Epochs of the train split a run of `token_budget` tokens consumes; raises ValueError when it exceeds
    `epochs_allowed` (None disables the check).  A budget beyond ~1 epoch measures memorisation speed, not
    generalisation (docs/AUDIT.md B3)."""
    if train_tokens <= 0:
        raise ValueError("train split is empty")
    epochs = token_budget / train_tokens
    if epochs_allowed is not None and token_budget > epochs_allowed * train_tokens * (1 + 1e-9):
        raise ValueError(f"token_budget {token_budget:,} = {epochs:.2f} epochs of the {train_tokens:,}-token train split "
                         f"> epochs_allowed={epochs_allowed}. Use a larger corpus (tools/build_corpus.py), a smaller "
                         f"budget, or set epochs_allowed explicitly (and say so in the write-up).")
    return epochs


def load_corpus_file(path: str) -> Corpus:
    z = np.load(path)
    return Corpus(z["train"], z["val"], z["test"], {})


@functools.lru_cache(maxsize=4)
def get_corpus(path: str | None = None) -> Corpus:
    if path:
        if not os.path.exists(path):
            raise FileNotFoundError(f"corpus snapshot {path} does not exist (build it with tools/build_corpus.py or "
                                    f"`python -m optstudy.data build {path}`); refusing to silently build a different corpus")
        return load_corpus_file(path)
    return build_corpus()   # development corpus (this machine's stdlib): NOT comparable across sessions


def get_batch(arr: np.ndarray, seed: int, step: int, batch_size: int, seq_len: int):
    """Training batch for (seed, step). Pure function; identical for every optimizer."""
    rng = np.random.default_rng([int(seed), int(step), 0xDA7A])
    starts = rng.integers(0, len(arr) - seq_len - 1, size=batch_size)
    idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
    w = torch.from_numpy(arr[idx].astype(np.int64))
    return w[:, :-1].contiguous(), w[:, 1:].contiguous()


def eval_windows(arr: np.ndarray, n_seqs: int, seq_len: int):
    """Fixed evenly-spaced evaluation windows (independent of seed/optimizer)."""
    starts = np.linspace(0, len(arr) - seq_len - 2, n_seqs).astype(np.int64)
    idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
    w = torch.from_numpy(arr[idx].astype(np.int64))
    return w[:, :-1].contiguous(), w[:, 1:].contiguous()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "build":
        c = build_corpus(); save_corpus(c, sys.argv[2])
        print({k: len(v) for k, v in c.splits.items()}, c.fingerprint)
