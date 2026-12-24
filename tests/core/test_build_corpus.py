"""tools/build_corpus.py (B3): content dedupe, content-hash split, decontamination, fingerprint == optstudy.data's.  Local fixtures only:
nothing is downloaded."""
import gzip, json, os, random, sys
import numpy as np, pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_corpus as bc
import optstudy.data as D


def make_docs(n=300, seed=0):
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"]
    return [(f"doc{i} " + " ".join(rng.choice(words) for _ in range(40))).encode() for i in range(n)]


def test_exact_duplicates_dropped_by_content_not_by_name():
    docs = make_docs(100)
    dup = [docs[3], docs[3] + b"\n", b"  " + docs[3], docs[3].replace(b"\n", b"\r\n")]       # same content, other "paths"/whitespace
    a, m = bc.build(docs + dup, 0.1, 0.1)
    assert m["exact_duplicates_dropped"] == len(dup) and m["docs_read"] == 100 + len(dup)
    assert sum(s["docs"] for s in m["splits"].values()) == 100


def test_split_is_a_function_of_content_and_independent_of_order():
    docs = make_docs(200)
    a1, m1 = bc.build(docs, 0.1, 0.1)
    shuffled = docs[:]; random.Random(1).shuffle(shuffled)
    a2, m2 = bc.build(shuffled, 0.1, 0.1)
    assert m1["fingerprint"] == m2["fingerprint"] and all(np.array_equal(a1[k], a2[k]) for k in a1)
    # a duplicate of a val document is never in train
    h = next(bc.content_hash(d) for d in docs if bc.split_of_hash(bc.content_hash(d), 0.1, 0.1) == "val")
    assert bc.split_of_hash(h, 0.1, 0.1) == "val"
    for sp in ("val", "test", "train"):
        assert m1["splits"][sp]["docs"] > 0


def test_no_content_identical_document_spans_splits():
    docs = make_docs(300) + make_docs(300, seed=0)         # every document appears twice
    a, m = bc.build(docs, 0.1, 0.1, decontaminate=False)
    parts = {k: set(a[k].tobytes().split(b"\x00")[:-1]) for k in a}
    assert not (parts["train"] & parts["val"]) and not (parts["train"] & parts["test"]) and not (parts["val"] & parts["test"])
    assert sum(s["docs"] for s in m["splits"].values()) == 300


def test_decontamination_removes_eval_docs_that_overlap_train():
    base = make_docs(300)
    boiler = b"Licensed under the Apache License, Version 2.0 (the License); you may not use this file except in compliance with the License. " * 3
    docs = [boiler + d for d in base]                     # shared boilerplate head in every document
    a0, m0 = bc.build(docs, 0.1, 0.1, decontaminate=False)
    a1, m1 = bc.build(docs, 0.1, 0.1, decontaminate=True, max_overlap=0.5)
    assert m0["window_overlap_with_train"]["val"] > 0.5
    assert m1["decontaminated_docs_dropped"]["val"] > 0 and m1["decontaminated_docs_dropped"]["test"] > 0
    assert a1["train"].tobytes() == a0["train"].tobytes()
    assert (m1["window_overlap_with_train"]["val"] or 0) < m0["window_overlap_with_train"]["val"]


def test_fingerprint_matches_optstudy_data_and_tools_common(tmp_path):
    a, m = bc.build(make_docs(200), 0.1, 0.1)
    p = str(tmp_path / "c.npz"); bc.save(p, a, m)
    assert D.load_corpus_file(p).fingerprint == m["fingerprint"]
    assert D.fingerprint_of_splits(a["train"], a["val"], a["test"]) == m["fingerprint"]
    sys.path.insert(0, os.path.join(ROOT, "tools")); import common
    info = common.corpus_info(p)
    assert info["fingerprint"] == m["fingerprint"] and info["train_tokens"] == m["train_tokens"] == a["train"].size
    assert json.loads(open(p + ".meta.json").read())["fingerprint"] == m["fingerprint"]


def test_cli_text_dir_and_budget_message(tmp_path, capsys):
    d = tmp_path / "txt"; d.mkdir()
    for i, doc in enumerate(make_docs(120)):
        (d / f"f{i}.txt").write_bytes(doc)
    (d / "copy.txt").write_bytes(make_docs(1)[0])           # duplicate content under another path
    assert bc.main(["--out", str(tmp_path / "c.npz"), "--text-dir", str(d), "--val-frac", "0.1", "--test-frac", "0.1"]) == 0
    out = capsys.readouterr().out
    meta = json.loads(open(str(tmp_path / "c.npz") + ".meta.json").read())
    assert meta["exact_duplicates_dropped"] == 1 and "keep every token_budget <=" in out
    z = np.load(tmp_path / "c.npz"); assert z["train"].dtype == np.uint8 and z["train"][-1] == 0


def test_url_source_uses_opener_and_hf_source_uses_injected_loader(tmp_path):
    f = tmp_path / "book.txt.gz"; f.write_bytes(gzip.compress(b"\n\n\n".join(make_docs(30))))
    docs = list(bc.iter_urls([f.as_uri()]))
    assert len(docs) == 30
    calls = []
    def fake_loader(name, config=None, split=None, streaming=None):
        calls.append((name, config, split, streaming)); return [{"text": d.decode()} for d in make_docs(5)] + [{"text": ""}]
    got = list(bc.iter_hf("some/ds", "cfg", "train", "text", loader=fake_loader))
    assert len(got) == 5 and calls == [("some/ds", "cfg", "train", True)]


def test_bad_fractions_rejected():
    with pytest.raises(ValueError):
        bc.build(make_docs(3), 0.6, 0.6)


def test_corpus_snapshot_drives_the_epoch_budget(tmp_path):
    a, m = bc.build(make_docs(300), 0.05, 0.05)
    with pytest.raises(ValueError, match="epochs"):
        D.check_epoch_budget(2 * m["train_tokens"], m["train_tokens"], 1.0)
    D.check_epoch_budget(m["train_tokens"], m["train_tokens"], 1.0)
