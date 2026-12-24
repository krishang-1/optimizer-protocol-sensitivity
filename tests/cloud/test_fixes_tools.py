"""Audit fixes in the tools: B1 (corpus pinning/--corpus everywhere), B2 (design linter, per-optimizer budgets, edge warnings),
B3 (budget/eval rules at manifest time), M4 (merge --strict integrity)."""
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import common
import lint_design as ld
import make_manifest as mm
import merge_results as mr
import runner_lib as rl
from conftest import ROOT, STUB, TOOLS, tiny_design, write_tiny_corpus
from test_shard_merge import make, run_stub
from test_make_manifest import build


def build_pinned(design, tmp_path, corpus=None, *extra):
    d = tmp_path / "d.json"; d.write_text(json.dumps(design))
    c = corpus or tmp_path / "corpus.npz"
    if not Path(c).exists():
        write_tiny_corpus(c)
    out = tmp_path / "m.jsonl"
    assert mm.main([str(d), "--out", str(out), "--corpus", str(c), *extra]) == 0
    return out, [json.loads(l) for l in out.read_text().splitlines()]


# ------------------------------------------------------------------------------------------------ B1
def test_manifest_pins_corpus_fingerprint_into_every_spec_and_run_id(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    ma, sa = build_pinned(tiny_design(), tmp_path / "a")
    fp_a = common.corpus_info(tmp_path / "a/corpus.npz")["fingerprint"]
    write_tiny_corpus(tmp_path / "b/corpus.npz", seed=5)
    mb, sb = build_pinned(tiny_design(), tmp_path / "b")
    assert all(s["data_fingerprint"] == fp_a for s in sa)
    ids = lambda m: {r["run_id"] for r in json.loads(common.index_path(m).read_text())["runs"]}
    assert ids(ma).isdisjoint(ids(mb))                          # other corpus -> other run ids: results can never be mixed up
    assert json.loads(common.index_path(ma).read_text())["n_runs"] == len(sa)


def test_unpinned_manifest_is_refused_unless_explicitly_allowed(tmp_path):
    d = tmp_path / "d.json"; d.write_text(json.dumps(tiny_design()))
    with pytest.raises(SystemExit, match="audit B1"):
        mm.main([str(d), "--out", str(tmp_path / "m.jsonl")])
    assert mm.main([str(d), "--out", str(tmp_path / "m.jsonl"), "--allow-unpinned-data"]) == 0


def test_design_pinning_another_corpus_is_refused(tmp_path):
    write_tiny_corpus(tmp_path / "corpus.npz")
    des = tiny_design(); des["base"]["data_fingerprint"] = "0123456789abcdef"
    with pytest.raises(SystemExit, match="pins data_fingerprint"):
        build_pinned(des, tmp_path)


def test_corpus_fingerprint_helpers_agree(tmp_path):
    fp = write_tiny_corpus(tmp_path / "c.npz")
    assert rl.corpus_fingerprint(tmp_path / "c.npz") == fp == common.corpus_info(tmp_path / "c.npz")["fingerprint"]


def test_runner_command_always_carries_the_corpus():
    cmd = rl.build_cmd("m.jsonl", 1, 3, "out", "--threads 2", corpus="/w/corpus.npz")
    assert cmd[cmd.index("--corpus") + 1] == "/w/corpus.npz" and "--threads" in cmd
    assert "--corpus" not in rl.build_cmd("m.jsonl", 0, 1, "out")           # legacy call without corpus still works


def test_check_manifest_corpus_rejects_wrong_or_unpinned(tmp_path):
    m, _ = make(tmp_path)                                            # pinned to tmp/corpus.npz
    assert rl.check_manifest_corpus(m, tmp_path / "corpus.npz") == common.corpus_info(tmp_path / "corpus.npz")["fingerprint"]
    write_tiny_corpus(tmp_path / "other.npz", seed=9)
    with pytest.raises(RuntimeError, match="wrong corpus file"):
        rl.check_manifest_corpus(m, tmp_path / "other.npz")
    m2 = tmp_path / "unpinned.jsonl"; m2.write_text(json.dumps({"optimizer": "adamw", "lr": 1e-3, "seed": 0}) + "\n")
    with pytest.raises(RuntimeError, match="do not pin"):
        rl.check_manifest_corpus(m2, tmp_path / "corpus.npz")
    assert rl.check_manifest_corpus(m2, tmp_path / "corpus.npz", allow_unpinned=True)


def test_notebook_passes_corpus_to_the_runner_and_to_the_benchmark_and_fails_without_it(tmp_path):
    from test_notebooks import execute, common_overrides
    from nbclient.exceptions import CellExecutionError
    import shard_and_zip as sz
    sz.cmd_bundle(STUB, tmp_path / "optstudy.zip")
    m, _ = make(tmp_path, n_lr=1, seeds=(0,))
    nbdir = tmp_path / "nbs"
    subprocess.run([sys.executable, str(TOOLS / "build_notebooks.py"), "--out-dir", str(nbdir)], check=True)
    log = tmp_path / "args.log"
    work = tmp_path / "vm"; work.mkdir()
    o = common_overrides(tmp_path, 0, 1, PLATFORM="local", RUN_BENCHMARK=True, SESSION_HOURS=1, BENCH_STEPS=5)
    execute(nbdir / "colab_runner.ipynb", work, o, {"STUB_LOG_ARGS": str(log), "OPTSTUDY_WORK": str(work / "w")})
    argvs = [json.loads(l) for l in log.read_text().splitlines()]
    assert len(argvs) >= 2 and all("--corpus" in a for a in argvs)                  # benchmark invocation AND the real shard run
    assert all(a[a.index("--corpus") + 1].endswith("corpus.npz") for a in argvs)
    work2 = tmp_path / "vm2"; work2.mkdir()
    o2 = dict(o, CORPUS=str(tmp_path / "does_not_exist.npz"))
    with pytest.raises(CellExecutionError, match="corpus snapshot not found"):
        execute(nbdir / "colab_runner.ipynb", work2, o2, {"OPTSTUDY_WORK": str(work2 / "w")})


def test_notebook_source_has_no_default_that_skips_the_corpus(tmp_path):
    subprocess.run([sys.executable, str(TOOLS / "build_notebooks.py"), "--out-dir", str(tmp_path)], check=True)
    for n in ("colab", "kaggle"):
        txt = (tmp_path / f"{n}_runner.ipynb").read_text()
        assert "corpus=CORPUS_LOCAL" in txt and "ALLOW_UNPINNED_DATA = False" in txt


# ------------------------------------------------------------------------------------------------ B2
def design_with(grids: dict, **kw):
    d = tiny_design(**kw)
    d["stages"]["tune"]["optimizers"] = {o: {"grid": g} for o, g in grids.items()}
    return d


LR3 = [1e-3, 3e-3, 1e-2]; AUX3 = [1e-4, 1e-3, 1e-2]


def test_lint_passes_equal_designs_and_the_example():
    errs, warns = ld.lint(design_with({"adamw": {"lr": LR3, "aux_lr": AUX3}, "muon": {"lr": LR3, "aux_lr": AUX3}}))
    assert errs == []
    ex = mm._coerce(common.load_structured(ROOT / "examples/design_example.yaml"))
    errs, _ = ld.lint(ex)
    assert errs == []
    assert {o: len(c) for o, c in ld.stage_candidates(ex, "tune").items()} == {"adamw": 30, "muon": 30, "soap": 30, "sf_adamw": 30}


def test_lint_catches_the_audit_asymmetry_muon_gets_aux_lr_adamw_does_not():
    d = design_with({"adamw": {"lr": LR3}, "muon": {"lr": LR3, "aux_lr": AUX3[:2]}})
    errs, _ = ld.lint(d)
    assert any(e.startswith("E-count") for e in errs) and any(e.startswith("E-dims") for e in errs)


def test_lint_unequal_dims_with_equal_counts_still_fails():
    d = design_with({"adamw": {"lr": [1e-3, 3e-3, 1e-2, 3e-2]}, "muon": {"lr": LR3, "aux_lr": [1e-3, 1e-2]}})   # 4 vs 6 -> count; make equal:
    d = design_with({"adamw": {"lr": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]}, "muon": {"lr": LR3, "aux_lr": [1e-3, 1e-2]}})
    errs, _ = ld.lint(d)
    assert not any(e.startswith("E-count") for e in errs) and any(e.startswith("E-dims") for e in errs)


def test_lint_missing_lr_and_small_eval_and_seed_reuse_and_epochs():
    d = design_with({"adamw": {"aux_lr": AUX3}, "muon": {"aux_lr": AUX3}})
    assert any(e.startswith("E-lr") for e in ld.lint(d)[0])
    d = design_with({"adamw": {"lr": LR3}}); d["base"]["eval_seqs"] = 64
    assert any(e.startswith("E-eval") for e in ld.lint(d)[0]) and not ld.lint(d, allow_small_eval=True)[0]
    d = design_with({"adamw": {"lr": LR3}}, nested=(0, 1))                       # final seeds overlap the tuning seed 0
    assert any(e.startswith("E-seeds") for e in ld.lint(d)[0])
    d = design_with({"adamw": {"lr": LR3}}, nested=(1, 2, 3))
    _, w = ld.lint(d); assert any("report seeds < 5" in x for x in w)
    d = design_with({"adamw": {"lr": LR3}}, budget=5_000_000)
    errs, _ = ld.lint(d, {"fingerprint": "x", "train_tokens": 1_000_000, "val_tokens": 100_000, "test_tokens": 100_000})
    assert any(e.startswith("E-epochs") and "5.00 epochs" in e for e in errs)


def test_make_manifest_aborts_on_lint_errors_unless_overridden(tmp_path, capsys):
    d = design_with({"adamw": {"lr": LR3}, "muon": {"lr": LR3, "aux_lr": AUX3}})
    with pytest.raises(SystemExit, match="design lint failed"):
        build_pinned(d, tmp_path)
    assert "E-count" in capsys.readouterr().err
    out, specs = build_pinned(d, tmp_path, None, "--no-lint")
    assert len(specs) == 3 + 9


def test_make_manifest_budget_check_against_corpus_train_size(tmp_path):
    write_tiny_corpus(tmp_path / "corpus.npz", train=300_000)
    d = design_with({"adamw": {"lr": LR3}}, budget=400_000)
    with pytest.raises(SystemExit):
        build_pinned(d, tmp_path)
    d = design_with({"adamw": {"lr": LR3}}, budget=300_000)
    assert len(build_pinned(d, tmp_path)[1]) == 3                             # exactly 1 epoch is allowed
    d["base"]["epochs_allowed"] = 2.0; d["stages"]["tune"]["budgets"] = [500_000]
    assert len(build_pinned(d, tmp_path)[1]) == 3


def test_per_optimizer_budgets_for_equal_time_reruns(tmp_path):
    d = design_with({"adamw": {"lr": LR3}, "muon": {"lr": LR3}})
    d["stages"]["tune"]["optimizers"]["muon"]["budgets"] = [7680]
    out, specs = build(d, tmp_path)
    assert {s["token_budget"] for s in specs if s["optimizer"] == "adamw"} == {3840}
    assert {s["token_budget"] for s in specs if s["optimizer"] == "muon"} == {7680}


def test_selection_warns_about_edges_of_candidate_lists_and_every_dimension(tmp_path, capsys):
    d = tiny_design(n_lr=3, nested=(1,))
    d["stages"]["tune"]["optimizers"]["adamw"] = {"candidates": [{"lr": 1e-3, "wd": 0.0}, {"lr": 3e-3, "wd": 0.0}, {"lr": 1e-2, "wd": 0.0}]}
    (tmp_path / "d.json").write_text(json.dumps(d))
    out = tmp_path / "m.jsonl"
    mm.main([str(tmp_path / "d.json"), "--out", str(out), "--allow-unpinned-data"])
    res = tmp_path / "res"; run_stub(out, res)
    capsys.readouterr()
    mm.main([str(tmp_path / "d.json"), "--out", str(tmp_path / "m2.jsonl"), "--results", str(res), "--stage", "final", "--allow-unpinned-data"])
    # stub optimum is lr=1e-3 -> the lowest candidate: edge
    assert "best lr=0.001 is at the edge of the swept range" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ M4
def finished(tmp_path, **kw):
    m, specs = make(tmp_path, **kw)
    a = tmp_path / "A"; run_stub(m, a)
    return m, specs, a


def strict(m, srcs, out):
    return mr.main([*map(str, srcs), "--manifest", str(m), "--out", str(out), "--strict"])


def first_run(a):
    rid = sorted(p.name[:-5] for p in a.glob("*.json") if not p.name.endswith(".error.json"))[0]
    return rid, a / f"{rid}.json", a / f"{rid}.curve.jsonl"


def test_strict_passes_on_clean_data(tmp_path):
    m, _, a = finished(tmp_path)
    assert strict(m, [a], tmp_path / "mg") == 0
    rep = json.loads((tmp_path / "mg/coverage.json").read_text())
    assert rep["integrity_issues"] == [] and len(rep["fingerprints"]) == 1


def test_strict_fails_on_conflicting_duplicates(tmp_path, capsys):
    m, _, a = finished(tmp_path)
    b = tmp_path / "B"; shutil.copytree(a, b)
    rid, js, cv = first_run(b)
    j = json.loads(js.read_text()); j["final_val_loss"] += 0.5; js.write_text(json.dumps(j))
    rows = [json.loads(l) for l in cv.read_text().splitlines()]; rows[-1]["val_loss"] += 0.5
    cv.write_text("\n".join(json.dumps(r) for r in rows) + "\n")                 # a self-consistent but DIFFERENT result
    assert strict(m, [a, b], tmp_path / "mg") == 2
    assert "conflicting duplicate" in capsys.readouterr().out
    assert mr.main([str(a), str(b), "--manifest", str(m), "--out", str(tmp_path / "mg2")]) == 0     # non-strict still merges


def test_strict_fails_on_truncated_curve(tmp_path):
    m, _, a = finished(tmp_path)
    rid, js, cv = first_run(a)
    lines = cv.read_text().splitlines(); cv.write_text("\n".join(lines[:-1]) + "\n")
    assert strict(m, [a], tmp_path / "mg") == 2
    rep = json.loads((tmp_path / "mg/coverage.json").read_text())
    assert rep["runs"][rid]["status"] == "corrupt" and any("truncated" in i for i in rep["integrity_issues"])
    assert not (tmp_path / "mg" / f"{rid}.json").exists()                         # the bad copy is not published as merged data
    assert rid in (tmp_path / "mg/remaining.jsonl.index.json").read_text()        # and it is re-queued


def test_strict_fails_on_summary_curve_mismatch_even_if_a_good_copy_exists(tmp_path):
    m, _, a = finished(tmp_path)
    b = tmp_path / "B"; shutil.copytree(a, b)
    rid, js, cv = first_run(b)
    j = json.loads(js.read_text()); j["final_val_loss"] += 0.5; js.write_text(json.dumps(j))
    assert strict(m, [a, b], tmp_path / "mg") == 2
    rep = json.loads((tmp_path / "mg/coverage.json").read_text())
    assert any("!= last curve row" in i for i in rep["integrity_issues"])
    assert json.loads((tmp_path / "mg" / f"{rid}.json").read_text())["final_val_loss"] == json.loads((a / f"{rid}.json").read_text())["final_val_loss"]


def test_strict_fails_on_mixed_data_fingerprints(tmp_path, capsys):
    m, specs, a = finished(tmp_path, n_lr=2, seeds=(0,))
    rid, js, cv = first_run(a)
    j = json.loads(js.read_text()); j["data_fingerprint"] = "ffffffffffffffff"
    j["spec"]["data_fingerprint"] = j["spec"].get("data_fingerprint")
    js.write_text(json.dumps(j))
    # the result now contradicts the manifest pin of its own run: mismatch (not done)
    assert strict(m, [a], tmp_path / "mg") == 2
    rep = json.loads((tmp_path / "mg/coverage.json").read_text())
    assert rep["runs"][rid]["status"] == "mismatch"


def test_strict_fails_on_mixed_fingerprints_without_pins(tmp_path):
    d = tmp_path / "d.json"; d.write_text(json.dumps(tiny_design(n_lr=2, seeds=(0,))))
    m = tmp_path / "m.jsonl"; mm.main([str(d), "--out", str(m), "--allow-unpinned-data"])
    a = tmp_path / "A"; a.mkdir()
    ids = [r["run_id"] for r in json.loads(common.index_path(m).read_text())["runs"]]
    run_stub(m, a, env={"STUB_FINGERPRINT": "aaaa"})
    rid, js, cv = first_run(a)
    j = json.loads(js.read_text()); j["data_fingerprint"] = "bbbb"; js.write_text(json.dumps(j))
    assert strict(m, [a], tmp_path / "mg") == 2
    rep = json.loads((tmp_path / "mg/coverage.json").read_text())
    assert sorted(rep["fingerprints"]) == ["aaaa", "bbbb"] and any("mixed data fingerprints" in i for i in rep["integrity_issues"])
    assert "## INTEGRITY ISSUES" in (tmp_path / "mg/coverage.md").read_text()


def test_kit_ships_the_corpus(tmp_path):
    import shard_and_zip as sz
    m, _ = make(tmp_path)
    src = tmp_path / "src"; (src / "optstudy").mkdir(parents=True); (src / "optstudy/__init__.py").write_text("")
    r = subprocess.run([sys.executable, str(TOOLS / "shard_and_zip.py"), "kit", "--src", str(src), "--manifest", str(m), "--nshards", "2",
                        "--out-dir", str(tmp_path / "kit"), "--corpus", str(tmp_path / "corpus.npz")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "kit/corpus.npz").read_bytes() == (tmp_path / "corpus.npz").read_bytes()
    r = subprocess.run([sys.executable, str(TOOLS / "shard_and_zip.py"), "kit", "--src", str(src), "--manifest", str(m), "--nshards", "2",
                        "--out-dir", str(tmp_path / "kit2")], capture_output=True, text=True)
    assert "no --corpus given" in r.stderr
