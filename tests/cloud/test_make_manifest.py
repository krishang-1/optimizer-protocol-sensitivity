import json
import subprocess
import sys

import pytest

import common
import make_manifest as mm
from conftest import ROOT, tiny_design


def build(design, tmp_path, *extra):
    d = tmp_path / "d.json"
    d.write_text(json.dumps(design))
    out = tmp_path / "m.jsonl"
    assert mm.main([str(d), "--out", str(out), "--allow-unpinned-data", *extra]) == 0
    return out, [json.loads(l) for l in out.read_text().splitlines()]


def test_expansion_counts_and_pure_specs(tmp_path):
    out, specs = build(tiny_design(n_lr=3, seeds=(0, 1), optimizers=("adamw", "muon")), tmp_path)
    assert len(specs) == 3 * 2 * 2
    for s in specs:   # the real runner rejects unknown keys -> no run_id/stage in manifest lines
        assert "run_id" not in s and "stage" not in s
        assert s["token_budget"] == 3840 and isinstance(s["token_budget"], int)
    idx = json.loads(common.index_path(out).read_text())
    assert idx["n_runs"] == 12 and len({r["run_id"] for r in idx["runs"]}) == 12
    assert {r["stage"] for r in idx["runs"]} == {"tune"}


def test_keep_meta(tmp_path):
    _, specs = build(tiny_design(), tmp_path, "--keep-meta")
    assert all("run_id" in s and s["stage"] == "tune" for s in specs)


def test_ids_stable_and_order_independent(tmp_path):
    d1 = tiny_design(n_lr=3)
    d2 = tiny_design(n_lr=3)
    d2["stages"]["tune"]["optimizers"]["adamw"]["grid"]["lr"].reverse()
    d2["shuffle_seed"] = 7
    _, s1 = build(d1, tmp_path)
    (tmp_path / "x").mkdir()
    o2, s2 = build(d2, tmp_path / "x")
    ids = lambda o: {r["run_id"] for r in json.loads(common.index_path(o).read_text())["runs"]}
    assert ids(tmp_path / "m.jsonl") == ids(o2)
    # and reproducible byte for byte
    (tmp_path / "y").mkdir()
    build(d1, tmp_path / "y")
    assert (tmp_path / "y/m.jsonl").read_bytes() == (tmp_path / "m.jsonl").read_bytes()


def test_yaml_scientific_notation_strings(tmp_path):
    y = tmp_path / "d.yaml"
    y.write_text("base: {model: {seq_len: 16}, batch_size: 8}\nstages:\n  tune:\n    optimizers:\n"
                 "      adamw: {grid: {lr: [3e-4, 1.0e-3]}}\n    budgets: [2.0e5]\n    seeds: [0]\n")
    out = tmp_path / "m.jsonl"
    mm.main([str(y), "--out", str(out), "--allow-unpinned-data"])
    specs = [json.loads(l) for l in out.read_text().splitlines()]
    assert sorted(s["lr"] for s in specs) == [3e-4, 1e-3]
    assert all(isinstance(s["token_budget"], int) and s["token_budget"] == 200000 for s in specs)


def test_dry_run_prints_counts_and_writes_nothing(tmp_path, capsys):
    d = tmp_path / "d.json"
    d.write_text(json.dumps(tiny_design(optimizers=("adamw", "muon"))))
    assert mm.main([str(d), "--allow-unpinned-data", "--dry-run", "--out", str(tmp_path / "no.jsonl")]) == 0
    txt = capsys.readouterr().out
    assert "total runs: 6" in txt and "adamw" in txt and "muon" in txt and "tune" in txt
    assert not (tmp_path / "no.jsonl").exists()


def test_cli_example_design_dry_run():
    r = subprocess.run([sys.executable, str(ROOT / "tools/make_manifest.py"), str(ROOT / "examples/design_example.yaml"),
                        "--allow-unpinned-data", "--dry-run"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "total runs: 240" in r.stdout


def run_stub(manifest, out, shard="0/1"):
    import os
    r = subprocess.run([sys.executable, "-m", "optstudy.run", "--manifest", str(manifest), "--shard", shard,
                        "--out", str(out), "--resume"], capture_output=True, text=True, env=dict(os.environ))
    assert r.returncode == 0, r.stdout + r.stderr


def test_staged_design_selects_best_and_flags_edge(tmp_path):
    design = tiny_design(n_lr=4, nested=(1, 2, 3))
    out, specs = build(design, tmp_path)
    assert len(specs) == 4  # only stage 1 without --results
    res = tmp_path / "res"
    run_stub(out, res)
    d = tmp_path / "d.json"
    m2 = tmp_path / "m2.jsonl"
    assert mm.main([str(d), "--allow-unpinned-data", "--out", str(m2), "--results", str(res), "--stage", "final"]) == 0
    final = [json.loads(l) for l in m2.read_text().splitlines()]
    assert len(final) == 3 and {s["seed"] for s in final} == {1, 2, 3}
    assert {s["lr"] for s in final} == {1e-3}          # stub optimum for adamw is 1e-3
    sel = json.loads((tmp_path / "m2.jsonl.selection.json").read_text())
    assert sel["final"]["groups"]["adamw"]["best_run_config"]["lr"] == 1e-3
    assert sel["final"]["warnings"] == []
    # all stages together: tune + final, ids of the tune part unchanged
    m3 = tmp_path / "m3.jsonl"
    mm.main([str(d), "--allow-unpinned-data", "--out", str(m3), "--results", str(res)])
    assert len(m3.read_text().splitlines()) == 7


def test_selection_edge_of_grid_warning(tmp_path, capsys):
    design = tiny_design(n_lr=3, nested=(1,))   # grid 1e-4,1e-3,1e-2 -> best is the middle: no warning
    design["stages"]["tune"]["optimizers"]["adamw"]["grid"]["lr"] = [1e-3, 1e-2, 1e-1]   # best at the lower edge
    out, _ = build(design, tmp_path)
    res = tmp_path / "res"
    run_stub(out, res)
    d = tmp_path / "d.json"
    capsys.readouterr()
    mm.main([str(d), "--allow-unpinned-data", "--out", str(tmp_path / "m2.jsonl"), "--results", str(res), "--stage", "final"])
    assert "edge of the swept range" in capsys.readouterr().err


def test_selection_refuses_missing_results(tmp_path):
    design = tiny_design(n_lr=3, nested=(1,))
    out, _ = build(design, tmp_path)
    (tmp_path / "res").mkdir()
    with pytest.raises(SystemExit, match="missing"):
        mm.main([str(tmp_path / "d.json"), "--allow-unpinned-data", "--out", str(tmp_path / "m2.jsonl"), "--results", str(tmp_path / "res"),
                 "--stage", "final"])


def test_selection_handles_diverged_runs(tmp_path):
    design = tiny_design(n_lr=3, nested=(1,))
    out, specs = build(design, tmp_path)
    res = tmp_path / "res"
    run_stub(out, res)
    idx = json.loads(common.index_path(out).read_text())["runs"]
    # mark the best config (lr=1e-3) diverged: selection must move on
    for s, r in zip(specs, idx):
        if s["lr"] == 1e-3:
            p = res / f"{r['run_id']}.json"
            j = json.loads(p.read_text()); j["status"] = "diverged"; j["final_val_loss"] = None
            p.write_text(json.dumps(j))
    mm.main([str(tmp_path / "d.json"), "--allow-unpinned-data", "--out", str(tmp_path / "m2.jsonl"), "--results", str(res), "--stage", "final"])
    final = [json.loads(l) for l in (tmp_path / "m2.jsonl").read_text().splitlines()]
    assert final[0]["lr"] != 1e-3


def test_balance_makes_index_mod_n_cost_balanced(tmp_path):
    d = tiny_design(n_lr=4, optimizers=("adamw", "muon"))
    d["stages"]["tune"]["budgets"] = [3840, 38400]
    (tmp_path / "t.json").write_text(json.dumps({"adamw": 1000, "muon": 500}))
    out, specs = build(d, tmp_path, "--balance", "4", "--throughput", str(tmp_path / "t.json"))
    cost = [0.0] * 4
    for k, s in enumerate(specs):
        cost[k % 4] += s["token_budget"] / {"adamw": 1000, "muon": 500}[s["optimizer"]]
    assert max(cost) / (sum(cost) / 4) < 1.05
    assert len(specs) == 16


def test_missing_required_field_errors(tmp_path):
    d = tiny_design()
    d["stages"]["tune"]["optimizers"]["adamw"] = {"fixed": {}}   # no lr anywhere
    with pytest.raises(SystemExit, match="required"):
        build(d, tmp_path)
