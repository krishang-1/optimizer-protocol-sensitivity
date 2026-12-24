import json

import pytest

import plan_compute as pc
from common import write_manifest


def manifest(tmp_path, n=8, opt="adamw", budget=3_600_000):
    p = tmp_path / "m.jsonl"
    write_manifest(p, [{"optimizer": opt, "lr": 1e-3, "seed": i, "token_budget": budget} for i in range(n)])
    return p


def test_hand_computed_plan(tmp_path):
    m = manifest(tmp_path)               # 8 runs x 3.6e6 tokens @1000 tok/s = 1 h each
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"adamw": 1000}))
    specs = [json.loads(l) for l in m.read_text().splitlines()]
    p = pc.plan(specs, {"adamw": 1000.0}, nshards=4, session_h=4.0, safety=1.5, eval_overhead=1.0, startup_s=0,
                setup_min=0, margin_min=0)
    assert p["gpu_hours_raw"] == pytest.approx(8.0)
    assert p["gpu_hours_with_safety"] == pytest.approx(12.0)
    assert p["per_shard_hours_raw"] == pytest.approx([2.0] * 4)
    assert p["per_shard_hours_with_safety"] == pytest.approx([3.0] * 4)
    assert p["sessions_per_shard"] == [1] * 4 and p["total_sessions"] == 4
    p2 = pc.plan(specs, {"adamw": 1000.0}, 2, 4.0, 1.5, 1.0, 0, 0, 0)    # 6 h per shard -> 2 sessions each
    assert p2["sessions_per_shard"] == [2, 2]


def test_cli_and_defaults(tmp_path, capsys):
    m = manifest(tmp_path)
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"tokens_per_s": {"adamw": 1000}}))     # also accepts the notebook's wrapper format
    out = tmp_path / "plan.json"
    assert pc.main(["--manifest", str(m), "--throughput", str(t), "--platform", "kaggle", "--json", str(out)]) == 0
    j = json.loads(out.read_text())
    assert j["assumptions"]["session_hours"] == 9.0
    assert j["gpu_hours_with_safety"] > j["gpu_hours_raw"] * 1.29
    txt = capsys.readouterr().out
    assert "ASSUMPTIONS TO CHECK" in txt and "sessions needed" in txt
    pc.main(["--manifest", str(m), "--throughput", str(t), "--platform", "colab", "--json", str(out)])
    assert json.loads(out.read_text())["assumptions"]["session_hours"] == 4.0


def test_missing_throughput_is_an_error(tmp_path):
    m = manifest(tmp_path, opt="muon")
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"adamw": 1000}))
    with pytest.raises(SystemExit, match="muon"):
        pc.main(["--manifest", str(m), "--throughput", str(t)])


def test_flags_single_run_longer_than_session(tmp_path, capsys):
    m = manifest(tmp_path, n=2, budget=36_000_000)       # 10 h per run
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"adamw": 1000}))
    pc.main(["--manifest", str(m), "--throughput", str(t), "--platform", "colab"])
    assert "WARNING: the longest single run" in capsys.readouterr().out
