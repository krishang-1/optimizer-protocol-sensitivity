"""Sanity tests. Run: python tests.py"""
import numpy as np
from surfaces import *
import power_sim as P, rankflip_sim as RF, compute_planner as CP

def test_zero_noise_finds_optimum():
    rng = np.random.default_rng(0)
    for nm in ("grid", "sobol", "sh3", "refine", "hyperband", "random"):
        reg = []
        for _ in range(30):
            s = Surface(rng.uniform(.2, .8, 2), 0.15, 0, 0.12, 0.0); env = Env(0.0, 1.0, s, rng)
            reg.append(s.true(np.atleast_2d(STRATS[nm](s, env, 600, rng)))[0])
        assert np.mean(reg) < 0.01, (nm, np.mean(reg))

def test_regret_decreases_with_budget():
    rng = np.random.default_rng(1); m = {}
    for B in (8, 48, 192):
        r = []
        for _ in range(150):
            s = Surface(rng.uniform(.2, .8, 2), 0.15, 0, 0.12, 0.0); env = Env(0.005, 0.85, s, rng)
            r.append(s.true(np.atleast_2d(STRATS["sobol"](s, env, B, rng)))[0])
        m[B] = np.mean(r)
    assert m[8] > m[48] > m[192], m

def test_cliff_is_penalised():
    s = Surface([0.5, 0.5], 0.15, 0, 0.12, 0.0); assert s.true(np.array([[0.7, 0.5]]))[0] > 0.3 and s.true(np.array([[0.5, 0.5]]))[0] == 0

def test_grid_sizes_within_budget():
    for d in (2, 3):
        for B in (8, 16, 24, 32, 48): assert len(grid_pts(B, d)) <= B

def test_sh_cost_within_budget():
    for B in (8, 16, 24, 32, 48):
        assert sh_cost(1, [1/9, 1/3, 1], 3) <= B
        n = 1
        while sh_cost(n + 1, [1/9, 1/3, 1], 3) <= B: n += 1
        assert sh_cost(n, [1/9, 1/3, 1], 3) <= B

def test_power_monotone_and_mc():
    assert P.paired_n(0.01, 0.005) <= P.paired_n(0.005, 0.005) <= P.paired_n(0.002, 0.005)
    rng = np.random.default_rng(0); n = P.paired_n(0.005, 0.005); assert 0.75 < P.mc_power(0.005, 0.005, n, rng=rng) < 0.9

def test_winners_curse_sign():
    r = P.winners_curse(24, 0.01, 0.005, rng=np.random.default_rng(0)); assert r["biasA"] < -0.002 and abs(r["biasB"]) < 0.0007

def test_flip_null_and_zero():
    assert RF.flip_stat_fast(np.tile(np.array([0, .01, .02, .03])[:, None], (1, 6))) == 0
    assert abs(RF.simulate(np.zeros(4), 0, .005, 12, 1, 1500, np.random.default_rng(0)).mean() - 0.5) < 0.02

def test_planner_scales():
    t = {"10M": 50e3, "30M": 50e3 / 3}; a = CP.hours(t, CP.MIN)["total_T4h"]
    assert abs(CP.hours({"10M": 100e3, "30M": 100e3 / 3}, CP.MIN)["total_T4h"] - a / 2) < 0.3
    # hand check: 1 optimizer(adamw-like), 10M, 1x, 1 trial of full length, 0 seeds,... = 200M tok / 50k /3600
    d = dict(sizes=["10M"], mults=[1], trials=1, tune_frac=1.0, seeds=0, extra_cells=0, rerun_frac=0)
    assert abs(CP.hours(t, d, {"adamw": 1.0}, n_opt=1)["total_T4h"] - 200e6 / 50e3 / 3600) < 0.05

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
