import numpy as np, pytest
from optstudy.analysis import *
from optstudy.analysis import rankflip as RF


# ---------- (a) paired bootstrap CI
def test_bootstrap_zero_diff_coverage_t():
    rng = np.random.default_rng(0); n_sim, hit = 600, 0
    for i in range(n_sim):
        a = rng.normal(3.0, 0.05, 10) ; b = a + rng.normal(0, 0.02, 10)  # paired, true diff 0
        ci = paired_bootstrap_ci(a, b, n_boot=500, rng=i); hit += ci["lo"] <= 0 <= ci["hi"]
    assert 0.925 <= hit / n_sim <= 0.975, hit / n_sim


def test_bootstrap_percentile_small_n_undercovers_but_ok_large():
    rng = np.random.default_rng(1); hit = 0
    for i in range(300):
        hit += (lambda c: c["lo"] <= 0 <= c["hi"])(paired_bootstrap_ci(rng.normal(0, 1, 40), None, n_boot=500, method="percentile", rng=i))
    assert 0.91 <= hit / 300 <= 0.985


def test_bootstrap_planted_nonzero_and_exclusion():
    rng = np.random.default_rng(2); d = rng.normal(0.1, 0.02, 8)
    ci = paired_bootstrap_ci(d, rng=0); assert ci["lo"] > 0.07 and ci["hi"] < 0.13 and ci["mean"] == pytest.approx(d.mean())
    assert paired_bootstrap_ci([1.0], [0.0])["lo"] != paired_bootstrap_ci([1.0], [0.0])["lo"]  # NaN for n=1
    c = paired_bootstrap_ci(np.full(5, 0.3)); assert c["lo"] == c["hi"] == pytest.approx(0.3)  # degenerate


def test_bootstrap_pairing_matters():
    rng = np.random.default_rng(3); shared = rng.normal(0, 1, 10)  # large shared seed effect
    a = shared + 0.05 + rng.normal(0, 0.01, 10); b = shared + rng.normal(0, 0.01, 10)
    assert paired_bootstrap_ci(a, b, rng=0)["lo"] > 0
    assert np.std(a) > 0.5  # an unpaired analysis would drown the 0.05 gap


# ---------- (b) AUC / time
def mk(f_tokens, fn_val, spt, n=11, total=1000):
    tok = np.linspace(0, total, n); return dict(tokens=tok, time=tok / total * spt * 100, val=fn_val(tok), step=tok / 10, opt_s=[None] + [0.0] * (n - 1), fb_s=[None] + [0.0] * (n - 1))


def test_equal_data_auc_planted():
    c1 = mk(0, lambda t: 4 - 2 * t / 1000, 1.0); c2 = mk(0, lambda t: 3 * np.ones_like(t), 1.0)
    lo, hi = common_window([c1, c2]); assert (lo, hi) == (100, 1000)
    a1, a2 = equal_data_auc([c1, c2]); assert a1 == pytest.approx(4 - 2 * 0.55) and a2 == pytest.approx(3.0)
    # linear interpolation on a window finer than the grid
    assert curve_auc([0, 10], [0, 10], 2, 4) == pytest.approx(3.0)
    # different eval grids give the same answer
    c1b = dict(c1); tok = np.linspace(0, 1000, 41); c1b.update(tokens=tok, time=tok, val=4 - 2 * tok / 1000, step=tok, opt_s=[None] * 41, fb_s=[None] * 41)
    assert equal_data_auc([c1b, c2])[0] == pytest.approx(a1)


def test_equal_time_planted():
    slow = mk(0, lambda t: 4 - 2 * t / 1000, 2.0)    # twice slower per token, same loss-vs-token curve
    fast = mk(0, lambda t: 4 - 2 * t / 1000, 1.0)
    T = fast["time"].max()
    ef = equal_time_endpoint([fast, slow], T)  # fast reaches 2.0, slow only halfway -> 3.0
    assert ef == pytest.approx([2.0, 3.0]); assert equal_time_endpoint([fast, slow]) == pytest.approx(ef)
    au = equal_time_auc([fast, slow]); assert au[0] == pytest.approx(3.0) and au[1] == pytest.approx(3.5)
    assert equal_data_auc([fast, slow])[0] == pytest.approx(equal_data_auc([fast, slow])[1])  # equal data: tie
    assert normalize_time([10., 20.], 5.0).tolist() == [2.0, 4.0]
    assert equal_time_token_budgets({"a": 0.1, "b": 0.25}, 100.0, 1024) == {"a": 1000 * 1024, "b": 400 * 1024}


# ---------- (c) step share
def test_step_share_planted():
    c = dict(step=[0, 10, 30], opt_s=[None, 0.01, 0.03], fb_s=[None, 0.09, 0.07])
    # weights 10, 20: opt = .1+.6=.7 ; total = 1.0*10... (0.1*10)+(0.1*20)=3.0 -> 0.7/3.0
    assert optimizer_step_share(c) == pytest.approx(0.7 / 3.0)


# ---------- (d) rank flip
def planted_records(flip_G, n_seeds=8, noise=0.002, seed=0, gap=0.05, n_G=10, adjacent_only=False):
    rng = np.random.default_rng(seed); recs = []
    for g in range(n_G):
        for F in "ab":
            for o, base in zip(["x", "y", "z"], [0, 1, 2]):
                rank = base
                if F == "b" and g in flip_G:
                    rank = {0: 1, 1: 0, 2: 2}[base] if adjacent_only else 2 - base
                for s in range(n_seeds):
                    recs.append(dict(optimizer=o, F=F, G=g, seed=s, loss=3 + gap * rank + noise * rng.normal()))
    return recs


def test_kendall_distance():
    assert kendall_distance([1, 2, 3], [1, 2, 3]) == 0 and kendall_distance([1, 2, 3], [3, 2, 1]) == 1
    assert kendall_distance([1, 2, 3], [2, 1, 3]) == pytest.approx(1 / 3) and kendall_distance([1, 1], [1, 2]) == 0.5


def test_rank_flip_planted_full_reversal():
    opts, cells, seeds, L = build_loss_tensor(planted_records({0, 1, 2}), ["F", "G"])
    r = rank_flip_rate(L, cells, ["F", "G"], n_boot=300, rng=0)
    assert r["F"]["rate"] == pytest.approx(0.3) and r["F"]["lo"] <= 0.3 <= r["F"]["hi"] and r["F"]["n_pairs"] == 10
    assert r["F"]["top1_rate"] == pytest.approx(0.3)
    # G pairs (same F): within F=b, 3 flipped vs 7 unflipped G -> 21 of 45 pairs flip; F=a none -> 21/90
    assert r["G"]["rate"] == pytest.approx(21 / 90) and r["G"]["n_pairs"] == 90
    assert r["overall"]["n_pairs"] == 100 and r["overall"]["rate"] == pytest.approx((3 + 21) / 100)


def test_rank_flip_planted_adjacent_swap_and_zero():
    _, cells, _, L = build_loss_tensor(planted_records({0, 1, 2, 3, 4}, adjacent_only=True), ["F", "G"])
    r = rank_flip_rate(L, cells, ["F", "G"], n_boot=200, rng=0)["F"]; assert r["rate"] == pytest.approx(0.5 / 3)
    _, cells, _, L = build_loss_tensor(planted_records(set()), ["F", "G"])
    r = rank_flip_rate(L, cells, ["F", "G"], n_boot=200, rng=0)["F"]; assert r["rate"] == 0 and r["hi"] == 0


def test_rank_flip_ci_covers_truth_under_noise():
    hit = 0
    for sd in range(30):
        _, cells, _, L = build_loss_tensor(planted_records({0, 1, 2, 3}, noise=0.02, gap=0.03, seed=sd, n_seeds=6, n_G=10), ["F", "G"])
        r = rank_flip_rate(L, cells, ["F", "G"], n_boot=200, rng=sd)["F"]; hit += r["lo"] <= 0.4 <= r["hi"]
    assert hit >= 24  # noisy regime; CI should cover most of the time (>=80% of 30 sims)


def test_rank_flip_pairs_differ_in_exactly_one_factor():
    cells = [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    assert sorted((a, b) for a, b, _ in RF._pairs(cells)) == [(0, 1), (0, 2), (1, 3), (2, 3)]  # diagonals excluded


def test_noise_floor_null_and_signal():
    rng = np.random.default_rng(0)
    null = rng.normal(0, 1, (4, 20, 8)); assert noise_floor_flip_rate(null, 100, rng=0) == pytest.approx(0.5, abs=0.06)
    _, _, _, L = build_loss_tensor(planted_records(set()), ["F", "G"]); assert noise_floor_flip_rate(L, 50, rng=0) == 0.0
    # null data -> observed flip rate ~ floor-ish and far from 0
    recs = [dict(optimizer=o, F=f, seed=s, loss=rng.normal()) for o in "xyz" for f in "ab" for s in range(8)]
    _, cells, _, L = build_loss_tensor(recs, ["F"]); r = rank_flip_rate(L, cells, ["F"], n_boot=100, rng=0)["F"]; assert r["hi"] > 0.1


def test_build_tensor_duplicates_rejected():
    r = [dict(optimizer="x", F=1, seed=0, loss=1.0)] * 2
    with pytest.raises(ValueError): build_loss_tensor(r, ["F"])


# ---------- (e) default regret
def planted_hp_matrix(n_seeds=6, noise=0.0, rng=0):
    lrs = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]); star = np.log10(3e-3)
    truth = 2.0 + 0.5 * (np.log10(lrs) - star) ** 2
    r = np.random.default_rng(rng); return truth, truth[:, None] + noise * r.normal(size=(6, n_seeds))


def test_default_regret_planted_normalizers():
    truth, L = planted_hp_matrix()
    d = 2  # default lr 1e-3 -> 0.5*(0.477)^2
    exp = 0.5 * np.log10(3) ** 2
    assert default_regret(L, d) == pytest.approx(exp)
    assert default_regret(L, d, normalizer="rel") == pytest.approx(exp / 2.0)
    assert default_regret(L, d, init_loss=5.545, normalizer="progress") == pytest.approx(exp / (5.545 - 2.0))
    assert default_regret(L, 3) == 0.0
    with pytest.raises(ValueError): default_regret(L, d, normalizer="bad")


def test_default_regret_holdout_removes_selection_bias():
    # all candidates truly identical: honest regret is 0; in-sample selection (min over 20) is biased positive
    rng = np.random.default_rng(0); ins, ho = [], []
    for _ in range(200):
        L = 2.0 + 0.05 * rng.normal(size=(20, 4))
        ins.append(default_regret(L, 0)); ho.append(default_regret(L, 0, holdout=True))
    assert np.mean(ins) > 0.03 and abs(np.mean(ho)) < 0.01


def test_default_regret_summary_ci():
    truth, L = planted_hp_matrix(noise=0.01, n_seeds=8)
    r = default_regret_summary(L, 2, n_boot=300, rng=0); assert r["lo"] <= 0.5 * np.log10(3) ** 2 <= r["hi"] + 0.02


# ---------- (f) tuning budget
def test_tuning_budget_regret_matches_closed_form():
    N, delta = 50, 0.01; L = (np.arange(1, N + 1) * delta)[:, None] * np.ones((1, 3))  # noise free
    L = L[np.random.default_rng(0).permutation(N)]
    r = tuning_budget_regret(L, n_perm=6000, rng=0); k = r["k"]
    assert r["mean"] == pytest.approx(delta * ((N + 1) / (k + 1) - 1), abs=0.004) and r["mean"][-1] == 0
    assert (np.diff(r["mean"]) <= 1e-12).all() and (r["lo"] <= r["mean"] + 1e-12).all()


def test_tuning_budget_holdout_noise_gives_positive_floor():
    rng = np.random.default_rng(1); truth = 2 + 0.01 * np.arange(30); L = truth[:, None] + 0.05 * rng.normal(size=(30, 6))
    r = tuning_budget_regret(L, n_perm=500, holdout=True, rng=0); assert r["mean"][-1] > 0  # selection noise: oracle unreachable
    r2 = tuning_budget_regret(L, n_perm=500, holdout=False, rng=0); assert r2["mean"][-1] == 0


# ---------- (g) seed noise & power
def test_seed_noise_recovers_planted_sd():
    rng = np.random.default_rng(0); g = {i: 3 + rng.normal(0, 0.02, 5) + i for i in range(20)}
    r = seed_noise(g); assert r["pooled_sd"] == pytest.approx(0.02, rel=0.12) and r["lo"] < 0.02 < r["hi"] and r["df"] == 80
    assert np.isnan(seed_noise({0: [1.0]})["pooled_sd"])


def test_power_known_values_and_monte_carlo():
    assert seeds_needed(1.0, 1.0) == 10 and seeds_needed(0.5, 1.0) == 34   # paired t, two-sided, a=.05, power .8 (G*Power: d=1 ->10, d=.5 -> 34)
    assert power_paired_t(10, 1.0, 1.0) == pytest.approx(0.80, abs=0.02)
    assert seeds_needed(0.02, 0.01) == 5 and seeds_needed(0, 1) is None
    n = seeds_needed(0.03, 0.04); rng = np.random.default_rng(0); from scipy import stats
    hit = sum(stats.ttest_1samp(rng.normal(0.03, 0.04, n), 0).pvalue < 0.05 for _ in range(3000)) / 3000
    assert 0.77 <= hit <= 0.88, (n, hit)
    assert power_paired_t(n - 1, 0.03, 0.04) < 0.8 <= power_paired_t(n, 0.03, 0.04)


def test_power_from_pilot_and_pairing_gain():
    rng = np.random.default_rng(4); pilot = rng.normal(0.02, 0.03, 5)
    a = seeds_needed_from_pilot(pilot, 0.02); b = seeds_needed_from_pilot(pilot, 0.02, sd_conf=0.8)
    assert b["sd_diff"] > a["sd_diff"] and b["n_seeds"] >= a["n_seeds"]
    assert paired_sd_from_unpaired(0.05, 0.0) == pytest.approx(0.05 * 2 ** .5) and paired_sd_from_unpaired(0.05, 0.9) < 0.05 * 0.5
