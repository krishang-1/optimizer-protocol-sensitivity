"""Deliverable 2: paired-seed power + winner's curse."""
import numpy as np, json
from scipy.stats import norm, t as tdist


def paired_n(gap, sd_diff, power=0.8, alpha=0.05, nmax=500):
    for n in range(3, nmax + 1):
        df = n - 1; tc = tdist.ppf(1 - alpha / 2, df)
        ncp = gap / (sd_diff / np.sqrt(n))
        if ncp > 40: return n
        pw = 1 - __import__('scipy.stats').stats.nct.cdf(tc, df, ncp) + __import__('scipy.stats').stats.nct.cdf(-tc, df, ncp)
        if pw >= power: return n
    return None

def mc_power(gap, sd_diff, n, reps=4000, rng=None, alpha=0.05):
    from scipy.stats import ttest_1samp
    d = rng.normal(gap, sd_diff, (reps, n))
    p = ttest_1samp(d, 0, axis=1).pvalue
    return float(np.mean(p < alpha))

def winners_curse(K=24, gap_sd=0.01, sigma=0.005, reps=20000, rng=None):
    """K candidate configs with true quality ~ N(0, gap_sd) (loss above best, lower is better); observe with seed noise sigma.
    A: pick argmin of 1-seed obs, report that same obs.  B: pick on seed 1, report fresh seed.  Returns bias (reported - true) and
    chosen config's true regret relative to the true best."""
    q = rng.normal(0, gap_sd, (reps, K)); o = q + rng.normal(0, sigma, (reps, K))
    i = o.argmin(1); r = np.arange(reps)
    fresh = q[r, i] + rng.normal(0, sigma, reps)
    return dict(biasA=float((o[r, i] - q[r, i]).mean()), biasB=float((fresh - q[r, i]).mean()),
                regret=float((q[r, i] - q.min(1)).mean()))

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    gaps = [0.002, 0.005, 0.01, 0.02, 0.05]; sds = [0.001, 0.002, 0.005, 0.01]
    out = {"paired_n_sd_is_diff_sd": {}, "unpaired_n_per_arm": {}, "mc_check": []}
    print("Seeds needed (paired t-test, 80% power, alpha .05); sd = sd of the PER-SEED PAIRED DIFFERENCE")
    print("gap\\sd " + " ".join(f"{s:>7}" for s in sds))
    for g in gaps:
        row = [paired_n(g, s) for s in sds]; out["paired_n_sd_is_diff_sd"][g] = row
        print(f"{g:<7}" + " ".join(f"{str(x):>7}" for x in row))
    print("\nIf seeds are NOT paired and per-run sd = sd, diff sd = sd*sqrt2 (rho=0); n per arm (Welch ~ same formula with sd_diff*sqrt(n)->):")
    for g in gaps:
        row = [paired_n(g, s * np.sqrt(2)) for s in sds]; out["unpaired_n_per_arm"][g] = row
        print(f"{g:<7}" + " ".join(f"{str(x):>7}" for x in row))
    for g, s in [(0.01, 0.005), (0.005, 0.005), (0.02, 0.01)]:
        n = paired_n(g, s); out["mc_check"].append((g, s, n, mc_power(g, s, n, rng=rng)))
    print("MC check (gap, sd, n, simulated power):", out["mc_check"])
    # multiplicity: 6 pairwise comparisons Bonferroni
    print("\nBonferroni (6 pairs, alpha=0.05/6):")
    for g in gaps: print(g, [paired_n(g, s, alpha=0.05 / 6) for s in sds])
    print("\nWinner's curse (K=24 candidates, true spread sd 0.01 nats):")
    wc = {}
    for K in (8, 24, 48):
        for sg in (0.001, 0.005, 0.01):
            r = winners_curse(K, 0.01, sg, rng=rng); wc[f"K{K}_sigma{sg}"] = r
            print(f"K={K:2d} sigma={sg:<6} biasSameSeed={r['biasA']:+.4f}  biasFreshSeed={r['biasB']:+.4f}  selection regret={r['regret']:.4f}")
    out["winners_curse"] = wc
    json.dump(out, open("results/power.json", "w"), default=str, indent=1)
