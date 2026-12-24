"""Bootstrap CIs, seed-noise estimates and paired-seed power analysis.  See METRICS.md."""
from __future__ import annotations
import numpy as np
from scipy import stats as sps


def paired_bootstrap_ci(a, b=None, n_boot=2000, alpha=0.05, method="t", rng=None):
    """CI for mean(a - b) over PAIRED seeds (a[i], b[i] share seed i).  If b is None, `a` is the diff vector.

    method='t'  : bootstrap-t (studentised) interval -- default; near-nominal coverage already for n~8-10.
    method='percentile': plain percentile interval; under-covers for small n (documented failure mode).
    Resampling unit = seed.  Returns dict(mean, lo, hi, se, n)."""
    d = np.asarray(a, float) - (0.0 if b is None else np.asarray(b, float))
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        return dict(mean=float(d.mean()) if n else np.nan, lo=np.nan, hi=np.nan, se=np.nan, n=n)
    rng = np.random.default_rng(rng)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = d[idx]
    bm = bs.mean(1)
    if method == "percentile":
        lo, hi = np.quantile(bm, [alpha / 2, 1 - alpha / 2])
    elif method == "t":
        bse = bs.std(1, ddof=1) / np.sqrt(n)
        # resamples whose values are (almost) all equal have se* ~ 1e-17 and give t* ~ 1e16 (audit M2): drop them
        ok = bse > 1e-9 * max(se, 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (bm - m) / bse
        t = t[ok & np.isfinite(t)]
        if len(t) < 20:  # degenerate (e.g. all diffs equal): fall back to the point interval
            lo = hi = m
        else:
            qlo, qhi = np.quantile(t, [alpha / 2, 1 - alpha / 2])
            lo, hi = m - qhi * se, m - qlo * se
    else:
        raise ValueError(method)
    return dict(mean=float(m), lo=float(lo), hi=float(hi), se=float(se), n=int(n))


def paired_t_ci(a, b=None, alpha=0.05):
    """Exact t interval for mean(a - b) over paired seeds (or for the diff vector `a` if b is None).  The recommended
    interval for n < 10; the bootstrap-t above is kept as a cross-check (audit M2: its power and coverage are poor for
    n <= 5).  Returns dict(mean, lo, hi, se, n)."""
    d = np.asarray(a, float) - (0.0 if b is None else np.asarray(b, float))
    d = d[np.isfinite(d)]; n = len(d)
    if n < 2:
        return dict(mean=float(d.mean()) if n else np.nan, lo=np.nan, hi=np.nan, se=np.nan, n=n)
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    q = float(sps.t.ppf(1 - alpha / 2, n - 1))
    return dict(mean=m, lo=m - q * se, hi=m + q * se, se=se, n=int(n))


def paired_summary(d, n_diverged=0, n_boot=2000, alpha=0.05, rng=0):
    """Paired t interval AND bootstrap-t interval for a vector of per-seed differences, plus warnings:
    n < 5 seeds, any diverged run (imputed losses make the differences bimodal, so every interval is unreliable),
    and a bootstrap interval much wider than the t interval."""
    d = np.asarray(d, float)
    t_ci = paired_t_ci(d, alpha=alpha)
    b_ci = paired_bootstrap_ci(d, n_boot=n_boot, alpha=alpha, rng=rng)
    warns = []
    if t_ci["n"] < 5:
        warns.append(f"n={t_ci['n']} < 5 seeds: intervals are unreliable (use >= 5 seeds for headline contrasts)")
    if n_diverged:
        warns.append(f"{n_diverged} diverged run(s) enter with imputed losses: report them separately; the intervals assume a unimodal difference")
    if np.isfinite(b_ci["lo"]) and np.isfinite(t_ci["lo"]) and (b_ci["hi"] - b_ci["lo"]) > 3 * (t_ci["hi"] - t_ci["lo"]) > 0:
        warns.append("bootstrap interval is >3x wider than the t interval (degenerate resamples at small n); trust neither blindly")
    return dict(mean=t_ci["mean"], n=t_ci["n"], t_lo=t_ci["lo"], t_hi=t_ci["hi"], boot_lo=b_ci["lo"], boot_hi=b_ci["hi"], warnings=warns)


def seed_noise(groups: dict, alpha=0.05):
    """groups: {key: 1-D array of final losses over seeds, all else fixed}.  Pooled within-group SD
    (df-weighted) with chi-square CI, plus per-group SDs.  Groups with <2 seeds are ignored."""
    sds, dfs, ss = {}, 0, 0.0
    for k, v in groups.items():
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        if len(v) >= 2:
            sds[k] = float(v.std(ddof=1)); dfs += len(v) - 1; ss += (len(v) - 1) * v.var(ddof=1)
    if dfs == 0:
        return dict(pooled_sd=np.nan, df=0, lo=np.nan, hi=np.nan, per_group_sd={})
    sd = float(np.sqrt(ss / dfs))
    lo = sd * np.sqrt(dfs / sps.chi2.ppf(1 - alpha / 2, dfs)); hi = sd * np.sqrt(dfs / sps.chi2.ppf(alpha / 2, dfs))
    return dict(pooled_sd=sd, df=int(dfs), lo=float(lo), hi=float(hi), per_group_sd=sds)


def paired_sd_from_unpaired(sd, rho=0.0):
    """SD of a paired difference given per-run SD `sd` and between-optimizer seed correlation rho."""
    return float(sd * np.sqrt(2 * (1 - rho)))


def power_paired_t(n, delta, sd_diff, alpha=0.05):
    """Exact power of the two-sided paired t-test for true mean difference `delta`, SD of differences `sd_diff`."""
    if n < 2:
        return 0.0
    df = n - 1; nc = abs(delta) / sd_diff * np.sqrt(n)
    tc = sps.t.ppf(1 - alpha / 2, df)
    return float(1 - sps.nct.cdf(tc, df, nc) + sps.nct.cdf(-tc, df, nc))


def seeds_needed(delta, sd_diff, power=0.8, alpha=0.05, n_max=10000):
    """Smallest number of paired seeds n with power_paired_t(n) >= power."""
    if delta == 0:
        return None
    lo = 2
    if power_paired_t(lo, delta, sd_diff, alpha) >= power:
        return lo
    hi = 4
    while power_paired_t(hi, delta, sd_diff, alpha) < power:
        lo, hi = hi, hi * 2
        if hi > n_max:
            return None
    while hi - lo > 1:  # power is monotone in n
        mid = (lo + hi) // 2
        if power_paired_t(mid, delta, sd_diff, alpha) >= power: hi = mid
        else: lo = mid
    return hi


def seeds_needed_from_pilot(pilot_diffs, delta, power=0.8, alpha=0.05, sd_conf=None):
    """Pilot paired differences -> required seeds for gap `delta`.  sd_conf (e.g. 0.8) inflates the pilot SD
    to its one-sided upper chi-square confidence bound (a pilot SD from 3 seeds is very noisy)."""
    d = np.asarray(pilot_diffs, float); d = d[np.isfinite(d)]
    if len(d) < 2:
        raise ValueError("need >=2 pilot pairs")
    sd = d.std(ddof=1)
    if sd_conf:
        df = len(d) - 1; sd = sd * np.sqrt(df / sps.chi2.ppf(1 - sd_conf, df))
    return dict(sd_diff=float(sd), n_seeds=seeds_needed(delta, sd, power, alpha))
