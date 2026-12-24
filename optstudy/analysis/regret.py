"""Default-hyperparameter regret and tuning-budget regret.  See METRICS.md."""
from __future__ import annotations
import numpy as np


def _regret_one(Mat, default_idx, init_loss, normalizer, holdout):
    """Mat[h,s]: final loss of hp candidate h on seed s (NaN=missing).  Returns (regret, L_default, L_tuned)."""
    H, S = Mat.shape
    if holdout:
        if S < 2:
            raise ValueError("holdout needs >=2 seeds")
        sel, ev = slice(0, S // 2), slice(S // 2, S)
    else:
        sel = ev = slice(0, S)
    sel_score = np.nanmean(Mat[:, sel], 1)
    best = int(np.nanargmin(sel_score))
    Ld = float(np.nanmean(Mat[default_idx, ev])); Lt = float(np.nanmean(Mat[best, ev]))
    reg = Ld - Lt
    if normalizer == "abs":
        v = reg
    elif normalizer == "rel":
        v = reg / Lt
    elif normalizer == "progress":  # share of the achievable loss reduction (init -> tuned) forfeited by the default
        v = reg / (init_loss - Lt)
    else:
        raise ValueError(normalizer)
    return float(v), Ld, Lt


def default_regret(L, default_idx, init_loss=None, normalizer="abs", holdout=False):
    """L[h,s] for ONE (optimizer, protocol cell).  regret = L(default) - L(best candidate), where the best
    candidate is chosen by seed-mean loss (incl. the default itself, so regret>=0 unless holdout=True, where
    selection uses the first half of seeds and both losses are measured on the second half -> can be <0).
    normalizer: 'abs' (nats), 'rel' (/L_tuned), 'progress' (/(init_loss - L_tuned); needs init_loss)."""
    return _regret_one(np.asarray(L, float), default_idx, init_loss, normalizer, holdout)[0]


def default_regret_summary(L, default_idx, init_loss=None, normalizer="abs", holdout=False, n_boot=1000, alpha=0.05, rng=None):
    """Point estimate + percentile CI from bootstrapping seeds (selection AND evaluation are redone per resample)."""
    L = np.asarray(L, float); S = L.shape[1]
    rng = np.random.default_rng(rng)
    pt = default_regret(L, default_idx, init_loss, normalizer, holdout)
    bs = [default_regret(L[:, rng.integers(0, S, S)], default_idx, init_loss, normalizer, holdout) for _ in range(n_boot)]
    lo, hi = np.quantile(bs, [alpha / 2, 1 - alpha / 2])
    return dict(regret=pt, lo=float(lo), hi=float(hi))


def tuning_budget_regret(L, n_perm=1000, holdout=False, alpha=0.05, rng=None):
    """L[h,s]: all candidates of one (optimizer, cell).  For k=1..H: draw a random order of the candidates, pick the best
    of the first k by selection loss, measure its evaluation loss; regret(k) = that - min_h eval loss (oracle on the
    grid).  Averaged over n_perm random orders.  holdout=True selects on the first half of seeds and evaluates on the
    second half (removes winner's-curse optimism, which otherwise makes regret(k) too small).
    Returns dict(k, mean, lo, hi) with lo/hi the alpha/2, 1-alpha/2 quantiles over orderings (order variability,
    not a CI for the truth)."""
    L = np.asarray(L, float); H, S = L.shape
    if holdout:
        sel = np.nanmean(L[:, :S // 2], 1); ev = np.nanmean(L[:, S // 2:], 1)
    else:
        sel = ev = np.nanmean(L, 1)
    oracle = ev.min()
    rng = np.random.default_rng(rng)
    orders = np.argsort(rng.random((n_perm, H)), axis=1)
    s = sel[orders]
    run_best = np.minimum.accumulate(s, axis=1)
    # index of running best: first position where running-best value is attained
    pos = np.where(s == run_best, np.arange(H)[None, :], -1)
    pos = np.maximum.accumulate(pos, axis=1)
    chosen = np.take_along_axis(orders, pos, 1)
    reg = ev[chosen] - oracle
    return dict(k=np.arange(1, H + 1), mean=reg.mean(0), lo=np.quantile(reg, alpha / 2, 0), hi=np.quantile(reg, 1 - alpha / 2, 0))
