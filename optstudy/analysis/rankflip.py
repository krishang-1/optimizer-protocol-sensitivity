"""Rank-flip rate.  Exact definition in METRICS.md."""
from __future__ import annotations
import itertools
import numpy as np


def kendall_distance(a, b):
    """Normalised Kendall-tau distance between the orderings induced by score vectors a,b (lower loss = better):
    fraction of item pairs ordered differently.  A pair tied in exactly one vector counts 0.5, tied in both 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    iu = np.triu_indices(len(a), 1)
    sa, sb = np.sign(a[:, None] - a[None, :])[iu], np.sign(b[:, None] - b[None, :])[iu]
    return float(_disc(sa, sb).mean())


def _disc(sa, sb):
    return (sa * sb < 0).astype(float) + 0.5 * ((sa == 0) ^ (sb == 0))


def build_loss_tensor(records, factors, loss_key="loss", opt_key="optimizer", seed_key="seed"):
    """records: iterable of dicts.  Returns (optimizers, cells, seeds, L) with L[o,c,s] (NaN = missing);
    cell = tuple of the values of `factors` (the protocol cell).  Duplicate (o,c,s) -> ValueError."""
    recs = list(records)
    opts = sorted({r[opt_key] for r in recs})
    cells = sorted({tuple(r[f] for f in factors) for r in recs}, key=lambda c: tuple(map(str, c)))
    seeds = sorted({r[seed_key] for r in recs})
    oi, ci, si = {o: i for i, o in enumerate(opts)}, {c: i for i, c in enumerate(cells)}, {s: i for i, s in enumerate(seeds)}
    L = np.full((len(opts), len(cells), len(seeds)), np.nan)
    for r in recs:
        k = (oi[r[opt_key]], ci[tuple(r[f] for f in factors)], si[r[seed_key]])
        if np.isfinite(L[k]):
            raise ValueError(f"duplicate record for {r[opt_key]}, cell {tuple(r[f] for f in factors)}, seed {r[seed_key]}")
        L[k] = r[loss_key]
    return opts, cells, seeds, L


def _pairs(cells):
    """index pairs (a,b,f) of cells that differ in EXACTLY one factor f."""
    out = []
    for a, b in itertools.combinations(range(len(cells)), 2):
        diff = [f for f, (x, y) in enumerate(zip(cells[a], cells[b])) if x != y]
        if len(diff) == 1:
            out.append((a, b, diff[0]))
    return out


def _flip_stats(M, pairs, nfac, K):
    """M[c,o] cell-mean losses -> dict factor-> (mean kendall dist, frac top-1 changed, n_pairs), plus 'overall'."""
    iu = np.triu_indices(K, 1)
    sg = np.sign(M[:, :, None] - M[:, None, :])[:, iu[0], iu[1]]  # (C, P)
    ok = np.isfinite(M).all(1)
    A = np.array([p[0] for p in pairs]); B = np.array([p[1] for p in pairs]); F = np.array([p[2] for p in pairs])
    keep = ok[A] & ok[B]
    d = _disc(sg[A], sg[B]).mean(1) if K > 1 else np.zeros(len(A))
    am = np.argmin(np.where(np.isfinite(M), M, np.inf), 1)
    top = np.where(keep, (am[A] != am[B]).astype(float), np.nan)
    res = {}
    for f in list(range(nfac)) + [None]:
        m = keep if f is None else keep & (F == f)
        res[f] = (float(d[m].mean()) if m.any() else np.nan, float(top[m].mean()) if m.any() else np.nan, int(m.sum()))
    return res


def rank_flip_rate(L, cells, factor_names, n_boot=1000, alpha=0.05, rng=None):
    """L[o,c,s] from build_loss_tensor.  Returns {factor_name or 'overall': dict(rate, lo, hi, top1_rate, n_pairs)}.
    rate = mean over cell pairs differing only in that factor of the normalised Kendall distance between the
    optimizer orderings by seed-mean loss.  CI: percentile bootstrap resampling SEEDS (the same resampled seed
    set is used for every optimizer and cell, preserving pairing)."""
    L = np.asarray(L, float); O, C, S = L.shape
    pairs = _pairs(cells); nf = len(factor_names)
    if not pairs:
        raise ValueError("no pair of cells differs in exactly one factor")
    def stats(Lx):
        with np.errstate(invalid="ignore"):
            M = np.nanmean(Lx, axis=2).T  # (C,O)
        return _flip_stats(M, pairs, nf, O)
    point = stats(L)
    rng = np.random.default_rng(rng)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, S, S)
        st = stats(L[:, :, idx])
        for k in point:
            boots[k].append(st[k][0])
    out = {}
    for k, (r, t1, n) in point.items():
        b = np.array(boots[k], float)
        lo, hi = (np.nanquantile(b, [alpha / 2, 1 - alpha / 2]) if np.isfinite(b).any() else (np.nan, np.nan))
        out["overall" if k is None else factor_names[k]] = dict(rate=r, lo=float(lo), hi=float(hi), top1_rate=t1, n_pairs=n)
    return out


def noise_floor_flip_rate(L, n_splits=200, rng=None):
    """Seed-noise floor: for each cell split seeds into two random disjoint halves and compute the Kendall distance
    between the two halves' optimizer orderings; mean over cells and splits.  A rank-flip rate not clearly above this
    floor (note: floor uses half the seeds, so it is pessimistic) is indistinguishable from seed noise."""
    L = np.asarray(L, float); O, C, S = L.shape
    if S < 2:
        return np.nan
    rng = np.random.default_rng(rng); vals = []
    for _ in range(n_splits):
        perm = rng.permutation(S); h = S // 2
        with np.errstate(invalid="ignore"):
            A = np.nanmean(L[:, :, perm[:h]], 2); B = np.nanmean(L[:, :, perm[h:2 * h]], 2)
        for c in range(C):
            if np.isfinite(A[:, c]).all() and np.isfinite(B[:, c]).all():
                vals.append(kendall_distance(A[:, c], B[:, c]))
    return float(np.mean(vals)) if vals else np.nan


def rank_flip_null(L, cells, factor_names, n_sims=500, rng=None, alpha=0.05, method="parametric"):
    """Simulated null for the rank-flip statistic, computed with the SAME K cells, seeds and observed optimizer gaps
    (audit M3: the rate is not 0.5 under 'no protocol effect' when optimizers really differ, and its null value
    depends on K, S and the gaps, so the raw rate cannot be read without it).

    Null hypothesis: the protocol cell has no effect on how an optimizer performs (optimizer x cell interaction = 0).
    method='parametric' (default): every optimizer keeps its observed mean over all cells and seeds; the seed noise is
      resampled from the observed within-(optimizer, cell) residuals, drawing whole (cell, seed) residual vectors across
      optimizers so that the pairing of seeds between optimizers is preserved (scaled by sqrt(S/(S-1)) for the
      degrees of freedom lost to the cell means).  A real interaction does NOT inflate this null.
    method='permutation': remove each cell's common shift, then for every (optimizer, seed) shuffle that optimizer's K cell
      values among the cells.  Exact under exchangeability, but a large real interaction inflates its spread and so
      its null (low power); kept as a cross-check.
    Returns {factor_name or 'overall': dict(observed, null_mean, null_lo, null_hi, excess, p_upper, n_pairs)}
    where p_upper = (1 + #{null >= observed}) / (1 + n_sims).  The statistic is DESCRIPTIVE: report it together with its
    null, never compare raw values across studies with different K, S or gaps."""
    L = np.asarray(L, float); O, C, S = L.shape
    pairs = _pairs(cells); nf = len(factor_names)
    if not pairs:
        raise ValueError("no pair of cells differs in exactly one factor")
    if method not in ("parametric", "permutation"):
        raise ValueError(method)
    def stats(Lx):
        with np.errstate(invalid="ignore"):
            M = np.nanmean(Lx, axis=2).T
        return _flip_stats(M, pairs, nf, O)
    obs = stats(L)
    rng = np.random.default_rng(rng)
    if method == "parametric":
        if S < 2:
            raise ValueError("parametric null needs >= 2 seeds")
        with np.errstate(invalid="ignore"):
            cm = np.nanmean(L, axis=2, keepdims=True)
            R = (L - cm) * np.sqrt(S / (S - 1))                     # residuals around the cell means
            g = np.nanmean(L, axis=(1, 2))                          # (O,) optimizer means over all cells and seeds
        pool = np.transpose(R, (1, 2, 0)).reshape(C * S, O)         # residual vectors across optimizers
        pool = pool[np.isfinite(pool).all(1)]
        if not len(pool):
            raise ValueError("no (cell, seed) with all optimizers present")
    else:
        with np.errstate(invalid="ignore"):
            Lc = L - np.nanmean(L, axis=(0, 2), keepdims=True)
    sims = {k: [] for k in obs}
    for _ in range(n_sims):
        if method == "parametric":
            draw = pool[rng.integers(0, len(pool), size=(C, S))]    # (C, S, O)
            Ls = g[:, None, None] + np.transpose(draw, (2, 0, 1))
        else:
            Ls = np.take_along_axis(Lc, np.argsort(rng.random((O, C, S)), axis=1), 1)
        st = stats(Ls)
        for k in obs:
            sims[k].append(st[k][0])
    out = {}
    for k, (r, _t1, n) in obs.items():
        b = np.array(sims[k], float); b = b[np.isfinite(b)]
        name = "overall" if k is None else factor_names[k]
        if not len(b) or not np.isfinite(r):
            out[name] = dict(observed=r, null_mean=np.nan, null_lo=np.nan, null_hi=np.nan, excess=np.nan, p_upper=np.nan, n_pairs=n)
            continue
        lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
        out[name] = dict(observed=float(r), null_mean=float(b.mean()), null_lo=float(lo), null_hi=float(hi),
                         excess=float(r - b.mean()), p_upper=float((1 + (b >= r - 1e-12).sum()) / (1 + len(b))), n_pairs=n)
    return out
