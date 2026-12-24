"""Equal-data / equal-time curve metrics and optimizer-step share.  See METRICS.md.
A curve is a dict of equal-length arrays: tokens, time (cumulative train seconds excl. eval), val, and optionally
opt_s / fb_s (per-step seconds averaged over the interval ending at each row) and step."""
from __future__ import annotations
import numpy as np


def _valid(c):
    m = np.isfinite(np.asarray(c["val"], float))
    return {k: np.asarray(v, float)[m] for k, v in c.items() if hasattr(v, "__len__") and len(v) == len(m)}


def curve_auc(x, y, lo, hi):
    """Mean of y over x in [lo,hi] (trapezoid on linearly-interpolated curve, divided by hi-lo)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if hi <= lo:
        raise ValueError("empty window")
    xs = np.concatenate([[lo], x[(x > lo) & (x < hi)], [hi]])
    ys = np.interp(xs, x, y)
    return float(np.trapz(ys, xs) / (hi - lo)) if hasattr(np, "trapz") else float(np.trapezoid(ys, xs) / (hi - lo))


def common_window(curves, axis="tokens"):
    """[max over curves of first POSITIVE x, min over curves of last x]  (step 0 excluded: all runs share it)."""
    los = [min(v for v in _valid(c)[axis] if v > 0) for c in curves]
    his = [_valid(c)[axis].max() for c in curves]
    return max(los), min(his)


def equal_data_auc(curves, window=None):
    """Mean val loss over the common token window. Returns list aligned with `curves`."""
    lo, hi = window or common_window(curves, "tokens")
    return [curve_auc(_valid(c)["tokens"], _valid(c)["val"], lo, hi) for c in curves]


def normalize_time(t, ref_seconds_per_step=None, step_tokens=None):
    """Time normalisation.  Raw time = cumulative wall_clock_train_seconds (eval excluded).  If
    ref_seconds_per_step is given, t is divided by it, giving units of 'reference steps' (e.g. AdamW steps
    measured on the SAME machine/session), which removes machine speed (Colab T4 vs CPU) from the axis."""
    t = np.asarray(t, float)
    return t if not ref_seconds_per_step else t / ref_seconds_per_step


def equal_time_auc(curves, T=None, window_lo_frac=0.0):
    """Mean val loss over wall-clock [lo, T] (time-averaged, normalised by T-lo).  T defaults to the shortest
    total training time among curves.  lo = window_lo_frac*T (default 0 includes the common init loss at t=0)."""
    cs = [_valid(c) for c in curves]
    T = T or min(c["time"].max() for c in cs)
    lo = window_lo_frac * T
    return [curve_auc(c["time"], c["val"], lo, T) for c in cs]


def equal_time_endpoint(curves, T=None):
    """Val loss at wall-clock T (linear interpolation).  CAVEAT (METRICS.md): with an LR schedule tied to the token
    budget, an interpolated loss at T<end is measured at un-annealed LR; use equal_time_token_budgets + rerun for
    a schedule-fair equal-time endpoint."""
    cs = [_valid(c) for c in curves]
    T = T or min(c["time"].max() for c in cs)
    return [float(np.interp(T, c["time"], c["val"])) for c in cs]


def equal_time_token_budgets(seconds_per_step: dict, T: float, tokens_per_step: int):
    """Token budget per optimizer such that budget/tokens_per_step steps take ~T seconds (rounded down to a whole
    number of steps).  Feed into a new manifest for a schedule-fair equal-wall-clock comparison."""
    return {k: int(np.floor(T / s + 1e-9)) * tokens_per_step for k, s in seconds_per_step.items()}


def optimizer_step_share(curve):
    """Fraction of step time spent in optimizer.step(): sum(opt_s*dsteps)/sum((opt_s+fb_s)*dsteps) over rows>0."""
    step = np.asarray(curve["step"], float)
    opt = np.array([np.nan if v is None else v for v in curve["opt_s"]], float)
    fb = np.array([np.nan if v is None else v for v in curve["fb_s"]], float)
    w = np.diff(np.concatenate([[0.0], step]))
    m = np.isfinite(opt) & np.isfinite(fb) & (w > 0)
    return float((opt[m] * w[m]).sum() / ((opt[m] + fb[m]) * w[m]).sum())


def equal_time_endpoint_checked(curves, T=None, final_lr_frac=0.0, tol=0.02, tail=0.01):
    """equal_time_endpoint plus a check of the audit-M7 artefact: with an LR schedule tied to the token budget, a curve
    that continues past T is read off at an UN-ANNEALED learning rate, so the endpoint is not comparable with a final
    loss.  A curve counts as un-annealed at T when it runs more than `tail` (relative) past T and its lr_factor at T
    exceeds final_lr_frac + tol (or lr_factor is unknown).  Returns dict(T, values, lr_factor_at_T, unannealed, warnings)."""
    cs = [_valid(c) for c in curves]
    T = T or min(c["time"].max() for c in cs)
    vals, lrf, un = [], [], []
    for c in cs:
        vals.append(float(np.interp(T, c["time"], c["val"])))
        f = float(np.interp(T, c["time"], c["lr_factor"])) if "lr_factor" in c and np.isfinite(c["lr_factor"]).all() else float("nan")
        lrf.append(f)
        un.append(bool(c["time"].max() > T * (1 + tail) and (not np.isfinite(f) or f > final_lr_frac + tol)))
    warns = []
    if any(un):
        warns.append(f"{sum(un)} of {len(un)} curve(s) are cut at T={T:.2f}s while the learning rate is still un-annealed: their endpoint "
                     f"is not comparable with a final loss (audit M7). Use equal_time_token_budgets() and rerun each optimizer with its own "
                     f"token budget so that every schedule finishes at ~T.")
    return dict(T=float(T), values=vals, lr_factor_at_T=lrf, unannealed=un, warnings=warns)
