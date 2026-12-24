"""Synthetic hyper-parameter response surfaces + tuning strategies (shared module).
Domain: unit cube [0,1]^d  (axis0 = log-LR, axis1 = log-WD, axis2 = optional aux-LR for Muon-like methods).
Loss gap above optimum ("delta", nats): DMAX*(1-exp(-q)), q = anisotropic (optionally ridge-correlated) quadratic form.
Cliff: if axis0 > x0[0]+cliff  -> run diverges -> loss = DMAX+DIV_PENALTY (observable, i.e. detectable).
"""
import math, warnings
import numpy as np
from scipy.stats import qmc

DMAX = 0.3
DIV_PENALTY = 0.5
warnings.filterwarnings("ignore", category=UserWarning)


def delta_fn(U, w, ridge=0.0, dmax=DMAX):
    z = U / w
    if ridge:
        q = (z[..., 0] ** 2 - 2 * ridge * z[..., 0] * z[..., 1] + z[..., 1] ** 2) / (1 - ridge ** 2)
    else:
        q = z[..., 0] ** 2 + z[..., 1] ** 2
    if U.shape[-1] == 3:
        q = q + z[..., 2] ** 2
    return dmax * (1 - np.exp(-q))


def widths(w, d):
    # LR axis narrowest, WD axis 2x wider, aux-LR 1.5x wider (assumption)
    return np.array([w, 2 * w, 1.5 * w][:d])


class Surface:
    def __init__(self, x0, w, ridge=0.0, cliff=None, proxy_shift=0.0, dmax=DMAX):
        self.x0 = np.asarray(x0, float); self.d = len(self.x0)
        self.w = widths(w, self.d); self.ridge = ridge; self.cliff = cliff
        self.dmax = dmax; self.shift = np.zeros(self.d); self.shift[0] = proxy_shift

    def div(self, X):
        if self.cliff is None: return np.zeros(len(X), bool)
        return X[:, 0] > self.x0[0] + self.cliff

    def true(self, X):
        v = delta_fn(X - self.x0, self.w, self.ridge, self.dmax)
        return np.where(self.div(X), self.dmax + DIV_PENALTY, v)

    def proxy_true(self, X):
        v = delta_fn(X - self.x0 - self.shift, self.w, self.ridge, self.dmax)
        return np.where(self.div(X), self.dmax + DIV_PENALTY, v)


def calibrate_proxy(template, rho_f, rng, n=20000):
    """Noise sd s so that corr(proxy_obs, full) = rho_f over random non-diverged configs of the template surface."""
    if rho_f >= 0.9999: return 0.0
    X = rng.random((n, template.d)); m = ~template.div(X); X = X[m]
    a = template.true(X); b = template.proxy_true(X)
    # correlation is defined over the COMPETITIVE configs (best 15% of the box by true loss), not the whole box:
    # a whole-box correlation is dominated by the easy 'far from optimum' signal and would make rho irrelevant.
    keep = a <= np.quantile(a, 0.15); X, a, b = X[keep], a[keep], b[keep]
    cov = np.cov(a, b)[0, 1]; sa = a.std(); vb = b.var()
    s2 = (cov / (rho_f * sa)) ** 2 - vb
    return math.sqrt(max(s2, 0.0))


def rho_of_f(rho, f):
    """Assumption: proxy/full correlation rises linearly in log(1/f); rho defined at f=1/9."""
    if f >= 1: return 1.0
    return 1 - (1 - rho) * (math.log(1 / f) / math.log(9))


class Env:
    def __init__(self, sigma, rho, template, rng):
        self.sigma = sigma; self.rho = rho; self.s = {}
        for f in (1 / 9, 1 / 3):
            self.s[round(f, 6)] = calibrate_proxy(template, rho_of_f(rho, f), rng)

    def full(self, surf, X, rng):
        return surf.true(X) + rng.normal(0, self.sigma, len(X))

    def proxy(self, surf, X, f, rng):
        if f >= 1: return self.full(surf, X, rng)
        s = self.s[round(f, 6)]
        return surf.proxy_true(X) + rng.normal(0, math.hypot(s, self.sigma), len(X))


# ---------------- samplers ----------------
def sobol_pts(n, d, rng):
    m = max(1, math.ceil(math.log2(max(n, 2))))
    return qmc.Sobol(d, scramble=True, seed=rng.integers(1 << 31)).random_base2(m)[:n]


def grid_shape(B, d):
    best = None
    rng_ = range(1, B + 1)
    if d == 2:
        for a in rng_:
            for b in range(a, B + 1):
                if a * b <= B:
                    key = (a * b, -(b - a)); best = max(best, (key, (b, a))) if best else (key, (b, a))
    else:
        for a in range(1, B + 1):
            for b in range(a, B + 1):
                for c in range(b, B + 1):
                    if a * b * c <= B:
                        key = (a * b * c, -(c - a)); cand = (key, (c, b, a))
                        best = max(best, cand) if best else cand
    return best[1]


def grid_pts(B, d):
    shp = grid_shape(B, d)  # axis0 gets the most levels (LR is the sensitive axis)
    axes = [(np.arange(n) + 0.5) / n for n in shp]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)


# ---------------- strategies: return chosen config index info (X_chosen) ----------------
def pick(surf, env, X, y):
    return X[int(np.argmin(y))]


def s_grid(surf, env, B, rng):
    X = grid_pts(B, surf.d); return pick(surf, env, X, env.full(surf, X, rng))

def s_random(surf, env, B, rng):
    X = rng.random((B, surf.d)); return pick(surf, env, X, env.full(surf, X, rng))

def s_sobol(surf, env, B, rng):
    X = sobol_pts(B, surf.d, rng); return pick(surf, env, X, env.full(surf, X, rng))

def sh_cost(n, fs, eta):
    c, m = 0.0, n
    for f in fs: c += m * f; m = math.ceil(m / eta)
    return c

def s_sh(surf, env, B, rng, rounds=3, eta=3):
    fs = [eta ** -(rounds - 1 - i) for i in range(rounds)]
    n0 = 1
    while sh_cost(n0 + 1, fs, eta) <= B + 1e-9: n0 += 1
    X = sobol_pts(n0, surf.d, rng)
    for i, f in enumerate(fs):
        y = env.proxy(surf, X, f, rng)
        if i == len(fs) - 1: return X[int(np.argmin(y))], float(y.min())
        k = math.ceil(len(X) / eta); X = X[np.argsort(y)[:k]]

def s_sh3(surf, env, B, rng): return s_sh(surf, env, B, rng, 3, 3)[0]
def s_sh2(surf, env, B, rng): return s_sh(surf, env, B, rng, 2, 3)[0]

def s_hyperband(surf, env, B, rng):
    b1 = B / 2; b2 = B - b1
    xa, ya = s_sh(surf, env, b1, rng, 3, 3)
    n2 = max(1, int(b2)); X = sobol_pts(n2, surf.d, rng); y = env.full(surf, X, rng)
    return xa if ya <= y.min() else X[int(np.argmin(y))]

def s_refine(surf, env, B, rng):
    n1 = max(1, B // 2); X1 = sobol_pts(n1, surf.d, rng); y1 = env.full(surf, X1, rng)
    best = X1[int(np.argmin(y1))]
    X2 = np.clip(best + rng.normal(0, 0.07, (B - n1, surf.d)), 0, 1)
    if len(X2) == 0: return best
    y2 = env.full(surf, X2, rng)
    return best if y1.min() <= y2.min() else X2[int(np.argmin(y2))]

STRATS = {"grid": s_grid, "random": s_random, "sobol": s_sobol, "sh3": s_sh3,
          "sh2": s_sh2, "hyperband": s_hyperband, "refine": s_refine}
