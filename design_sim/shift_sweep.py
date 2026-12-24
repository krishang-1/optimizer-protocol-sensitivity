"""Systematic proxy bias: short-horizon optimum LR shifted vs full-horizon optimum (units of box; basin width w=0.15, d=2)."""
import numpy as np
from surfaces import *
rng = np.random.default_rng(9)
for bias in (0.0, 0.08, 0.15, 0.25, 0.4):
  for B in (16, 32):
    res = {k: [] for k in ("sobol", "sh3", "hyperband", "refine")}
    env = Env(0.005, 0.85, Surface([.5, .5], .15, 0, .12, bias), rng)
    for _ in range(300):
        s = Surface(rng.uniform(.2, .8, 2), .15, 0, .12, bias)
        for k in res: res[k].append(s.true(np.atleast_2d(STRATS[k](s, env, B, rng)))[0])
    print(f"shift={bias/.15:.1f} basin-widths B={B}", {k: round(float(np.mean(v)), 3) for k, v in res.items()})
