"""Where does the proxy-correlation assumption flip the recommendation? Sweep rho (defined on the competitive top-15% configs, at f=1/9)
down to 0, with and without proxy optimum shift. Also reports achieved correlation of the calibrated proxy."""
import numpy as np, json
from surfaces import *
rng = np.random.default_rng(5); out = {}
rows = []
for w, d in ((0.15, 2), (0.15, 3), (0.08, 3)):
  for bias in (0.0, 0.08):
    for rho in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.95):
      for B in (16, 32):
        res = {k: [] for k in ("sobol", "sh3", "hyperband", "refine")}
        env = Env(0.005, rho, Surface(np.full(d, .5), w, 0, 0.12, bias), rng) if rho > 0 else None
        if rho == 0:  # proxy = pure noise of large scale
            env = Env(0.005, 0.999, Surface(np.full(d, .5), w, 0, 0.12, bias), rng); env.s = {k: 10.0 for k in env.s}
        for _ in range(300):
            s = Surface(rng.uniform(.2, .8, d), w, 0, 0.12, bias)
            for k in res: res[k].append(s.true(np.atleast_2d(STRATS[k](s, env, B, rng)))[0])
        m = {k: float(np.mean(v)) for k, v in res.items()}; se = {k: float(np.std(v) / np.sqrt(len(v))) for k, v in res.items()}
        rows.append(dict(w=w, d=d, bias=bias, rho=rho, B=B, mean=m, se=se))
        print(f"w={w} d={d} bias={bias} rho={rho} B={B}: " + " ".join(f"{k}={m[k]:.3f}" for k in m) + f"  best={min(m, key=m.get)}", flush=True)
json.dump(rows, open("results/rho_sweep.json", "w"), indent=1)
