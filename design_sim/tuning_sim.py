"""Deliverable 1: tuning strategy simulation at equal total budget (budget in full-run equivalents)."""
import itertools, sys, time, json
import numpy as np
from multiprocessing import Pool
from surfaces import *

BUDGETS = [8, 16, 24, 32, 48]
LEVELS = dict(w=[0.08, 0.15, 0.30], sigma=[0.002, 0.005, 0.01], cliff=[None, 0.12, 0.30],
              rho=[0.5, 0.7, 0.85, 0.95], d=[2, 3], ridge=[0.0, 0.7], bias=[0.0, 0.08])
NAMES = list(STRATS)

def all_scenarios():
    keys = list(LEVELS)
    return [dict(zip(keys, v)) for v in itertools.product(*[LEVELS[k] for k in keys])]

def run_scenario(args):
    idx, sc, reps = args
    ss = np.random.SeedSequence([20261219, idx])
    rng = np.random.default_rng(ss)
    tmpl = Surface(np.full(sc["d"], 0.5), sc["w"], sc["ridge"], sc["cliff"], sc["bias"])
    env = Env(sc["sigma"], sc["rho"], tmpl, rng)
    out = np.zeros((reps, len(NAMES), len(BUDGETS)))
    for r in range(reps):
        x0 = rng.uniform(0.2, 0.8, sc["d"])
        surf = Surface(x0, sc["w"], sc["ridge"], sc["cliff"], sc["bias"])
        for bi, B in enumerate(BUDGETS):
            for si, nm in enumerate(NAMES):
                x = STRATS[nm](surf, env, B, rng)
                out[r, si, bi] = surf.true(np.atleast_2d(x))[0]   # regret = true delta (optimum has delta 0)
    return idx, out

if __name__ == "__main__":
    nsc = int(sys.argv[1]); reps = int(sys.argv[2])
    sc_all = all_scenarios()
    sel = np.arange(len(sc_all)) if nsc >= len(sc_all) else np.random.default_rng(1).choice(len(sc_all), nsc, replace=False)
    jobs = [(int(i), sc_all[i], reps) for i in sel]
    t = time.time()
    with Pool(2) as p: res = p.map(run_scenario, jobs, chunksize=4)
    R = np.stack([r[1] for r in res])
    np.savez("results/tuning_raw.npz", R=R, idx=np.array([r[0] for r in res]))
    json.dump([sc_all[i] for i in sel], open("results/tuning_scenarios.json", "w"))
    print("done", R.shape, time.time() - t)
