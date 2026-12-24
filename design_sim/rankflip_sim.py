"""Deliverable 3: rank-flip statistic simulation.
Stat: with C protocol cells, each giving scores for K optimizers, flip rate = mean over optimizer pairs (a,b) and cell pairs (c,c')
of 1[sign(s_a,c - s_b,c) != sign(s_a,c' - s_b,c')]  (pairwise-order discordance across cells; 0 = protocol-invariant ranking).
Model: score[k,c] = q_k + P[k,c] + noise; P ~ N(0, tau) protocol-by-optimizer interaction (systematic per cell, shared by seeds),
noise ~ N(0, sigma/sqrt(S)) seed noise averaged over S seeds. Lower score = better. All parameters ASSUMED."""
import numpy as np, json
from itertools import combinations

def flip_stat(M):
    K, C = M.shape; tot = 0; n = 0
    for a, b in combinations(range(K), 2):
        s = np.sign(M[a] - M[b])
        agree = (s[:, None] == s[None, :]); iu = np.triu_indices(C, 1)
        tot += (~agree[iu]).sum(); n += len(iu[0])
    return tot / n

def flip_stat_fast(M):
    K, C = M.shape; iu = np.triu_indices(C, 1); tot = 0; n = 0
    for a, b in combinations(range(K), 2):
        s = np.sign(M[a] - M[b]); tot += (s[iu[0]] != s[iu[1]]).sum(); n += len(iu[0])
    return tot / n

def simulate(q, tau, sigma, C, S, reps, rng):
    K = len(q); out = np.empty(reps)
    for r in range(reps):
        M = q[:, None] + rng.normal(0, tau, (K, C)) + rng.normal(0, sigma / np.sqrt(S), (K, C))
        out[r] = flip_stat_fast(M)
    return out

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    q_sets = {"gaps_0.01": np.array([0, .01, .02, .03]), "gaps_0.005": np.array([0, .005, .010, .015]),
              "gaps_0.02": np.array([0, .02, .04, .06]), "null_equal": np.zeros(4)}
    # sanity: no noise no interaction => flip = 0; null equal => flip ~ 1/3 for pairwise sign agreement (theory: P(disagree)=0.5)
    M = np.tile(q_sets["gaps_0.01"][:, None], (1, 6)); assert flip_stat_fast(M) == 0
    nul = simulate(np.zeros(4), 0.0, 0.005, 12, 1, 4000, rng); print("null-only flip rate (sigma only):", nul.mean().round(3), "(theory 0.5)")
    res = {}
    print("\nMean flip rate [sd across replications]  tau=protocol interaction sd, sigma=0.005, S seeds, C cells=12")
    for nm, q in q_sets.items():
        for tau in (0.0, 0.005, 0.01, 0.02):
            for S in (1, 3, 5):
                x = simulate(q, tau, 0.005, 12, S, 1500, rng)
                res[f"{nm}|tau{tau}|S{S}"] = (x.mean(), x.std())
        print(nm, {f"tau{t}": [round(res[f'{nm}|tau{t}|S{S}'][0], 3) for S in (1, 3, 5)] for t in (0.0, 0.005, 0.01, 0.02)})
    # SD of stat vs C and S -> number of cells to reach +-0.05 (95% half width = 1.96*sd)
    print("\nSD of flip estimate (gaps_0.01, tau=0.01, sigma=0.005) vs cells C and seeds S; half-width=1.96*sd")
    q = q_sets["gaps_0.01"]; tab = {}
    for C in (4, 6, 8, 12, 16, 24, 32):
        row = []
        for S in (1, 3, 5):
            x = simulate(q, 0.01, 0.005, C, S, 800, rng); row.append(round(1.96 * x.std(), 3)); tab[f"C{C}_S{S}"] = (x.mean(), x.std())
        print(f"C={C:2d}  halfwidth(S=1,3,5) = {row}")
    # replications of the *protocol* (new optimizer-by-cell interaction draw) are the dominant variance: the statistic is a
    # U-statistic over cells; seeds only shrink the sigma part. Cells needed for halfwidth<=0.05:
    print("\nCells needed for halfwidth<=0.05 under several (gap, tau):")
    need = {}
    for nm in ("gaps_0.005", "gaps_0.01", "gaps_0.02"):
        for tau in (0.005, 0.01, 0.02):
            found = None
            for C in (4, 6, 8, 12, 16, 24, 32, 48, 64):
                x = simulate(q_sets[nm], tau, 0.005, C, 3, 400, rng)
                if 1.96 * x.std() <= 0.05: found = C; break
            need[f"{nm}|tau{tau}"] = found; print(nm, tau, found)
    # Null flip: same noise, no true gap, tau=0 vs tau>0 (everything exchangeable => 0.5 regardless)
    print("\nNoise-only null flip, K=4 equal quality:", {S: round(simulate(np.zeros(4), 0.01, .005, 12, S, 1500, rng).mean(), 3) for S in (1, 5)})
    json.dump({"tab": {k: list(map(float, v)) for k, v in {**res, **tab}.items()}, "cells_needed": need, "null": float(nul.mean())},
              open("results/rankflip.json", "w"), indent=1)
