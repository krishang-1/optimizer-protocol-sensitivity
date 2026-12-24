import json, numpy as np
from tuning_sim import NAMES, BUDGETS, LEVELS
d = np.load("results/tuning_raw.npz"); R = d["R"]; sc = json.load(open("results/tuning_scenarios.json"))
print("R", R.shape)  # scen, rep, strat, budget
rng = np.random.default_rng(0)

def ci(x):  # bootstrap over scenarios (mean over reps within scenario) -> CI of mean regret
    m = x.mean(1); b = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(400)]
    return m.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

def table(mask, title, eps=None):
    print(f"\n{title}  (n_scen={mask.sum()})")
    print("mean true regret (nats) [95% CI over scenarios]; budgets", BUDGETS)
    for si, n in enumerate(NAMES):
        cells = []
        for bi in range(len(BUDGETS)):
            m, lo, hi = ci(R[mask][:, :, si, bi]); cells.append(f"{m:.4f}[{lo:.4f},{hi:.4f}]")
        print(f"{n:<10}", "  ".join(cells))
    for e in (0.01, 0.02):
        print(f"P(regret<={e}):")
        for si, n in enumerate(NAMES):
            print(f"{n:<10}", "  ".join(f"{(R[mask][:, :, si, bi] <= e).mean():.3f}" for bi in range(len(BUDGETS))))

allm = np.ones(len(sc), bool); table(allm, "ALL scenarios")
# sanity tests on the raw output
mean_b = R.mean((0, 1)); assert (np.diff(mean_b, axis=1) < 0.002).all(), "regret should (roughly) fall with budget"
print("\nSANITY: mean regret non-increasing with budget for every strategy:", bool((np.diff(mean_b, axis=1) <= 1e-4).all()))
# flip analysis: win-rate / rank, by assumption level
def score(mask): return R[mask].mean((0, 1))   # strat x budget
print("\nBest strategy (lowest mean regret) at B=16 and B=32 by assumption level:")
for k, lv in LEVELS.items():
    for v in lv:
        mask = np.array([s[k] == v for s in sc])
        sc_ = score(mask); b16 = NAMES[sc_[:, 1].argmin()]; b32 = NAMES[sc_[:, 3].argmin()]
        # also rank of sh3, sobol
        print(f"{k:>6}={str(v):<5} best@16={b16:<9} best@32={b32:<9}  sobol={sc_[:,3][NAMES.index('sobol')]:.4f} sh3={sc_[:,3][NAMES.index('sh3')]:.4f} hb={sc_[:,3][NAMES.index('hyperband')]:.4f} refine={sc_[:,3][NAMES.index('refine')]:.4f} grid={sc_[:,3][NAMES.index('grid')]:.4f}")
for k, v, ttl in (("rho", 0.5, "rho=0.5 (poor proxy)"), ("cliff", 0.12, "close cliff 0.12"), ("d", 3, "3-D (aux LR)"), ("w", 0.08, "narrow basin w=0.08"), ("sigma", 0.01, "high noise sigma=0.01")):
    table(np.array([s[k] == v for s in sc]), ttl)
# worst-case (max over assumption-cells of cell-mean regret) at each budget = robustness
print("\nWORST-CASE over single-assumption levels (max of level-mean regret) and mean-of-ranks at B=16,32")
for bi in (1, 3):
    rows = []
    for si, n in enumerate(NAMES):
        lv_means = [R[np.array([s[k] == v for s in sc])][:, :, si, bi].mean() for k, lv in LEVELS.items() for v in lv]
        rk = []
        for k, lv in LEVELS.items():
            for v in lv:
                m = R[np.array([s[k] == v for s in sc])].mean((0, 1))[:, bi]; rk.append((m.argsort().argsort())[si] + 1)
        rows.append((n, max(lv_means), np.mean(rk)))
    print(f"B={BUDGETS[bi]}:", [(n, round(w, 4), round(r, 2)) for n, w, r in sorted(rows, key=lambda t: t[1])])
