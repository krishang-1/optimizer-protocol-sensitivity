> **Audit corrections (see `docs/AUDIT.md`, M2 and m7).** (1) The seeds-for-power table is for the paired *t*-test; the bootstrap CI that the harness used to
> report is much less powerful and under-covers for n <= 5, so "3 seeds is enough for gaps >= 0.02" does not hold for it. The report now prints the exact paired
> t interval next to the bootstrap-t and warns for n < 5; plan >= 5 seeds for headline contrasts. (2) The 30-40% SH3-vs-Sobol advantage depends on the surface
> family; an independent family gave 47-62% (same sign). Treat it as ordering evidence only, and verify proxy-vs-full rank agreement per optimizer in a pilot.
> (3) The planned 10M-model / 200M-token design needs a corpus >= 5-10x the largest token budget (or `epochs_allowed: 1`); see `tools/build_corpus.py`.

# Design-allocation simulation: recommendations (optimizer study, 4 optimizers, 10M-30M LMs, single T4)

Everything below comes from synthetic simulation and arithmetic with ASSUMED inputs (literature priors were paraphrased and are unverified). No T4 throughput was measured. Scripts: `surfaces.py`, `tuning_sim.py`, `analyze_tuning.py`, `rho_sweep.py`, `shift_sweep.py`, `power_sim.py`, `rankflip_sim.py`, `compute_planner.py`, `tests.py` (all 9 tests pass). Raw output in `results/`.

## 1. Tuning strategy (results/tuning_analysis.txt, rho_sweep.txt, shift_sweep.txt)

Setup: 864 scenarios (basin width w in {0.08,0.15,0.30} of the search box, seed noise sd {0.002,0.005,0.01} nats, divergence cliff {none, 0.12, 0.30}, proxy correlation rho {0.5..0.95}, 2-D or 3-D (aux LR), LR-WD ridge {0, 0.7}, proxy optimum shift {0, 0.08}), 30 random optima each, equal total budget in full-run equivalents. "SH3" = successive halving, 3 rungs at 1/9, 1/3 and full horizon, eta=3, proxy cost charged (about 3B candidates enter at 1/9 horizon for budget B). Regret = true loss gap to the optimum (nats), CI = bootstrap over scenarios.

Mean regret (nats), all scenarios, [95% CI]:

| strategy | B=8 | B=16 | B=32 | B=48 | P(regret<=0.02) at B=16 / 48 |
|---|---|---|---|---|---|
| random | 0.182 | 0.146 | 0.113 | 0.096 | 0.11 / 0.24 |
| grid | 0.156 | 0.130 | 0.099 | 0.086 | 0.11 / 0.28 |
| sobol | 0.170 | 0.135 | 0.103 | 0.087 | 0.12 / 0.27 |
| hyperband-style (half SH, half full) | 0.156 | 0.113 | 0.083 | 0.066 | 0.19 / 0.38 |
| SH3 | 0.127 [0.122,0.133] | 0.092 [0.087,0.096] | 0.065 [0.062,0.069] | 0.052 [0.049,0.056] | 0.26 / 0.46 |
| sobol + local refine (half/half) | 0.174 | 0.121 | 0.074 | 0.054 | 0.21 / 0.51 |

Findings:
- Grid vs Sobol vs random: grid and Sobol are statistically indistinguishable here (CIs overlap); random is consistently worst (about 8-12% worse). Grid is not "bad" in 2-D at these budgets; in 3-D its few levels per axis hurt, and Sobol is the safer default.
- SH3 had the lowest mean regret at every budget and in every single-assumption slice (best in all 19 level-slices at B=16 and B=32; mean regret 30-40% below Sobol). Most of this comes from looking at roughly 3x more candidates cheaply. At B=48 the Sobol+refine hybrid ties SH3 on mean and beats it on P(regret<=0.02) (0.51 vs 0.46).
- Absolute regrets (0.05-0.15 nats) are driven by my box-to-basin ratio (basin 8-30% of the box). They are not predictions. Only the ordering and relative gaps are informative. With a well-narrowed prior box, all regrets would be far smaller.
- P(within 0.01 nats of the optimum) is low for everything (<=0.30 at B=48, SH3). With seed noise 0.002-0.01, "exact optimum" is not identifiable at these budgets; plan on near-optimum (a few hundredths of a nat) and report tuning-budget regret honestly.

What flips the recommendation (proxy-quality assumptions; rho is defined on the best 15% of configs, where it matters):
- Proxy correlation: SH3 stays best for rho >= ~0.2-0.3 (surprisingly flat from 0.3 to 0.95, because the final rung is full length). At rho <= ~0.1 (proxy about pure noise), SH3 is the worst strategy and Sobol+refine wins (e.g. 2-D, B=32: refine 0.021 vs SH3 0.104 at rho=0).
- Systematic proxy bias (short-horizon optimum LR shifted from the full-horizon optimum): SH3 holds up to a shift of about 1.7 basin widths; at 2.7 basin widths it is worse than Sobol (B=32: 0.074 vs 0.039) and refine wins. This is the risk to watch for real runs: short runs tend to prefer higher LR. Check it with a small pilot (a few configs at both horizons per optimizer) before trusting SH.
- Dimension: 3-D (aux LR) raises all regrets by roughly 3x; the ordering stays. Muon/SOAP get extra axes, so give them more budget, or fix the auxiliary axis from a short pilot.
- Cliff location and seed noise (0.002-0.01) did not change the ordering.

Recommendation: SH-style search (about 24 configs at 1/9 horizon, 8 at 1/3, 3 at full length per optimizer, about 8 full-run equivalents) after a pilot that verifies proxy-vs-full rank agreement. If the pilot shows poor agreement (rank correlation under about 0.3 among reasonable configs, or an optimum shift of 2 or more grid steps), fall back to Sobol plus a local refinement at full length. Do not use random search. Use the same budget definition for every optimizer.

## 2. Seeds and power (results/power.txt)

Paired t-test, 80% power, alpha 0.05, sd = sd of the per-seed paired difference (number of seeds):

| gap (nats) \ sd_diff | 0.001 | 0.002 | 0.005 | 0.01 |
|---|---|---|---|---|
| 0.002 | 5 | 10 | 52 | 199 |
| 0.005 | 3 | 4 | 10 | 34 |
| 0.01 | 3 | 3 | 5 | 10 |
| 0.02 | 3 | 3 | 3 | 5 |
| 0.05 | 3 | 3 | 3 | 4 |

(3 is the floor I enforce. A Monte Carlo check gave simulated power 0.80-0.91 at these n.) Unpaired runs need more (sd*sqrt2). Bonferroni over 6 pairwise comparisons adds roughly 1-3 seeds in the practical region (e.g. gap 0.01, sd 0.005: 5 -> 7).

Winner's curse (K candidates, true config spread sd 0.01 nats): tuning on one seed and reporting that same seed's loss is optimistic by 0.0032/0.0044/0.0050 nats (K=8/24/48, sigma=0.005) and 0.010-0.016 at sigma=0.01. Reporting on fresh seeds removes it (bias within +-0.0001). This bias exceeds the likely gaps between good optimizers, so same-seed reporting can fabricate a ranking. Tune on seed A, report on fresh seeds B (3-5 of them), and pair seeds across optimizers (shared data order and init where possible).

Seeds: 3 is enough only for gaps of 0.02 nats or more (or 0.01 with sd_diff <= 0.002). Use 5 for the headline comparison. Gaps near 0.005 with sd 0.005 need about 10, so state plainly that those cannot be resolved.

## 3. Rank-flip statistic (results/rankflip.txt)

Statistic: mean, over optimizer pairs and pairs of protocol cells, of 1[pairwise order differs between the two cells]. It is 0 when ranking is protocol-invariant.
- Noise-only null (all four optimizers truly equal): 0.50, independent of seeds and cells. Any reported flip rate should be compared against 0.5, not 0.
- It depends on the ratio of true gaps to protocol-interaction size (tau), so it is not comparable across studies. Example (12 cells, sigma=0.005, 3 seeds): gaps 0.01 apart with tau=0 gives 0.006; tau=0.005 gives 0.10; tau=0.01 gives 0.25; tau=0.02 gives 0.40. Gaps 0.02 apart: 0.00 / 0.01 / 0.08 / 0.24.
- Seeds barely help once tau > 0, because the interaction is shared across seeds. Cells are what reduce variance. Half-width of the 95% interval (gaps 0.01, tau=0.01): C=4: 0.21, 8: 0.14, 12: 0.12, 16: 0.10, 24: 0.08, 32: 0.07.
- To reach +-0.05, roughly 32-64 cells or more are needed in the settings tried (4 cells suffice only when gaps are large vs tau). That is likely infeasible within 100-400 T4-hours. So 6-12 cells give a point estimate of roughly +-0.12-0.17. Report it with a bootstrap CI and as a descriptive diagnostic, plus a simpler companion: how often the top-1 optimizer changes across cells. Do not claim +-0.05 precision.
- Caveat: the SD is across replications of both the protocol draw and the noise (generalising to a protocol population). For a fixed set of cells actually run, uncertainty about that fixed set is smaller, but then the claim applies to those cells only.

## 4. Compute planner (results/planner_table.txt, compute_planner.py)

Formula (per optimizer o, size m, multiplier mu; D = 20*mu*P_m tokens; T = D/(tps_m/overhead_o)/3600 hours):
total = (sum_o,m trials*tune_frac*T(mu=1) + sum_o,m,mu seeds*T(m,mu) + sum_o,m extra_cells*T(mu=1)) * (1+rerun_frac).
Assumed (not measured): tokens/s are inputs (20k/50k/100k for 10M; 30M taken as one third of that); step-time overheads relative to AdamW (default 1.0/1.05 SF/1.35 SOAP/1.25 Muon; pessimistic 1.0/1.05/1.6/2.5, reflecting the 56-70% optimizer-step prior); tuning once per size at 1x, reused at 4x; rerun waste 15-25%. Not modelled: eval time, data loading, memory limits, Colab session limits (a 3-hour run may not fit a single session without checkpoint/resume), dual-GPU Kaggle (halves wall-clock, not T4-hours).

Total T4-hours at 20k / 50k / 100k tokens/s (10M), default overheads (refimpl overheads in parentheses at 50k):

| design | 20k | 50k | 100k |
|---|---|---|---|
| A: 10M, 1x, 8 trials at 25% horizon, 3 seeds, 2 cells | 104 | 42 (55) | 21 |
| B: 10M, 1x+4x, 16 trials, 3 seeds, 4 cells | 357 | 143 (189) | 71 |
| E: 10M, 1x+4x, 24 trials, 5 seeds, 6 cells | 597 | 239 (316) | 120 |
| C: 10M+30M, 1x, 16 trials, 3 seeds, 4 cells | 1705 | 682 | 341 |
| D: 10M+30M, 1x, 24 trials, 5 seeds, 6 cells | 2745 | 1098 | 549 |
| F: full (10M+30M, 1x+4x, 24 trials, 5 seeds, 6 cells) | 5974 | 2390 | 1195 |

Fit: 100 T4h: A at >=50k tok/s, B at >=100k. 200 T4h: A always at 20k+ (barely at 20k), B at >=50k, E at >=100k. 400 T4h: A, B at >=20k (357), E at >=50k, C only at >=100k. The full design is infeasible (about 1200-6000 T4h) at any tested throughput, including with a 30M model, because 30M x 4x x seeds dominates. Note: "trials" here are 25%-horizon runs, so 16 trials = 4 full-run equivalents; this is cheaper than the SH budget of 8 in section 1, so add roughly 4 full-run equivalents per optimizer to the tuning cost if you follow SH exactly.

## 5. Minimal credible design

10M model only, 1x (200M tokens) budget, 4 optimizers, SH-style tuning (about 8 full-run equivalents each, after a pilot), 5 fresh seeds paired across optimizers for the final comparison, tuning on separate seeds, 6-8 protocol cells (schedule, checkpoint, tuning budget) reported with a bootstrap CI, 4x-token curves for one size if the budget allows (design B/E). Roughly 100-250 T4h at 50k tok/s; confirm with a measured throughput first. A 30M model only for a reduced check (final runs, 3 seeds, defaults plus tuned LR), not a full study.

## What the simulation does NOT support
- No claim about which optimizer wins, real loss landscapes, or real noise levels. Surfaces are smooth, unimodal, and Gaussian-like; real ones have interactions with schedule, warmup, batch size and model size.
- Proxy noise is independent Gaussian plus a pure LR shift. Real short-horizon proxies can have structured rank reversals that I only partly captured (shift sweep).
- Seed noise, gaps, tau and T4 throughput are assumed, and the priors are paraphrased, not verified. Power depends directly on measured sd_diff: measure it first (3-5 seeds of two optimizers at one setting).
- Regret magnitudes depend on the arbitrary box-to-basin ratio. Do not quote them as expected performance.
- 30M throughput = one third of 10M is a placeholder. Optimizer overheads are placeholders. Planner hours are arithmetic, not measurements.
- Tuning transfer from 1x to 4x tokens, and from 10M to 30M, is assumed in the planner, not tested.
