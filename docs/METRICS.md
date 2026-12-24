# METRICS.md

All metrics: lower loss is better; "loss" = mean token cross-entropy (nats/byte) on the fixed validation windows
(`data.eval_windows`) unless stated. Diverged runs enter analysis with `loss = init_val_loss` (no progress), flagged
`diverged=True` (`analysis.load.load_runs`). All tests: `tests/test_analysis.py` (synthetic, planted truth) unless noted.

## Common conventions
* Unit of replication = seed. A seed fixes init AND data order for every optimizer (paired), so differences are paired by seed.
* "Cell" = one assignment of all protocol factors (budget, schedule, batch size, precision, hp-selection rule, ...).
* `optimizer_step_seconds` in the curve = time from end of forward/backward to end of `step()`, INCLUDING grad unscale,
  non-finite check and grad clipping (same for all optimizers, so it is a fair-ish lower bound on "optimizer overhead"
  but is not pure `step()`). `forward_backward_seconds` includes batch generation and host->device copy.
  On GPU both are synchronised (`cuda.synchronize`) so the split is valid; CPU timings are noisy (shared cores).

## (a) Paired bootstrap CI  -- `paired_bootstrap_ci`
* Definition: CI for mean_s(a_s - b_s) over paired seeds s. Formula: bootstrap-t. d_s=a_s-b_s, m=mean d, se=sd(d)/sqrt(n);
  resample seeds B times, t*=(m*-m)/se*; CI=[m - q_{1-a/2}(t*)se, m - q_{a/2}(t*)se]. `method="percentile"` also available.
* Inputs: per-seed losses of two configs with identical seed sets. Output: mean, lo, hi, se, n.
* Failure modes: n<2 -> NaN CI; all-equal diffs -> degenerate point CI; n<=3 is unreliable for ANY bootstrap (t* distribution
  barely sampled: with 3 seeds only 10 distinct resamples exist); percentile variant under-covers at small n;
  non-paired seeds silently invalidate the pairing (caller must align seeds - `report.py` intersects seed sets).
* Guarding tests: `test_bootstrap_zero_diff_coverage_t` (600 simulated datasets, true diff 0, n=10: coverage in [92.5%,97.5%]),
  `..percentile_small_n..`, `..planted_nonzero..`, `..pairing_matters`.

## (b) Equal-data and equal-time curves  -- `curves.py`
* Equal-data AUC = (1/(x_hi-x_lo)) * integral of linearly interpolated val loss over tokens in [x_lo,x_hi]; window =
  `common_window`: from the first positive eval point (step 0 is excluded, it is identical for all) to the shortest run's end.
  Interpretation: average loss over training (rewards fast early progress). Endpoint metric = final val loss.
* Equal-time: time axis = cumulative `wall_clock_train_seconds` (train step only; eval and checkpointing excluded).
  `equal_time_auc(T)` = mean val loss over wall-clock [0,T] (T default = shortest total train time; includes t=0 init loss).
  `equal_time_endpoint(T)` = interpolated val loss at T.
  Time normalisation: `normalize_time(t, ref_seconds_per_step)` divides by the seconds/step of a reference optimizer measured
  in the SAME session/hardware, giving "reference-step units" -> comparable across Colab/Kaggle GPU types.
* **Key failure mode:** interpolated loss at T < run end is measured at un-annealed LR when the schedule is tied to the
  token budget, which penalises the slower optimizer unfairly. The schedule-fair equal-time comparison is a RERUN with
  budgets from `equal_time_token_budgets(seconds_per_step, T, tokens_per_step)`. Other failure modes: noisy GPU clocks
  (use median per-step time), timing excluded for eval but included for data-fetch.
* Guarding tests: `test_equal_data_auc_planted`, `test_equal_time_planted` (planted 2x slower optimizer with identical loss-vs-token
  curve: equal-data tie, equal-time gap exactly as computed analytically).

## (c) Optimizer-step share  -- `optimizer_step_share`
* share = sum_i opt_i * dsteps_i / sum_i (opt_i + fb_i) * dsteps_i, over eval rows with step>0 (rows hold interval means).
* Failure modes: includes clip/unscale (see conventions); CPU noise; async GPU if sync were removed (it is not).
* Test: `test_step_share_planted`.

## (d) Rank-flip rate  -- `rankflip.py`
* Setup: optimizers O (K=|O|), protocol factors F_1..F_m, cell c = (level of each factor). For each cell and optimizer, the cell score
  S(o,c) = mean over seeds of final val loss (hyperparameters inside a cell are whatever that protocol prescribes, e.g. "tuned
  per cell" or "library default").
* Kendall distance d(c,c') = (1/C(K,2)) * sum over optimizer pairs {i,j} of 1[(S(i,c)-S(j,c))(S(i,c')-S(j,c')) < 0]
  (a pair tied in exactly one cell counts 0.5, tied in both 0). d in [0,1]; 1 = ordering fully reversed.
* RankFlip(F) = mean of d(c,c') over ALL unordered pairs of cells that differ ONLY in factor F (any two levels of F, all other
  factors equal). Overall = mean over all pairs differing in exactly one factor. Also reported: `top1_rate` = fraction of those pairs whose
  best optimizer differs. Cell pairs differing in >=2 factors are never used. Pairs with a missing optimizer in either cell are dropped.
* CI: percentile bootstrap over seeds (same resampled seeds for all optimizers/cells; pairing preserved), default 1000 resamples.
* `noise_floor_flip_rate`: mean Kendall distance between two disjoint random seed-halves in the same cell; null (no true differences)
  gives ~0.5 for K>=3. A rank-flip rate that is not clearly above the floor (floor uses half the seeds) is seed noise, not protocol sensitivity.
* Failure modes: depends on the seed-mean score so few seeds inflate flips; gaps below seed noise count as flips (hence the floor);
  weights all level pairs equally (a factor with many levels contributes many pairs); needs a FULL factorial of cells to be meaningful;
  sparse grids give few pairs; correlated with number of optimizers (K=2 -> d in {0,0.5,1}).
* Tests: `test_rank_flip_planted_full_reversal` (planted rate 0.3 recovered exactly for factor F, 21/90 for G, CI covers),
  `..adjacent_swap_and_zero` (1/3 distance per flip -> 0.5/3; planted 0 -> 0 with CI [0,0]), `..ci_covers_truth_under_noise` (30 noisy simulations),
  `..pairs_differ_in_exactly_one_factor`, `test_noise_floor_null_and_signal`, `test_kendall_distance`.

## (e) Default-hyperparameter regret  -- `regret.default_regret[_summary]`
* For ONE (optimizer, cell) with candidate matrix L[h,s]: regret = mean_s L[default,s] - mean_s L[h*,s], h* = argmin_h mean_s L[h,s]
  (default is a candidate, so regret>=0). Default = `LIBRARY_DEFAULTS[name]` (the published/library lr, wd, betas).
* Normalisers: `abs` (nats); `rel` = regret / L_tuned; `progress` = regret / (L_init - L_tuned) = fraction of achievable loss reduction forfeited
  (preferred for cross-scale comparison; needs init loss).
* `holdout=True`: choose h* on the first half of seeds, evaluate default and h* on the second half; removes winner's-curse optimism
  (the in-sample minimum over H noisy candidates is biased low, so in-sample regret is biased UP) but can be slightly negative and needs >=2 seeds (>=4 advised).
* CI: bootstrap over seeds, re-doing selection each resample.
* Failure modes: default must be inside the grid (else it is not a candidate and the caller must add it); grid resolution caps how
  "tuned" the tuned run is; diverged default gets init loss (huge regret by design); a default tuned for different scale/batch is not "the" default.
* Tests: `test_default_regret_planted_normalizers` (quadratic-in-log-lr bowl, analytic regret in all three normalisers),
  `test_default_regret_holdout_removes_selection_bias` (identical candidates: in-sample regret >0.03, holdout ~0), `..summary_ci`.

## (f) Tuning-budget regret curve  -- `regret.tuning_budget_regret`
* For k=1..H: random order of the H candidates (n_perm orderings), best of first k by selection loss, evaluation loss of that candidate minus
  min_h evaluation loss (grid oracle); mean (and 2.5/97.5% quantiles over orderings) over orderings = expected regret of random search with k trials.
* holdout option as in (e). Band = variability over orderings, NOT a CI for the truth.
* Failure modes: oracle is the best of the finite grid; random search without replacement from a fixed grid (not a continuous space);
  with noise and holdout the curve plateaus >0 (selection noise) - expected and documented.
* Tests: `test_tuning_budget_regret_matches_closed_form` (noise-free ranks: E[regret(k)] = delta*((N+1)/(k+1)-1), checked within 0.004 for N=50),
  `..holdout_noise_gives_positive_floor`.

## (g) Seed noise and power  -- `seed_noise`, `power_paired_t`, `seeds_needed[_from_pilot]`
* Seed noise = pooled within-config SD sqrt(sum (n_g-1)s_g^2 / sum(n_g-1)) with chi-square CI. Assumes homoscedastic configs (check `per_group_sd`).
* Power: exact two-sided paired t-test power via noncentral t with n=#seeds, delta = true mean paired loss gap, sd_diff = SD of paired differences;
  `seeds_needed` = smallest n with power>=0.8. `seeds_needed_from_pilot` takes pilot diffs; `sd_conf=0.8` uses the upper chi-square bound of the pilot SD
  (pilot SD from 3 seeds has ~+-50% relative error, so the plain plug-in is optimistic). `paired_sd_from_unpaired(sd, rho)` = sd*sqrt(2(1-rho)).
* Failure modes: assumes normal diffs; a gap at one cell/hp is not a gap elsewhere; multiple comparisons not corrected (Bonferroni: pass alpha/m).
* Tests: `test_seed_noise_recovers_planted_sd`, `test_power_known_values_and_monte_carlo` (n=10 for d=1, n=34 for d=0.5 = G*Power values; Monte-Carlo power at returned n within [0.77,0.88]).


---
## Changes after the audit (see AUDIT.md for the findings they answer)
- **Cells (M1).** `analysis/cells.py` builds explicit protocol cells from the spec (schedule, token budget, batch size, precision, model, warmup/final-lr/decay
  fractions, grad clip, eval windows, data fingerprint, tag). The report works within a cell and never pools across cells; two runs with the same
  (cell, optimizer, hp, seed) are an error.
- **Seed roles and test loss (M6).** Within a cell each optimizer's config is selected by mean val loss over the *tuning seeds* (seeds run for >= 2 candidates, or `--tune-seeds`);
  the headline loss is that config's **test** loss (`final_test_loss`) on *fresh report seeds* (`--report-seeds`). With no fresh seeds the report says IN-SAMPLE and warns.
  Diverged runs enter with the initial val loss and are counted separately.
- **Intervals (M2).** `paired_t_ci` (exact t) is printed next to the bootstrap-t; warnings for n < 5 seeds and for diverged runs; bootstrap-t drops resamples with
  se* < 1e-9 se (the old filter let 35% of n=3 intervals reach widths > 1e6 SD).
- **Rank flips (M3).** `rank_flip_null` simulates the statistic under "no protocol effect" with the same K cells, S seeds and observed optimizer gaps
  (parametric default; permutation cross-check). The rate is labelled DESCRIPTIVE; compare it with its null, never with 0.5 and never across studies.
- **Equal-time (M7).** `equal_time_endpoint_checked` flags curves cut at T while the LR is not annealed; the report then prints token budgets for schedule-fair reruns
  (`equal_time_token_budgets`; per-optimizer `budgets:` in the design). Results record `gpu_name`, `gpu_count`, `cuda_version`, `host`, `cpu`, `code_hash`.
- **Data (B1, B3).** `data_fingerprint` is a spec key (part of the run id) verified by the runner, by resume and by merge; `epochs_allowed` (default 1.0) bounds
  `token_budget / train_tokens`; the default `eval_seqs` is 512 and the linter rejects less.
