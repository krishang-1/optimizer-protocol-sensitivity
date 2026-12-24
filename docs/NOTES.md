# Reference-code notes (summary)

These are condensed notes from reading the reference implementations that `optstudy`'s from-scratch optimizers were checked
against. The full line-by-line notes (with `file:line` references) lived in a private `refs/NOTES.md`; the reference repositories
are not redistributed here. Pinned commits that were read: SOAP `a1e5535`, Muon `f98f1ca`, Moonlight `c2ad5b2`,
schedule_free `70785b5` (HEAD at the time, 2026-07-28); `pip schedulefree==1.4.1` was also used (it lacks `inner_momentum`).
The independent audit (`docs/AUDIT.md`, finding m9) spot-checked these notes against the sources and found them accurate, with one
wording slip (see Schedule-Free 3).

## SOAP (nikhilvyas/SOAP, `soap.py`)
- Defaults: lr 3e-3, betas (0.95, 0.95), shampoo_beta -1 (= use betas[1]), eps 1e-8, weight_decay 0.01, precondition_frequency 10,
  max_precond_dim 10000, merge_dims False, precondition_1d False.
- **The first call to `step()` for a parameter only seeds the Kronecker factors and eigenbasis: no parameter update, no weight decay,
  step counter not incremented** (updates = calls - 1). The harness keeps this by default; `textbook=True` is the alternative reading.
- The preconditioner uses the stale-by-one factors (updated after the parameter step); the eigenbasis is refreshed at the end of the call
  where `step % frequency == 0` (first at the 11th call) by ONE power iteration + QR; the second moment is permuted (not rotated) into the new
  ordering; the first moment is rotated back and forth explicitly.
- Weight decay is decoupled and applied after the update with the raw lr; bias correction is the torch-style folded form; no bias correction on the factors.
- Dimensions larger than `max_precond_dim` are left unrotated per axis (so embeddings are one-sided); 1-D parameters are plain Adam by default.
- In this harness embeddings, the head and norm gains are routed to AdamW at `aux_lr` for every optimizer (a documented deviation from the SOAP repo).

## Muon (KellerJordan/Muon, `muon.py`)
- Newton-Schulz with coefficients (3.4445, -4.7750, 2.0315), 5 steps, computed in bf16, normalised by the Frobenius norm + 1e-7; the output singular
  values land roughly in [0.5, 1.5] (not an exact orthogonalisation).
- Momentum is a dampened EMA (`lerp`), Nesterov form `lerp(g, m, beta)`; the reference mutates `p.grad` in place.
- Update scale `sqrt(max(1, rows/cols))`; decoupled weight decay `p *= 1 - lr*wd` applied BEFORE the update.
- The aux AdamW branch uses eps 1e-10 added after bias correction, betas (0.9, 0.95). Routing is manual in the reference (hidden matrices to Muon;
  embedding, head, gains to Adam at lr 3e-4). The harness default `ns_normalize='fp32'` is not the reference's bf16 normalisation (audit M8: inside bf16 noise).

## Moonlight (MoonshotAI/Moonlight, `examples/toy_train.py`)
- Same Newton-Schulz; undampened momentum buffer (same direction after normalisation); update scale `0.2 * sqrt(max(A, B))` (RMS matching to AdamW),
  applied to the update only; weight decay uses the raw lr; defaults lr 1e-3, wd 0.1; AdamW fallback uses torch-style eps placement.
  Reachable here through `scale_rule='moonlight'` with explicit lr/wd/aux_lr; it is not a second library default.

## Schedule-Free AdamW (facebookresearch/schedule_free, `adamw_schedulefree.py`)
1. `beta1` is the interpolation weight between the averaged iterate x and z, not a gradient EMA; plain Adam has no first moment (HEAD only: `inner_momentum`).
2. Bias correction 2 is applied in the denominator in the main class (folded into the lr in the `Paper` variant, which changes `lr_max` weighting).
3. Weight decay is added into the normalised gradient at y (scaled by lr and warmup); the `Reference` class decays z with `lr*decay*y` by default
   (numerically equivalent to the fast class, verified to ~5e-7).
4. Averaging weight `c = (k+1)^r * lr_max^p / sum`; with r=0 and a constant lr this is the uniform average `1/(k+1)`.
5. Parameters hold y in train mode and x in eval mode; evaluating or checkpointing in the wrong mode gives wrong weights; `x` is never stored.
6. `k` increments even when no gradient is present; the per-group `train_mode` flag is checkpointed.
The harness runs Schedule-Free with its own recipe (constant lr + warmup) and keeps fp32 master weights only (audit m5: bf16/fp16 *parameters* are not supported).

## Surprises worth remembering
SOAP: first call is a no-op; refresh is one power-iteration step with a permuted second moment. Muon: dampened EMA momentum, in-place gradient mutation in the
reference, bf16 NS. Moonlight: lr and weight decay scale differently. Schedule-Free: `beta1` is not momentum; eval needs the averaged iterate.
