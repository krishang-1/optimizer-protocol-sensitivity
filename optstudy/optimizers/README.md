# Optimizer registry contract

```python
from optstudy.optimizers import build, register, route_params, OptimizerHandle, LIBRARY_DEFAULTS
handle = build("adamw", model, hp)
```

## hp dict (built by `run.py` from the run spec)
| key | meaning |
|---|---|
| `lr` | peak LR of the **matrix group** (hidden 2D matrices) |
| `wd` | weight decay of the matrix group (decoupled for AdamW; each optimizer documents its own convention) |
| `aux_lr` | peak LR of the **aux group** (embedding, head, RMSNorm gains); `None` -> same as `lr` |
| `aux_wd` | aux weight decay, default 0.0 |
| `betas`, `eps` | for the main optimizer; aux group uses `aux_betas`/`aux_eps` if given, else the same |
| `matrix_extra` | list subset of `["embed","head"]` to route to the matrix optimizer (default `[]`; error with tied embeddings) |
| anything else | optimizer specific (`momentum`, `nesterov`, ... ) arrives through the spec field `opt_extra` |

## Routing (first-class)
`route_params(model, hp) -> (matrix_params, aux_params, names)`.  Matrix group = 2D weights inside
`model.blocks` (q,k,v,o,gate,up,down; q/k/v are SEPARATE Linear layers).  Aux group = embedding, lm-head,
RMSNorm gains.  New optimizers MUST call `route_params` rather than re-deriving the split, and MUST use
the aux group with AdamW at `aux_lr` (Muon/SOAP-style matrix optimizers do not handle 1D/embedding params).

## OptimizerHandle (must implement)
`step()`, `zero_grad(set_to_none=True)`, `train_mode()`, `eval_mode()`, `state_dict()`, `load_state_dict()`,
`set_lr_factor(f)` (every group: `lr = base_lr * f`; the runner applies warmup/cosine/WSD as the factor),
`param_groups` (each group has `name` in {"matrix","aux"}, `lr`, `base_lr`).
Wrap one or several torch optimizers: `OptimizerHandle([muon_opt, aux_adamw], hp, names)`.

* Schedule-Free: pass `uses_averaged_eval=True`; the runner calls `eval_mode()` before every validation and
  `train_mode()` right after.  `state_dict()` asserts train mode (checkpoints are only taken in train mode, so
  resume is exact).  Schedule-Free has its own warmup semantics; it should still honour `base_lr`/`set_lr_factor`
  so that `schedule=constant` + `warmup_frac` works.  If it uses `lr_max`-style internals, make sure `set_lr_factor`
  keeps them consistent.
* A group's `lr` must be read by the optimizer at each `step()` (not cached at construction).
* Optimizer step must be deterministic given state (no hidden global RNG), otherwise resume tests fail.
* The runner skips `step()` entirely on fp16-overflow steps, so optimizers need not handle inf/NaN.
* Gradient clipping is done by the runner (spec `grad_clip`) before `step()`.

## Registered optimizers (`builders.py`)
Every builder validates hp keys (`validate_hp`, called by `build()` AND by `run.normalize_spec`, so a typo in `opt_extra`
fails when the manifest is read/ids are made, not hours into a sweep).  Common keys: `lr wd aux_lr betas eps aux_betas aux_eps
aux_wd matrix_extra`; everything else is optimizer specific and arrives through the spec field `opt_extra`.

| name | matrix group | aux group (embed, head, RMSNorm gains) | extra hp keys (`opt_extra`) |
|---|---|---|---|
| `adamw` | from-scratch AdamW (decoupled wd BEFORE the update, eps after bias correction; == torch.optim.AdamW, tested) | same optimizer, `aux_lr`/`aux_wd` | `eps_mode` (`after_bc`\|`folded`=Moonlight) |
| `adamw_torch` | `torch.optim.AdamW` (foreach) | same | none; timing control only |
| `sgdm` | SGD momentum, coupled L2 wd | torch AdamW | `momentum nesterov` |
| `muon` | Muon (NS orthogonalised momentum), wd per `wd_placement` | Muon's own AdamW branch (`betas`->aux betas, `aux_eps`, `aux_wd`) | `momentum nesterov ns_steps ns_dtype(fp32\|fp16\|bf16\|svd) ns_normalize scale_rule(keller\|moonlight) wd_placement(before\|after\|scaled_before)` |
| `soap` | SOAP (reference semantics; `textbook` switch) | from-scratch AdamW | `shampoo_beta precondition_frequency max_precond_dim precondition_1d normalize_grads correct_bias textbook skip_first permute_v wd_after eps_folded` |
| `sf_adamw` | Schedule-Free AdamW | SAME Schedule-Free optimizer (averaging must cover all params), `aux_lr`/`aux_wd` | `r weight_lr_power` (`warmup_steps` is rejected: the runner owns warmup) |

* **`aux_lr=None` -> same as `lr`** for every optimizer EXCEPT `muon` with `scale_rule='keller'`, where it raises (library aux lr
  is 3e-4 vs Muon lr 0.02; reusing `lr` would put 0.02 on the embeddings).  `scale_rule='moonlight'` keeps "None -> lr".
* **LR schedule.**  The runner sets `group['lr'] = base_lr * f(step)`; all optimizers read it each step.  Weight decay of
  AdamW/Muon/SOAP is scaled by that scheduled lr (as in the references).  **Schedule-Free** is meant to run with
  `schedule='constant'` + `warmup_frac>0`; the runner's warmup `(step+1)/w` equals SF's internal `(k+1)/warmup_steps`
  (bit-identical, tested), hence `warmup_steps` is not exposed.  Under `cosine`/`wsd` SF still runs (protocol factor): its
  `lr_max` stays at the peak, so the averaging weights are unchanged (uniform average, r=0) while z steps shrink.
* **`train_mode()/eval_mode()`**: only `sf_adamw` swaps parameters (eval = averaged iterate x; train = gradient point y);
  `state_dict()/load_state_dict()` require train mode; the runner evaluates inside `eval_mode()` and restores `train_mode()`.
* `load_state_dict` deep-copies its input (torch aliases same-dtype tensors; stepping would otherwise mutate the caller's dict).
* **LIBRARY_DEFAULTS** come from `optstudy_opts/DEFAULTS.md` (class defaults, [Keller] for Muon).  `analysis.load.is_library_default`
  requires lr, wd, betas, aux_lr (when pinned) and every `opt_extra` key to equal them.  Note the runner's `SPEC_DEFAULTS`
  (`wd=0.0`, `betas=[0.9,0.95]`) are NOT library defaults: a "default" run must set them explicitly.
* Vendored implementation provenance: `VENDORED.md`.

## Adding an optimizer
```python
@register("muon", defaults=dict(lr=0.02, wd=0.0, momentum=0.95, aux_lr=3e-4))  # defaults = "library defaults" for default-regret
def _build_muon(model, hp): ...
```
`LIBRARY_DEFAULTS[name]` is what the analysis calls "library-default hyperparameters"; cite the library version in a comment.
Then add a unit test: step reduces a quadratic, state_dict round-trip is exact, routing puts no 1D param in the matrix group.
