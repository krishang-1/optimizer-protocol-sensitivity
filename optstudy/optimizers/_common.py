"""Shared helpers for the optstudy_opts optimizers (non-finite gradient policy)."""
import torch


def check_finite_grads(optimizer, mode):
    """Apply the non-finite-gradient policy of `optimizer`.

    mode:
      'propagate' : do nothing (identical to torch.optim; NaN/Inf reach the weights).
      'skip'      : if ANY gradient of ANY group is non-finite, the whole step() is a no-op
                    (no state change, no step-counter increment, no weight decay). Returns False.
      'raise'     : raise FloatingPointError.
    Returns True when the step should proceed.
    """
    if mode == "propagate":
        return True
    if mode not in ("skip", "raise"):
        raise ValueError(f"nonfinite must be 'propagate', 'skip' or 'raise', got {mode!r}")
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                if mode == "raise":
                    raise FloatingPointError("non-finite gradient encountered")
                return False
    return True
