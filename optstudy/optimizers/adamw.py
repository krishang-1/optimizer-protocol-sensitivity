"""AdamW with decoupled weight decay, written from scratch.

Algorithm (Loshchilov & Hutter 2019, with torch.optim.AdamW's conventions), step t = 1, 2, ...:

    p      <- p * (1 - lr * wd)                      # decoupled decay, uses the RAW lr, BEFORE the update
    m_t    <- b1 m_{t-1} + (1-b1) g_t
    v_t    <- b2 v_{t-1} + (1-b2) g_t^2
    mhat   <- m_t / (1 - b1^t)
    vhat   <- v_t / (1 - b2^t)
    p      <- p - lr * mhat / (sqrt(vhat) + eps)     # eps added AFTER bias correction

Defaults (identical to torch.optim.AdamW): lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2.
Extra argument: nonfinite in {'propagate' (default, = torch), 'skip', 'raise'}.
Parameters whose .grad is None are skipped completely (no state, no decay), like torch.

`eps_mode='folded'` reproduces the Moonlight toy_train.py AdamW fallback, where eps is added to the
UNcorrected sqrt(v_t):  update = mhat * sqrt(bc2) / (sqrt(v_t) + eps)   (i.e. effective eps/sqrt(bc2)).
Not supported: amsgrad, maximize, foreach/fused, complex params, sparse grads.
"""
import math
import torch
from torch.optim import Optimizer
from ._common import check_finite_grads


@torch.no_grad()
def adamw_update_(p, grad, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay,
                  eps_mode="after_bc"):
    """In-place AdamW update of one tensor. `step` is the 1-based count INCLUDING this update.
    Shared with Muon's auxiliary AdamW group."""
    if weight_decay != 0.0:
        p.mul_(1.0 - lr * weight_decay)
    exp_avg.lerp_(grad, 1.0 - beta1)                       # m = b1 m + (1-b1) g
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)  # v = b2 v + (1-b2) g^2
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    if eps_mode == "after_bc":
        denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
        p.addcdiv_(exp_avg, denom, value=-lr / bc1)
    elif eps_mode == "folded":
        denom = exp_avg_sq.sqrt().add_(eps)
        p.addcdiv_(exp_avg, denom, value=-lr * math.sqrt(bc2) / bc1)
    else:
        raise ValueError(f"eps_mode {eps_mode!r}")


class AdamW(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2,
                 eps_mode="after_bc", nonfinite="propagate"):
        if lr < 0 or eps < 0 or weight_decay < 0:
            raise ValueError("lr, eps and weight_decay must be >= 0")
        if not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError("betas must be in [0, 1)")
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                        eps_mode=eps_mode)
        super().__init__(params, defaults)
        self.nonfinite = nonfinite

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not check_finite_grads(self, self.nonfinite):
            return loss
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                adamw_update_(p, p.grad, st["exp_avg"], st["exp_avg_sq"], st["step"], group["lr"],
                              b1, b2, group["eps"], group["weight_decay"], group["eps_mode"])
        return loss
