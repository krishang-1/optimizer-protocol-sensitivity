"""Schedule-Free AdamW (Defazio et al. 2024), written from scratch to the reference semantics of
facebookresearch/schedule_free AdamWScheduleFree @70785b5 (v1.4+ behaviour, not the 'Paper' variant).

Three sequences: z (base iterate, Adam-style steps), x (running average = evaluation point) and
y = beta1 x + (1-beta1) z (gradient point). The parameter tensor p holds y in train mode and x in eval
mode; x is never stored. With k = number of steps taken so far (0-based), at each step:

    sched  = (k+1)/warmup_steps if k < warmup_steps else 1
    lr_k   = lr * sched                       lr_max = max(lr_max, lr_k)      (init -1)
    w_k    = (k+1)^r * lr_max^weight_lr_power ; weight_sum += w_k ; c = w_k / weight_sum
    v      <- b2 v + (1-b2) g^2 ;  gn = g / (sqrt(v / (1-b2^(k+1))) + eps)   # bc2 in the DENOMINATOR
    gn     <- gn + weight_decay * y                                          # decay measured at y
    x      <- (1-c) x + c z_new        z_new = z - lr_k gn
    y      <- b1 x + (1-b1) z_new      (implemented without x: y <- lerp(y, z_old, c) + lr_k (b1 (1-c) - 1) gn)
    z      <- z_new
With r=0 and constant lr: c = 1/(k+1), x is the uniform average of the z iterates.
train(): p <- lerp(p, z, 1-beta1)   (x -> y);  eval(): p <- lerp(p, z, 1-1/beta1)  (y -> x). Idempotent
via the per-group `train_mode` flag (starts False; call train() before step()). No-ops until z exists.

Defaults (adamw_schedulefree.py:56-67): lr=0.0025, betas=(0.9, 0.999), eps=1e-8, weight_decay=0,
warmup_steps=0, r=0.0, weight_lr_power=2.0. beta1 here is the interpolation weight, not a gradient EMA;
there is no first moment (reference HEAD's `inner_momentum` is NOT implemented). eval() needs beta1>0.

Checkpointing: k, weight_sum, lr_max, train_mode live in param_groups, so they are inside
optimizer.state_dict(); z and exp_avg_sq inside 'state'. The model weights must be saved in the SAME
mode as the optimizer flag (the flag is saved/restored with them). Recommended: opt.eval() ->
save model+optimizer -> opt.train() ; after loading call opt.train() if the flag says eval (done
automatically here only through the explicit train() call, never implicitly).
Params with grad None are skipped (k still increments, as in the reference). nonfinite policy as in
the other optimizers ('skip' leaves k, weight_sum and lr_max untouched).
"""
import torch
from torch.optim import Optimizer
from ._common import check_finite_grads


class ScheduleFreeAdamW(Optimizer):
    def __init__(self, params, lr=0.0025, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 warmup_steps=0, r=0.0, weight_lr_power=2.0, nonfinite="propagate"):
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError("betas must be in [0,1)")
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                        warmup_steps=warmup_steps, r=r, weight_lr_power=weight_lr_power,
                        k=0, weight_sum=0.0, lr_max=-1.0, scheduled_lr=0.0, train_mode=False)
        super().__init__(params, defaults)
        self.nonfinite = nonfinite

    @torch.no_grad()
    def eval(self):
        """p: y -> x."""
        for group in self.param_groups:
            b1 = group["betas"][0]
            if group["train_mode"]:
                if b1 <= 0:
                    raise ValueError("eval() needs beta1 > 0 (x = (y - (1-b1) z)/b1)")
                for p in group["params"]:
                    if "z" in self.state[p]:
                        p.lerp_(self.state[p]["z"].to(p.device), 1.0 - 1.0 / b1)
                group["train_mode"] = False

    @torch.no_grad()
    def train(self):
        """p: x -> y."""
        for group in self.param_groups:
            b1 = group["betas"][0]
            if not group["train_mode"]:
                for p in group["params"]:
                    if "z" in self.state[p]:
                        p.lerp_(self.state[p]["z"].to(p.device), 1.0 - b1)
                group["train_mode"] = True

    @torch.no_grad()
    def step(self, closure=None):
        if not all(g["train_mode"] for g in self.param_groups):
            raise RuntimeError("ScheduleFreeAdamW.step() called in eval mode; call optimizer.train() first")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not check_finite_grads(self, self.nonfinite):
            return loss
        for group in self.param_groups:
            k = group["k"]
            b1, b2 = group["betas"]
            warm = group["warmup_steps"]
            sched = (k + 1) / warm if k < warm else 1.0
            bc2 = 1.0 - b2 ** (k + 1)
            lr = group["lr"] * sched
            group["scheduled_lr"] = lr
            group["lr_max"] = lr_max = max(lr, group["lr_max"])
            weight = ((k + 1) ** group["r"]) * (lr_max ** group["weight_lr_power"])
            group["weight_sum"] = weight_sum = group["weight_sum"] + weight
            c = weight / weight_sum if weight_sum != 0 else 0.0
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "z" not in st:
                    st["z"] = p.detach().clone()
                    st["exp_avg_sq"] = torch.zeros_like(p)
                z, v = st["z"], st["exp_avg_sq"]
                g = p.grad
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                gn = g / (v / bc2).sqrt().add_(group["eps"])      # new tensor: p.grad is not mutated
                if group["weight_decay"] != 0:
                    gn.add_(p, alpha=group["weight_decay"])        # p holds y
                p.lerp_(z, c)                                       # uses the OLD z
                p.add_(gn, alpha=lr * (b1 * (1.0 - c) - 1.0))
                z.sub_(gn, alpha=lr)
            group["k"] = k + 1
        return loss
