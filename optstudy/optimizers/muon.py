"""Muon (MomentUm Orthogonalized by Newton-Schulz) + auxiliary AdamW, written from scratch.

Math, for a matrix parameter W (rows=out, cols=in; ndim>2 is flattened to (shape[0], -1)):

    m_t   <- b m_{t-1} + (1-b) g_t                       (dampened EMA, b = momentum)
    u_t   <- (1-b) g_t + b m_t   if nesterov else m_t
    O_t   <- NS_k(u_t)  ~ U V^T  (polar factor of u_t, singular values pushed towards 1)
    W     <- W - lr * s(W) * O_t,       s = update-scale rule (below)

Newton-Schulz (quintic, Keller Jordan's coefficients a,b,c = 3.4445, -4.7750, 2.0315):
    X_0 = G / (||G||_F + 1e-7)           (Frobenius >= spectral norm, so sigma_max(X_0) <= 1)
    repeat k times:  A = X X^T ;  X <- a X + (b A + c A A) X
    (if rows > cols the iteration runs on G^T and the result is transposed back; cheaper Gram matrix).
Each step is the odd polynomial p(s) = a s + b s^3 + c s^5 acting on every singular value s.

Update-scale rules (`scale_rule`):
    'keller'    : s = sqrt(max(1, rows/cols))                      (Muon repo, muon.py:40)
    'moonlight' : s = 0.2 * sqrt(max(rows, cols))                  (Moonlight toy_train.py:142-148);
                  makes the update RMS ~0.2, so AdamW learning rates / weight decay can be reused.
Weight-decay placement (`wd_placement`):
    'before'        : W <- W (1 - lr wd); W <- W - lr s O          (both reference implementations)
    'after'         : W <- W - lr s O;    W <- W (1 - lr wd)
    'scaled_before' : W <- W (1 - lr s wd); W <- W - lr s O       (decay uses the shape-adjusted lr)
Newton-Schulz dtype (`ns_dtype`): 'fp32' | 'fp16' | 'bf16' | 'svd' (exact polar factor U V^T computed
in float64 from the SVD; singular values below max(s)*max(shape)*eps_f64 are treated as 0 so a zero
input gives a zero output, like NS).
`ns_normalize`: 'fp32' (norm in fp32 [fp64 for the study-only 'fp64' dtype] on the original-precision gradient, then cast; default, safe for
fp16), 'native' (cast to ns_dtype first, then norm in that dtype: this is what the reference does with
bf16), 'none' (no pre-normalisation; only for the precision study).

Routing is EXPLICIT: Muon(muon_params, adamw_params, ...). Muon params must have ndim >= 2. Each list
may contain tensors or param-group dicts (with per-group overrides of lr, momentum, weight_decay...).
Use `split_params(model)` for a conventional split (hidden >=2D weights -> Muon; embeddings, output
head, biases, norms -> AdamW).

Defaults (rule dependent; None means "take the rule's default"):
                          keller        moonlight
    lr                    0.02          1e-3
    weight_decay          0.0           0.1
    momentum              0.95 (both), nesterov=True, ns_steps=5, ns_dtype='bf16', wd_placement='before'
    adamw_lr              3e-4          = lr
    adamw_betas           (0.9, 0.95)   (0.9, 0.95)
    adamw_eps             1e-10         1e-8
    adamw_weight_decay    0.0           = weight_decay
(sources: Muon/muon.py:171-180, Moonlight toy_train.py:106-117; see DEFAULTS.md). The aux AdamW uses
adamw.adamw_update_ with eps added after bias correction ('after_bc'; Keller's convention; torch's too).

Deviations from the references: params with grad None are skipped (Keller's class treats them as zero
grad and still steps); p.grad is never mutated; ndim>2 params are flattened (reference: only exactly 4D;
3D would be batched NS); nonfinite policy 'propagate' | 'skip' | 'raise' (reference: none).
"""
import math
import torch
from torch.optim import Optimizer
from ._common import check_finite_grads
from .adamw import adamw_update_

NS_COEFFS = (3.4445, -4.7750, 2.0315)
_DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
       "fp64": torch.float64}   # fp64 is only for the precision study (arithmetic-error baseline)


@torch.no_grad()
def polar_exact(G):
    """Exact polar factor U V^T (float64 SVD), returned in G's dtype. Rank-deficient directions -> 0."""
    X = G.to(torch.float64)
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    tol = (S.max(dim=-1, keepdim=True).values * max(X.shape[-2:]) * torch.finfo(torch.float64).eps)
    keep = (S > tol).to(torch.float64)
    return ((U * keep.unsqueeze(-2)) @ Vh).to(G.dtype)


@torch.no_grad()
def newton_schulz(G, steps=5, dtype="bf16", coeffs=NS_COEFFS, normalize="fp32", eps=1e-7):
    """Approximate orthogonalisation (polar factor) of G (..., rows, cols). Output dtype == G.dtype."""
    if G.ndim < 2:
        raise ValueError("newton_schulz needs ndim >= 2")
    if dtype == "svd":
        return polar_exact(G)
    dt = _DT[dtype]
    a, b, c = coeffs
    transposed = G.size(-2) > G.size(-1)
    if normalize == "fp32":
        X = G.to(torch.float64 if dtype == "fp64" else torch.float32)
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
        X = X.to(dt)
    elif normalize == "native":
        X = G.to(dt)
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    elif normalize == "none":
        X = G.to(dt)
    else:
        raise ValueError(f"normalize {normalize!r}")
    if transposed:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A          # parsed (c*A) @ A, same operation order as the reference
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


def split_params(model, adamw_name_patterns=("embed", "lm_head", "wte", "wpe", "head")):
    """Conventional routing. Returns (muon_params, adamw_params), each deduplicated by identity (tied
    weights appear once). Muon: ndim >= 2 and name matches none of the patterns. Everything else AdamW."""
    muon, adam, seen = [], [], set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and not any(pat in name for pat in adamw_name_patterns):
            muon.append(p)
        else:
            adam.append(p)
    return muon, adam


def _as_group(x):
    if isinstance(x, dict):
        g = dict(x)
        g["params"] = list(g["params"]) if not isinstance(g["params"], torch.Tensor) else [g["params"]]
        return g
    if isinstance(x, torch.Tensor):
        return {"params": [x]}
    return {"params": list(x)}


class Muon(Optimizer):
    def __init__(self, muon_params, adamw_params=(), lr=None, weight_decay=None, momentum=0.95,
                 nesterov=True, ns_steps=5, ns_dtype="bf16", ns_normalize="fp32",
                 scale_rule="keller", wd_placement="before", adamw_lr=None, adamw_betas=(0.9, 0.95),
                 adamw_eps=None, adamw_weight_decay=None, adamw_eps_mode="after_bc",
                 nonfinite="propagate"):
        if scale_rule not in ("keller", "moonlight"):
            raise ValueError("scale_rule must be 'keller' or 'moonlight'")
        if wd_placement not in ("before", "after", "scaled_before"):
            raise ValueError("wd_placement must be 'before', 'after' or 'scaled_before'")
        if ns_dtype not in ("fp32", "fp16", "bf16", "svd"):
            raise ValueError("ns_dtype must be fp32|fp16|bf16|svd")
        k = scale_rule == "keller"
        lr = (0.02 if k else 1e-3) if lr is None else lr
        weight_decay = (0.0 if k else 0.1) if weight_decay is None else weight_decay
        adamw_lr = (3e-4 if k else lr) if adamw_lr is None else adamw_lr
        adamw_eps = (1e-10 if k else 1e-8) if adamw_eps is None else adamw_eps
        adamw_weight_decay = (0.0 if k else weight_decay) if adamw_weight_decay is None else adamw_weight_decay
        groups = []
        for g in (_as_group(x) for x in ([muon_params] if isinstance(muon_params, dict) else
                                         muon_params if _is_group_list(muon_params) else [muon_params])):
            for p in g["params"]:
                if p.ndim < 2:
                    raise ValueError(f"Muon parameter must have ndim >= 2, got shape {tuple(p.shape)}; "
                                     "route 1D parameters to adamw_params")
            g.setdefault("use_muon", True)
            g.setdefault("lr", lr); g.setdefault("weight_decay", weight_decay)
            g.setdefault("momentum", momentum)
            groups.append(g)
        ad = [adamw_params] if isinstance(adamw_params, dict) else \
            adamw_params if _is_group_list(adamw_params) else [adamw_params]
        for g in (_as_group(x) for x in ad):
            if not g["params"]:
                continue
            g["use_muon"] = False
            g.setdefault("lr", adamw_lr); g.setdefault("betas", tuple(adamw_betas))
            g.setdefault("eps", adamw_eps); g.setdefault("weight_decay", adamw_weight_decay)
            groups.append(g)
        defaults = dict(nesterov=nesterov, ns_steps=ns_steps, ns_dtype=ns_dtype,
                        ns_normalize=ns_normalize, scale_rule=scale_rule, wd_placement=wd_placement,
                        eps_mode=adamw_eps_mode, use_muon=True)
        super().__init__(groups, defaults)
        self.nonfinite = nonfinite

    @staticmethod
    def update_scale(shape2d, rule):
        rows, cols = shape2d
        if rule == "keller":
            return math.sqrt(max(1.0, rows / cols))
        return 0.2 * math.sqrt(max(rows, cols))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not check_finite_grads(self, self.nonfinite):
            return loss
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            if group["use_muon"]:
                beta = group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if not st:
                        st["momentum_buffer"] = torch.zeros_like(p)
                    m = st["momentum_buffer"]
                    g = p.grad
                    m.lerp_(g, 1.0 - beta)
                    u = g.lerp(m, beta) if group["nesterov"] else m   # out-of-place: p.grad untouched
                    u2 = u.reshape(u.shape[0], -1)
                    o = newton_schulz(u2, group["ns_steps"], group["ns_dtype"],
                                      normalize=group["ns_normalize"])
                    s = self.update_scale(u2.shape, group["scale_rule"])
                    place = group["wd_placement"]
                    if place == "before":
                        p.mul_(1.0 - lr * wd)
                    elif place == "scaled_before":
                        p.mul_(1.0 - lr * s * wd)
                    p.add_(o.reshape(p.shape).to(p.dtype), alpha=-lr * s)
                    if place == "after":
                        p.mul_(1.0 - lr * wd)
            else:
                b1, b2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if not st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    adamw_update_(p, p.grad, st["exp_avg"], st["exp_avg_sq"], st["step"], lr, b1, b2,
                                  group["eps"], wd, group["eps_mode"])
        return loss


def _is_group_list(x):
    """True if x is a list/tuple whose items are dicts or lists (a list of groups), not a flat param list."""
    return isinstance(x, (list, tuple)) and len(x) > 0 and all(isinstance(i, (dict, list, tuple)) for i in x)
