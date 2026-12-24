"""Registry builders: adamw, adamw_torch, sgdm, muon, soap, sf_adamw.   Contract: see README.md.

Routing (`route_params`): hidden 2D matrices -> "matrix" group (lr, wd); embedding / head / RMSNorm gains -> "aux"
group (aux_lr, aux_wd), updated with AdamW semantics (for Muon through Muon's own aux-AdamW branch, for SOAP/AdamW
through `adamw.AdamW`, for Schedule-Free through the same Schedule-Free optimizer, see below).
The from-scratch classes are vendored byte-for-byte from /home/claude/work/optstudy_opts (see VENDORED.md).
"""
from __future__ import annotations
import torch
from . import register, route_params, OptimizerHandle
from .adamw import AdamW as _AdamW
from .muon import Muon as _Muon
from .soap import SOAP as _SOAP
from .schedulefree import ScheduleFreeAdamW as _SF


def _hp(hp, key, default):
    v = hp.get(key)
    return default if v is None else v


def _aux_lr(hp):
    v = hp.get("aux_lr")
    return hp["lr"] if v is None else v


def _aux_adamw_group(aux, hp, base_betas, base_eps):
    return dict(params=aux, name="aux", lr=_aux_lr(hp), weight_decay=_hp(hp, "aux_wd", 0.0),
                betas=tuple(_hp(hp, "aux_betas", base_betas)), eps=_hp(hp, "aux_eps", base_eps))


# ----------------------------------------------------------------------------------------------- AdamW
@register("adamw", defaults=dict(lr=1e-3, wd=0.01, betas=(0.9, 0.999), eps=1e-8, aux_lr=None, aux_wd=0.0,
                                 eps_mode="after_bc"),
          extra_keys=("eps_mode",))   # [torch] torch.optim.AdamW defaults (DEFAULTS.md)
def _build_adamw(model, hp):
    """From-scratch decoupled AdamW (matches torch.optim.AdamW numerically; tested).  eps_mode 'folded' = Moonlight."""
    matrix, aux, names = route_params(model, hp)
    betas = tuple(_hp(hp, "betas", (0.9, 0.999))); eps = _hp(hp, "eps", 1e-8); em = _hp(hp, "eps_mode", "after_bc")
    groups = [dict(params=matrix, name="matrix", lr=hp["lr"], weight_decay=_hp(hp, "wd", 0.0), betas=betas, eps=eps)]
    if aux:
        groups.append(_aux_adamw_group(aux, hp, betas, eps))
    return OptimizerHandle([_AdamW(groups, lr=hp["lr"], eps_mode=em)], hp, names)


@register("adamw_torch", defaults=dict(lr=1e-3, wd=0.01, betas=(0.9, 0.999), eps=1e-8, aux_lr=None, aux_wd=0.0))
def _build_adamw_torch(model, hp):
    """Timing control: torch.optim.AdamW (foreach implementation).  Same maths as 'adamw'; use it to check that
    the from-scratch (per-tensor python loop) AdamW is not what makes optimizer-step shares look different on a GPU."""
    matrix, aux, names = route_params(model, hp)
    betas = tuple(_hp(hp, "betas", (0.9, 0.999))); eps = _hp(hp, "eps", 1e-8)
    groups = [dict(params=matrix, name="matrix", lr=hp["lr"], weight_decay=_hp(hp, "wd", 0.0), betas=betas, eps=eps)]
    if aux:
        groups.append(_aux_adamw_group(aux, hp, betas, eps))
    return OptimizerHandle([torch.optim.AdamW(groups, lr=hp["lr"])], hp, names)


# ------------------------------------------------------------------------------------------------ SGD-M
@register("sgdm", defaults=dict(lr=1e-2, wd=0.0, betas=(0.9, 0.999), momentum=0.9, nesterov=False, aux_lr=None),
          extra_keys=("momentum", "nesterov"))
def _build_sgdm(model, hp):
    """Baseline: SGD-momentum on the matrix group (coupled L2 wd), AdamW on the aux group."""
    matrix, aux, names = route_params(model, hp)
    opts = [torch.optim.SGD([dict(params=matrix, name="matrix")], lr=hp["lr"],
                            momentum=hp.get("momentum", 0.9), nesterov=hp.get("nesterov", False),
                            weight_decay=hp.get("wd", 0.0))]
    if aux:
        b = _hp(hp, "aux_betas", _hp(hp, "betas", (0.9, 0.999)))
        opts.append(torch.optim.AdamW([_aux_adamw_group(aux, hp, b, _hp(hp, "eps", 1e-8))], lr=_aux_lr(hp)))
    return OptimizerHandle(opts, hp, names)


# -------------------------------------------------------------------------------------------------- Muon
@register("muon", defaults=dict(lr=0.02, wd=0.0, betas=(0.9, 0.95), aux_lr=3e-4, aux_wd=0.0, aux_eps=1e-10,
                                momentum=0.95, nesterov=True, ns_steps=5, ns_dtype="bf16", ns_normalize="fp32",
                                scale_rule="keller", wd_placement="before"),
          extra_keys=("momentum", "nesterov", "ns_steps", "ns_dtype", "ns_normalize", "scale_rule", "wd_placement"))
def _build_muon(model, hp):
    """Muon on hidden 2D matrices (lr, wd), AdamW branch of the same optimizer on the aux group (aux_lr, aux_wd, betas).

    LIBRARY_DEFAULTS = [Keller] muon.py (scale_rule='keller'); Moonlight's constants (lr 1e-3, wd 0.1, aux_lr = lr) are
    reachable via scale_rule='moonlight' + explicit lr/wd/aux_lr but are NOT a second library default.
    `betas` / `eps` (if given) are the AUX AdamW's; Muon itself has only `momentum`.
    aux_lr=None is REJECTED for scale_rule='keller': the library's aux lr (3e-4) is 70x smaller than its Muon lr
    (0.02), so "None -> same as lr" (the README rule for AdamW-like optimizers) would silently put 0.02 on embeddings.
    wd placement ('before'|'after'|'scaled_before') applies to the matrix group only; the aux group is plain AdamW
    (decoupled decay before the update, aux_wd default 0).
    """
    matrix, aux, names = route_params(model, hp)
    rule = _hp(hp, "scale_rule", "keller")
    if hp.get("aux_lr") is None and rule == "keller":
        raise ValueError("muon with scale_rule='keller' needs an explicit aux_lr (library default 3e-4); "
                         "aux_lr=None would silently reuse the Muon lr")
    betas = tuple(_hp(hp, "aux_betas", _hp(hp, "betas", (0.9, 0.95))))
    aux_eps = _hp(hp, "aux_eps", _hp(hp, "eps", 1e-10 if rule == "keller" else 1e-8))
    mg = dict(params=matrix, name="matrix", lr=hp["lr"], weight_decay=_hp(hp, "wd", 0.0))
    groups_aux = [_aux_adamw_group(aux, hp, betas, aux_eps)] if aux else []
    opt = _Muon([mg], groups_aux, momentum=_hp(hp, "momentum", 0.95), nesterov=_hp(hp, "nesterov", True),
                ns_steps=_hp(hp, "ns_steps", 5), ns_dtype=_hp(hp, "ns_dtype", "bf16"),
                ns_normalize=_hp(hp, "ns_normalize", "fp32"), scale_rule=rule,
                wd_placement=_hp(hp, "wd_placement", "before"), adamw_betas=betas, adamw_eps=aux_eps)
    return OptimizerHandle([opt], hp, names)


# -------------------------------------------------------------------------------------------------- SOAP
@register("soap", defaults=dict(lr=3e-3, wd=0.01, betas=(0.95, 0.95), eps=1e-8, aux_lr=None, aux_wd=0.0,
                                shampoo_beta=-1, precondition_frequency=10, max_precond_dim=10000,
                                precondition_1d=False, normalize_grads=False, correct_bias=True, textbook=False,
                                skip_first=None, permute_v=None, wd_after=None, eps_folded=None),
          extra_keys=("shampoo_beta", "precondition_frequency", "max_precond_dim", "precondition_1d",
                      "normalize_grads", "correct_bias", "textbook", "skip_first", "permute_v", "wd_after",
                      "eps_folded"))
def _build_soap(model, hp):
    """SOAP on hidden 2D matrices; embeddings/head/gains go to AdamW at aux_lr (the SOAP repo would precondition the
    embedding too; this harness routes it like every other optimizer, a documented deviation).  Default = reference
    semantics of soap.py @a1e5535; `textbook=True` = paper Algorithm 3 reading (see soap.py docstring).
    `betas` (b1, b2) are SOAP's; the aux AdamW uses aux_betas or the same betas.  skip_first/permute_v/wd_after/
    eps_folded = None -> follow `textbook`."""
    matrix, aux, names = route_params(model, hp)
    betas = tuple(_hp(hp, "betas", (0.95, 0.95))); eps = _hp(hp, "eps", 1e-8)
    soap = _SOAP([dict(params=matrix, name="matrix")], lr=hp["lr"], betas=betas,
                 shampoo_beta=_hp(hp, "shampoo_beta", -1), eps=eps, weight_decay=_hp(hp, "wd", 0.0),
                 precondition_frequency=_hp(hp, "precondition_frequency", 10),
                 max_precond_dim=_hp(hp, "max_precond_dim", 10000), precondition_1d=_hp(hp, "precondition_1d", False),
                 normalize_grads=_hp(hp, "normalize_grads", False), correct_bias=_hp(hp, "correct_bias", True),
                 textbook=_hp(hp, "textbook", False), skip_first=hp.get("skip_first"),
                 permute_v=hp.get("permute_v"), wd_after=hp.get("wd_after"), eps_folded=hp.get("eps_folded"))
    opts = [soap]
    if aux:
        opts.append(_AdamW([_aux_adamw_group(aux, hp, betas, eps)], lr=_aux_lr(hp)))
    return OptimizerHandle(opts, hp, names)


# ------------------------------------------------------------------------------------- Schedule-Free AdamW
@register("sf_adamw", defaults=dict(lr=0.0025, wd=0.0, betas=(0.9, 0.999), eps=1e-8, aux_lr=None, aux_wd=0.0,
                                    r=0.0, weight_lr_power=2.0),
          extra_keys=("r", "weight_lr_power"),
          hints={"warmup_steps": "warmup is owned by the runner (spec warmup_frac, schedule='constant'); an internal "
                                 "Schedule-Free warmup on top would warm up twice"})
def _build_sf_adamw(model, hp):
    """Schedule-Free AdamW on BOTH groups (z/x/y averaging must cover every parameter, otherwise eval would mix an
    averaged matrix with a non-averaged embedding); the aux group differs only by aux_lr/aux_wd/aux_betas.

    LR SCHEDULE INTERACTION.  The optimizer reads group['lr'] at every step; the runner sets group['lr'] =
    base_lr * f(step).  Internally SF warmup is sched=(k+1)/warmup_steps, i.e. exactly the runner's warmup factor
    (step+1)/w, so we keep warmup_steps=0 and let the runner warm up: schedule='constant' + warmup_frac>0 IS the
    Schedule-Free recipe (tested to be bit-identical to the optimizer's own warmup_steps=w).  SF tracks
    lr_max = max_k lr_k and uses averaging weight c_k = (k+1)^r lr_max^p / sum; under a decaying schedule (cosine/wsd)
    lr_max stays at the peak, so c_k = 1/(k+1) (uniform average of z, with r=0) is UNCHANGED by the decay while the z
    steps shrink: allowed as a protocol factor, but it is no longer 'schedule-free' and the average of late, small-lr
    iterates is what is evaluated.  eval_mode() puts parameters at the averaged iterate x (needs beta1 > 0), train_mode()
    back at y; state_dict() asserts train mode.
    """
    matrix, aux, names = route_params(model, hp)
    betas = tuple(_hp(hp, "betas", (0.9, 0.999)))
    if not betas[0] > 0:
        raise ValueError("sf_adamw needs betas[0] > 0 (the averaged iterate is recovered by dividing by beta1)")
    eps = _hp(hp, "eps", 1e-8)
    groups = [dict(params=matrix, name="matrix", lr=hp["lr"], weight_decay=_hp(hp, "wd", 0.0), betas=betas, eps=eps)]
    if aux:
        g = _aux_adamw_group(aux, hp, betas, eps)
        if not g["betas"][0] > 0:
            raise ValueError("sf_adamw needs aux_betas[0] > 0")
        groups.append(g)
    opt = _SF(groups, lr=hp["lr"], betas=betas, eps=eps, warmup_steps=0, r=_hp(hp, "r", 0.0),
              weight_lr_power=_hp(hp, "weight_lr_power", 2.0))
    h = OptimizerHandle([opt], hp, names, uses_averaged_eval=True)
    h.train_mode()
    return h
