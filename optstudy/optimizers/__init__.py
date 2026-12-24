"""Optimizer registry.  See README.md in this directory for the full contract.

    handle = build(name, model, hp)      # hp: plain dict, see README
"""
from __future__ import annotations
import copy
from typing import Callable
import torch
from ..model import is_hidden_matrix

_REGISTRY: dict[str, Callable] = {}
LIBRARY_DEFAULTS: dict[str, dict] = {}
ALLOWED_KEYS: dict[str, frozenset] = {}
KEY_HINTS: dict[str, dict] = {}
# hp keys every optimizer understands (see README table).  `scaler_init` is a runner test hook and is stripped by run.py.
COMMON_KEYS = frozenset({"lr", "wd", "aux_lr", "betas", "eps", "aux_betas", "aux_eps", "aux_wd", "matrix_extra"})


def register(name: str, defaults: dict | None = None, extra_keys=(), hints: dict | None = None):
    """`defaults` = LIBRARY_DEFAULTS[name]; `extra_keys` = optimizer specific hp keys (arrive via spec `opt_extra`)."""
    def deco(fn):
        _REGISTRY[name] = fn
        LIBRARY_DEFAULTS[name] = dict(defaults or {})
        ALLOWED_KEYS[name] = COMMON_KEYS | frozenset(extra_keys)
        KEY_HINTS[name] = dict(hints or {})
        return fn
    return deco


def validate_hp(name: str, hp: dict):
    """Loudly reject unknown hp keys (a typo in `opt_extra` must never silently fall back to a default)."""
    if name not in _REGISTRY:
        raise ValueError(f"unknown optimizer {name!r}; available: {available()}")
    unknown = set(hp) - ALLOWED_KEYS[name]
    if unknown:
        why = "".join(f"\n  - {k}: {KEY_HINTS[name][k]}" for k in sorted(unknown) if k in KEY_HINTS[name])
        raise ValueError(f"optimizer {name!r} does not accept hp keys {sorted(unknown)}; "
                         f"accepted: {sorted(ALLOWED_KEYS[name])}{why}")


def available():
    return sorted(_REGISTRY)


def build(name: str, model: torch.nn.Module, hp: dict) -> "OptimizerHandle":
    if name not in _REGISTRY:
        raise KeyError(f"unknown optimizer {name!r}; available: {available()}")
    validate_hp(name, hp)
    h = _REGISTRY[name](model, dict(hp))
    h.name = name
    return h


def route_params(model: torch.nn.Module, hp: dict):
    """Parameter routing (first-class, see README).

    matrix group = hidden 2D matrices in transformer blocks (+ 'embed'/'head' if listed in
    hp['matrix_extra']; not allowed for tied embeddings).  aux group = everything else
    (embedding, head, RMSNorm gains).  Returns (matrix_params, aux_params, names_dict).
    """
    extra = set(hp.get("matrix_extra") or [])
    bad = extra - {"embed", "head"}
    if bad:
        raise ValueError(f"matrix_extra may only contain 'embed','head'; got {bad}")
    if extra and model.cfg["tie_embeddings"]:
        raise ValueError("matrix_extra with tied embeddings is ambiguous; untie or leave empty")
    matrix, aux, names = [], [], {"matrix": [], "aux": []}
    seen = set()
    for n, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        to_matrix = is_hidden_matrix(n, p) or (n.startswith("embed") and "embed" in extra) \
            or (n.startswith("head") and "head" in extra)
        (matrix if to_matrix else aux).append(p)
        names["matrix" if to_matrix else "aux"].append(n)
    return matrix, aux, names


class OptimizerHandle:
    """Uniform wrapper.  `optimizers` is a list of torch optimizers stepped together
    (e.g. [muon, aux_adamw]); every param group carries `base_lr` and `name`."""

    def __init__(self, optimizers, hp, routing_names=None, uses_averaged_eval=False):
        self.optimizers = list(optimizers)
        self.hp = dict(hp)
        self.routing_names = routing_names or {}
        self.uses_averaged_eval = uses_averaged_eval
        self.name = None
        self._mode = "train"
        for g in self.param_groups:
            g.setdefault("base_lr", g["lr"])

    @property
    def param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]

    def step(self, closure=None):
        for o in self.optimizers:
            o.step(closure) if closure is not None else o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def train_mode(self):
        for o in self.optimizers:
            if hasattr(o, "train") and callable(o.train):
                o.train()
        self._mode = "train"

    def eval_mode(self):
        for o in self.optimizers:
            if hasattr(o, "eval") and callable(o.eval):
                o.eval()
        self._mode = "eval"

    def set_lr_factor(self, f: float):
        """Scheduling hook: lr_g = base_lr_g * f for every group (the runner calls this each step)."""
        for g in self.param_groups:
            g["lr"] = g["base_lr"] * f

    def current_lrs(self):
        return {g.get("name", str(i)): g["lr"] for i, g in enumerate(self.param_groups)}

    def state_dict(self):
        assert self._mode == "train", "checkpoint only in train mode (Schedule-Free swaps params in eval mode)"
        return {"name": self.name, "optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, sd):
        assert self._mode == "train", "load_state_dict only in train mode"
        if sd.get("name") not in (None, self.name):
            raise ValueError(f"state dict is for optimizer {sd.get('name')!r}, this handle is {self.name!r}")
        if len(sd["optimizers"]) != len(self.optimizers):
            raise ValueError("state dict has a different number of inner optimizers")
        # deep copy: torch's load_state_dict aliases same-dtype state tensors, so later in-place steps would
        # silently corrupt the caller's dict (found by tests/test_optimizers.py)
        for o, s in zip(self.optimizers, copy.deepcopy(sd["optimizers"])):
            o.load_state_dict(s)


from . import builders  # noqa: E402,F401  (registers adamw, adamw_torch, sgdm, muon, soap, sf_adamw)
