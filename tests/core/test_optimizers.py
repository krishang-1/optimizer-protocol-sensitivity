"""Unit tests of the registered optimizers (adamw, adamw_torch, sgdm, muon, soap, sf_adamw) against the registry contract."""
import copy, hashlib, inspect, json, os
import pytest, torch
import torch.nn.functional as F
import optstudy.model as M
import optstudy.run as R
from optstudy.optimizers import (build, available, route_params, validate_hp, LIBRARY_DEFAULTS, ALLOWED_KEYS)
from optstudy.optimizers.adamw import AdamW as _AdamW
from optstudy.optimizers.muon import Muon as _Muon
from optstudy.optimizers.soap import SOAP as _SOAP
from optstudy.optimizers.schedulefree import ScheduleFreeAdamW as _SF
from optstudy.analysis.load import is_library_default

NEW = ["adamw", "muon", "soap", "sf_adamw"]
ALL = NEW + ["sgdm", "adamw_torch"]
HP = {  # a sensible hp dict per optimizer on the tiny model
    "adamw": dict(lr=3e-3, wd=0.01, aux_lr=3e-3, betas=(0.9, 0.95)),
    "adamw_torch": dict(lr=3e-3, wd=0.01, aux_lr=3e-3, betas=(0.9, 0.95)),
    "sgdm": dict(lr=3e-2, wd=0.0, aux_lr=3e-3, betas=(0.9, 0.95)),
    "muon": dict(lr=2e-2, wd=0.01, aux_lr=3e-3, betas=(0.9, 0.95)),
    "soap": dict(lr=3e-3, wd=0.01, aux_lr=3e-3, betas=(0.95, 0.95)),
    "sf_adamw": dict(lr=3e-3, wd=0.0, aux_lr=3e-3, betas=(0.9, 0.999)),
}
# one valid, NON-default value per optimizer-specific key
EXTRA_VALUES = {
    "adamw": dict(eps_mode="folded"), "sgdm": dict(momentum=0.8, nesterov=True),
    "muon": dict(momentum=0.9, nesterov=False, ns_steps=3, ns_dtype="fp32", ns_normalize="native",
                 scale_rule="moonlight", wd_placement="after"),
    "soap": dict(shampoo_beta=0.9, precondition_frequency=3, max_precond_dim=64, precondition_1d=True,
                 normalize_grads=True, correct_bias=False, textbook=True, skip_first=False, permute_v=False,
                 wd_after=False, eps_folded=False),
    "sf_adamw": dict(r=1.0, weight_lr_power=1.0),
}


def has(group, p):
    return any(q is p for q in group["params"])


def tiny(seed=0):
    torch.manual_seed(seed)
    return M.TransformerLM({"preset": "tiny"})


def batch(i, n=4, L=32):
    g = torch.Generator().manual_seed(100 + i)
    x = torch.randint(0, 256, (n, L), generator=g)
    return x


def train_steps(m, h, i0, i1, factor=None):
    out = []
    for i in range(i0, i1):
        if factor is not None:
            h.set_lr_factor(factor(i))
        x = batch(i)
        h.zero_grad()
        l = F.cross_entropy(m(x).view(-1, 256), x.view(-1)); l.backward(); h.step(); out.append(l.item())
    return out


def test_registry_contents():
    assert set(ALL) <= set(available()) and all(n in LIBRARY_DEFAULTS and n in ALLOWED_KEYS for n in ALL)


@pytest.mark.parametrize("name", ALL)
def test_routing_aux_lr_and_set_lr_factor(name):
    m = tiny(); h = build(name, m, HP[name])
    mat, aux, names = route_params(m, {})
    groups = {g["name"]: g for g in h.param_groups}
    assert set(groups) == {"matrix", "aux"}
    mp = {id(p) for p in groups["matrix"]["params"]}; ap = {id(p) for p in groups["aux"]["params"]}
    assert mp == {id(p) for p in mat} and ap == {id(p) for p in aux} and not (mp & ap)
    assert all(p.ndim == 2 for p in groups["matrix"]["params"]) and len(mat) == 21
    assert any(p.ndim == 1 for p in groups["aux"]["params"]) and has(groups["aux"], m.embed.weight) \
        and has(groups["aux"], m.head.weight)
    assert groups["matrix"]["lr"] == HP[name]["lr"] and groups["aux"]["lr"] == 3e-3
    h.set_lr_factor(0.25)
    assert groups["matrix"]["lr"] == pytest.approx(0.25 * HP[name]["lr"]) and groups["aux"]["lr"] == pytest.approx(0.25 * 3e-3)
    assert all(g["base_lr"] == HP[name]["lr"] or g["base_lr"] == 3e-3 for g in h.param_groups)
    for meth in ("step", "zero_grad", "train_mode", "eval_mode", "state_dict", "load_state_dict", "set_lr_factor"):
        assert callable(getattr(h, meth))
    assert h.name == name and h.uses_averaged_eval == (name == "sf_adamw")


@pytest.mark.parametrize("name", [n for n in ALL if n != "muon"])
def test_aux_lr_none_means_lr(name):
    h = build(name, tiny(), {**HP[name], "aux_lr": None})
    assert {g["name"]: g["lr"] for g in h.param_groups} == {"matrix": HP[name]["lr"], "aux": HP[name]["lr"]}


def test_muon_aux_lr_none_rules():
    with pytest.raises(ValueError, match="aux_lr"):
        build("muon", tiny(), {**HP["muon"], "aux_lr": None})
    h = build("muon", tiny(), {**HP["muon"], "aux_lr": None, "lr": 1e-3, "wd": 0.1,
                               "scale_rule": "moonlight"})   # moonlight: aux lr = lr by design
    assert {g["name"]: g["lr"] for g in h.param_groups} == {"matrix": 1e-3, "aux": 1e-3}


@pytest.mark.parametrize("name", ALL)
def test_unknown_hp_keys_rejected_loudly(name):
    with pytest.raises(ValueError, match="does not accept"):
        build(name, tiny(), {**HP[name], "no_such_key": 1})
    with pytest.raises(ValueError, match="no_such_key"):
        R.run_id_of(dict(optimizer=name, lr=1e-3, seed=0, aux_lr=1e-3, opt_extra={"no_such_key": 1}))
    with pytest.raises(ValueError):                       # opt_extra may not shadow a top-level spec key
        R.run_id_of(dict(optimizer=name, lr=1e-3, seed=0, aux_lr=1e-3, opt_extra={"lr": 1}))
    with pytest.raises(ValueError):
        validate_hp("nope", {})


def test_sf_warmup_steps_rejected_with_reason():
    with pytest.raises(ValueError, match="runner"):
        build("sf_adamw", tiny(), {**HP["sf_adamw"], "warmup_steps": 10})
    with pytest.raises(ValueError, match="beta"):
        build("sf_adamw", tiny(), {**HP["sf_adamw"], "betas": (0.0, 0.999)})


@pytest.mark.parametrize("name", ["adamw", "sgdm", "muon", "soap", "sf_adamw"])
def test_every_extra_key_accepted_and_trains(name):
    extra = EXTRA_VALUES[name]
    assert set(extra) == ALLOWED_KEYS[name] - {"lr", "wd", "aux_lr", "betas", "eps", "aux_betas", "aux_eps", "aux_wd", "matrix_extra"}, \
        "test must cover every optimizer specific key"
    m = tiny(); h = build(name, m, {**HP[name], **extra})
    ls = train_steps(m, h, 0, 4); assert all(map(torch.isfinite, map(torch.tensor, ls)))
    # the other common keys
    h2 = build(name, tiny(), {**HP[name], "aux_betas": (0.8, 0.9), "aux_eps": 1e-6, "aux_wd": 0.01, "eps": 1e-7})
    train_steps(tiny(), h2, 0, 1)


@pytest.mark.parametrize("name", ALL)
def test_matrix_extra_routes_embed_to_matrix_group(name):
    m = tiny(); h = build(name, m, {**HP[name], "matrix_extra": ["embed"]})
    g = {x["name"]: x for x in h.param_groups}
    assert has(g["matrix"], m.embed.weight) and has(g["aux"], m.head.weight)


@pytest.mark.parametrize("name", ALL)
def test_optimizer_reduces_loss(name):
    m = tiny(); h = build(name, m, HP[name])
    x = batch(0)
    ls = []
    for _ in range(15):
        h.zero_grad(); l = F.cross_entropy(m(x).view(-1, 256), x.view(-1)); l.backward(); h.step(); ls.append(l.item())
    h.eval_mode(); h.train_mode()
    assert ls[-1] < ls[0] - 0.3, ls


@pytest.mark.parametrize("name", ALL)
def test_state_dict_roundtrip_exact_into_fresh_handle(name):
    m = tiny(); h = build(name, m, HP[name])
    train_steps(m, h, 0, 6)
    sd = copy.deepcopy(h.state_dict()); msd = copy.deepcopy(m.state_dict())
    a = train_steps(m, h, 6, 11)
    m2 = tiny(seed=123); h2 = build(name, m2, HP[name])            # fresh model + fresh optimizer, different init
    m2.load_state_dict(msd); h2.load_state_dict(sd)
    b = train_steps(m2, h2, 6, 11)
    assert a == b
    for p, q in zip(m.parameters(), m2.parameters()):
        assert torch.equal(p, q)
    sd1, sd2 = h.state_dict(), h2.state_dict()
    assert json.dumps(sd1["name"]) == json.dumps(sd2["name"])
    with pytest.raises(ValueError):
        h2.load_state_dict({**sd, "name": "other"})
    # a state dict also survives torch.save / torch.load
    import io
    buf = io.BytesIO(); torch.save(sd, buf); buf.seek(0)
    m3 = tiny(seed=5); h3 = build(name, m3, HP[name]); m3.load_state_dict(msd); h3.load_state_dict(torch.load(buf, weights_only=False))
    assert train_steps(m3, h3, 6, 11) == a


def test_checkpoint_only_in_train_mode_sf():
    m = tiny(); h = build("sf_adamw", m, HP["sf_adamw"]); train_steps(m, h, 0, 3)
    h.eval_mode()
    with pytest.raises(AssertionError):
        h.state_dict()
    h.train_mode(); h.state_dict()


def test_sf_eval_mode_is_the_uniform_average_of_z_and_train_mode_restores():
    m = tiny(); h = build("sf_adamw", m, {**HP["sf_adamw"], "wd": 0.0}); opt = h.optimizers[0]
    zs = []
    for i in range(6):
        train_steps(m, h, i, i + 1)
        zs.append([opt.state[p]["z"].clone() for p in m.parameters()])
    y = [p.detach().clone() for p in m.parameters()]
    h.eval_mode()
    for j, p in enumerate(m.parameters()):                       # constant lr from step 0, r=0: x_k = mean(z_1..z_k)
        avg = torch.stack([z[j] for z in zs]).mean(0)
        assert torch.allclose(p, avg, atol=1e-6), (j, (p - avg).abs().max())
    assert any(not torch.equal(p, q) for p, q in zip(m.parameters(), y))
    h.train_mode()
    for p, q in zip(m.parameters(), y):
        assert torch.allclose(p, q, atol=1e-6)
    # non-SF handles: eval/train are no-ops
    m2 = tiny(); h2 = build("adamw", m2, HP["adamw"]); train_steps(m2, h2, 0, 2)
    before = [p.clone() for p in m2.parameters()]; h2.eval_mode(); h2.train_mode()
    assert all(torch.equal(a, b) for a, b in zip(before, m2.parameters()))


def test_sf_runner_warmup_equals_internal_warmup_and_lr_max_under_cosine():
    w = 5
    m1 = tiny(); h1 = build("sf_adamw", m1, HP["sf_adamw"])
    m2 = tiny(); g = dict(HP["sf_adamw"])
    mat, aux, _ = route_params(m2, {})
    o2 = _SF([dict(params=mat, name="matrix", lr=g["lr"], weight_decay=0.0, betas=g["betas"], eps=1e-8),
              dict(params=aux, name="aux", lr=g["aux_lr"], weight_decay=0.0, betas=g["betas"], eps=1e-8)],
             lr=g["lr"], betas=g["betas"], warmup_steps=w); o2.train()
    f = lambda s: R.lr_factor(s, 20, "constant", w / 20, 0.0)
    a = train_steps(m1, h1, 0, 12, factor=f)
    b = []
    for i in range(12):
        x = batch(i); o2.zero_grad(); l = F.cross_entropy(m2(x).view(-1, 256), x.view(-1)); l.backward(); o2.step(); b.append(l.item())
    assert a == b                                             # runner warmup (set_lr_factor) == internal warmup_steps
    # cosine: lr decays but lr_max stays at the peak, so the averaging weights are those of a constant-lr run
    m3 = tiny(); h3 = build("sf_adamw", m3, HP["sf_adamw"])
    fc = lambda s: R.lr_factor(s, 30, "cosine", 0.1, 0.0)
    train_steps(m3, h3, 0, 30, factor=fc)
    for gr in h3.optimizers[0].param_groups:
        assert gr["lr_max"] == pytest.approx(gr["base_lr"]) and gr["lr"] < 0.01 * gr["base_lr"] and gr["k"] == 30


def test_muon_hp_wiring_and_effects():
    m = tiny(); h = build("muon", m, {**HP["muon"], **EXTRA_VALUES["muon"]}); g = h.param_groups[0]
    assert (g["ns_dtype"], g["scale_rule"], g["wd_placement"], g["ns_steps"], g["nesterov"], g["momentum"]) == \
           ("fp32", "moonlight", "after", 3, False, 0.9)
    assert g["use_muon"] and not h.param_groups[1]["use_muon"] and h.param_groups[1]["betas"] == (0.9, 0.95)
    res = {}
    for k, vals in dict(ns_dtype=["fp32", "bf16", "fp16", "svd"], scale_rule=["keller", "moonlight"],
                        wd_placement=["before", "after", "scaled_before"]).items():
        for v in vals:
            mm = tiny(); hh = build("muon", mm, {**HP["muon"], "wd": 0.1, k: v}); train_steps(mm, hh, 0, 3)
            res[(k, v)] = torch.cat([p.flatten() for p in mm.parameters()])
    assert not torch.equal(res[("scale_rule", "keller")], res[("scale_rule", "moonlight")])
    assert len({tuple(res[("wd_placement", v)][:50].tolist()) for v in ("before", "after", "scaled_before")}) == 3
    assert not torch.equal(res[("ns_dtype", "fp32")], res[("ns_dtype", "svd")])
    assert not torch.equal(res[("ns_dtype", "fp32")], res[("ns_dtype", "bf16")])
    assert (res[("ns_dtype", "fp32")] - res[("ns_dtype", "svd")]).abs().max() < 0.05   # all rules ~ the polar factor
    with pytest.raises(ValueError):
        build("muon", tiny(), {**HP["muon"], "ns_dtype": "fp8"})


def test_muon_matrix_group_never_gets_1d():
    m = tiny(); h = build("muon", m, HP["muon"])
    assert all(p.ndim >= 2 for p in h.param_groups[0]["params"])
    with pytest.raises(ValueError):                       # matrix_extra 'embed' is 2D -> allowed; head 2D allowed
        build("muon", tiny(), {**HP["muon"], "matrix_extra": ["bogus"]})


def test_soap_hp_wiring_and_textbook_switch():
    m = tiny(); h = build("soap", m, {**HP["soap"], "precondition_frequency": 3, "shampoo_beta": 0.9})
    g = h.param_groups[0]; assert g["precondition_frequency"] == 3 and g["shampoo_beta"] == 0.9 and not g["textbook"]
    soap = h.optimizers[0]; assert soap.skip_first and soap.permute_v and soap.wd_after and soap.eps_folded
    ht = build("soap", tiny(), {**HP["soap"], "textbook": True}).optimizers[0]
    assert not (ht.skip_first or ht.permute_v or ht.wd_after or ht.eps_folded)
    # reference: first call only seeds the preconditioner (no update); textbook: updates immediately
    for tb, moves in ((False, False), (True, True)):
        mm = tiny(); hh = build("soap", mm, {**HP["soap"], "textbook": tb}); before = mm.blocks[0].attn.q.weight.clone()
        train_steps(mm, hh, 0, 1)
        assert (not torch.equal(before, mm.blocks[0].attn.q.weight)) == moves
    # precondition_frequency changes the trajectory
    outs = []
    for f in (1, 100):
        mm = tiny(); hh = build("soap", mm, {**HP["soap"], "precondition_frequency": f}); train_steps(mm, hh, 0, 8)
        outs.append(mm.blocks[0].mlp.up.weight.clone() if hasattr(mm.blocks[0], "mlp") else mm.blocks[0].attn.q.weight.clone())
    assert not torch.equal(outs[0], outs[1])


def test_from_scratch_adamw_matches_torch_adamw():
    ma, mb = tiny(), tiny(); a = build("adamw", ma, HP["adamw"]); b = build("adamw_torch", mb, HP["adamw"])
    fa = train_steps(ma, a, 0, 12, factor=lambda s: 0.5 + 0.5 / (1 + s)); fb = train_steps(mb, b, 0, 12, factor=lambda s: 0.5 + 0.5 / (1 + s))
    assert max(abs(x - y) for x, y in zip(fa, fb)) < 1e-4
    for p, q in zip(ma.parameters(), mb.parameters()):
        assert torch.allclose(p, q, atol=2e-6, rtol=1e-4)


def test_library_defaults_match_class_defaults_and_defaults_md():
    sig = lambda c: {k: v.default for k, v in inspect.signature(c.__init__).parameters.items() if v.default is not inspect._empty}
    d = LIBRARY_DEFAULTS
    a = sig(_AdamW); assert (d["adamw"]["lr"], d["adamw"]["betas"], d["adamw"]["eps"], d["adamw"]["wd"]) == (a["lr"], a["betas"], a["eps"], a["weight_decay"])
    s = sig(_SOAP)
    for k, kk in (("lr", "lr"), ("wd", "weight_decay"), ("betas", "betas"), ("eps", "eps"), ("shampoo_beta", "shampoo_beta"),
                  ("precondition_frequency", "precondition_frequency"), ("max_precond_dim", "max_precond_dim"),
                  ("precondition_1d", "precondition_1d"), ("normalize_grads", "normalize_grads"), ("correct_bias", "correct_bias")):
        assert d["soap"][k] == s[kk], k
    f = sig(_SF)
    for k, kk in (("lr", "lr"), ("wd", "weight_decay"), ("betas", "betas"), ("eps", "eps"), ("r", "r"), ("weight_lr_power", "weight_lr_power")):
        assert d["sf_adamw"][k] == f[kk], k
    mu = sig(_Muon); dm = d["muon"]    # keller rule: lr 0.02 wd 0 aux lr 3e-4 aux eps 1e-10 (None in the signature -> rule default)
    assert (dm["lr"], dm["wd"], dm["aux_lr"], dm["aux_eps"], dm["scale_rule"]) == (0.02, 0.0, 3e-4, 1e-10, "keller")
    for k in ("momentum", "nesterov", "ns_steps", "ns_dtype", "ns_normalize", "wd_placement"):
        assert dm[k] == mu[k], k
    assert tuple(dm["betas"]) == mu["adamw_betas"]
    # every library-default dict is itself accepted by the builder (all keys known) and is_library_default recognises it
    for n in NEW:
        assert set(d[n]) <= ALLOWED_KEYS[n], (n, set(d[n]) - ALLOWED_KEYS[n])
        core = {k: d[n][k] for k in ("lr", "wd", "betas", "aux_lr")}
        extra = {k: v for k, v in d[n].items() if k not in core and k not in ("eps", "aux_wd")}
        sp = dict(optimizer=n, seed=0, opt_extra=extra, **core)
        assert is_library_default(sp), n
        assert not is_library_default({**sp, "lr": sp["lr"] * 2})
        assert not is_library_default({**sp, "betas": [0.5, 0.5]})
        assert not is_library_default({**sp, "opt_extra": {"zzz": 1}})
    assert d["muon"]["aux_lr"] == 3e-4 and not is_library_default(dict(optimizer="muon", lr=0.02, wd=0.0, betas=[0.9, 0.95], aux_lr=1e-3, opt_extra={}))


def test_provenance_vendored_files_identical_to_reference_copy():
    here = os.path.dirname(R.__file__); ref = "/home/claude/work/optstudy_opts/optstudy_opts"
    if not os.path.isdir(ref):
        pytest.skip("reference copy not present")
    for f in ("_common.py", "adamw.py", "muon.py", "soap.py", "schedulefree.py"):
        a = open(os.path.join(here, "optimizers", f), "rb").read(); b = open(os.path.join(ref, f), "rb").read()
        assert hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest(), f"{f} drifted from the reference copy"


def test_loader_skips_non_run_json_and_report_cfg_separates_aux_lr(tmp_path):
    from optstudy.analysis.load import load_runs
    from optstudy.analysis.report import _varying, _make_cfg
    base = dict(optimizer="muon", lr=2e-2, seed=0, wd=0.0, betas=[0.9, 0.95], batch_size=2, token_budget=128 * 2 * 10, eval_every=5, eval_seqs=8)
    for a in (3e-4, 3e-3):
        R.run_one({**base, "aux_lr": a}, str(tmp_path), resume=False)
    (tmp_path / "coverage.json").write_text("{}")          # merge_results.py writes this next to the results
    (tmp_path / "abc.error.json").write_text("{}")
    recs = load_runs(str(tmp_path)); assert len(recs) == 2
    cfg = _make_cfg(_varying(recs)); assert len({cfg(r) for r in recs}) == 2
    assert {r["is_default"] for r in recs} == {True, False}   # aux_lr=3e-4 run is the library default (muon, keller)
