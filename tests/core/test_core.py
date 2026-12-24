import numpy as np, pytest, torch
from optstudy import data, model as M
from optstudy.optimizers import build, available, route_params, LIBRARY_DEFAULTS, OptimizerHandle


@pytest.fixture(scope="module")
def corpus():
    return data.get_corpus()


def test_data_splits_disjoint_and_deterministic(corpus):
    f = data.list_files(); assert f == sorted(f)
    sp = [data.split_of(x) for x in f]
    assert {"train", "val", "test"} <= set(sp)
    c2 = data.build_corpus()
    assert c2.fingerprint == corpus.fingerprint
    assert all(len(corpus[k]) > 100_000 for k in ("train", "val", "test"))
    # no file in two splits: re-derive from the split rule
    seen = {}
    for k, fl in corpus.files.items():
        for x in fl:
            assert x not in seen; seen[x] = k; assert data.split_of(x) == k
    assert corpus["train"].dtype == np.uint8 and corpus["train"].max() < 256


def test_paired_batches(corpus):
    a = data.get_batch(corpus["train"], 3, 17, 4, 32); b = data.get_batch(corpus["train"], 3, 17, 4, 32)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    c = data.get_batch(corpus["train"], 4, 17, 4, 32)
    assert not torch.equal(a[0], c[0])
    assert not torch.equal(a[0], data.get_batch(corpus["train"], 3, 18, 4, 32)[0])
    torch.manual_seed(123); np.random.seed(5)  # global RNG state must not matter
    assert torch.equal(a[0], data.get_batch(corpus["train"], 3, 17, 4, 32)[0])
    assert torch.equal(a[1][:, :-1], a[0][:, 1:])  # targets are next bytes


def test_eval_windows_fixed(corpus):
    x1, _ = data.eval_windows(corpus["val"], 16, 64); x2, _ = data.eval_windows(corpus["val"], 16, 64)
    assert torch.equal(x1, x2) and x1.shape == (16, 64)


def test_model_shapes_counts_and_presets():
    for name, lo, hi in [("tiny", 2e5, 5e5), ("small", 8e6, 13e6), ("base", 40e6, 60e6)]:
        m = M.TransformerLM({"preset": name}); pc = M.param_counts(m)
        assert lo < pc["total"] < hi, (name, pc)
        assert pc["total"] == sum(p.numel() for p in m.parameters())
        assert pc["hidden_2d"] + pc["other"] == pc["total"]
    m = M.TransformerLM({"preset": "tiny"})
    names = [n for n, _ in m.named_parameters()]
    for t in ("attn.q.weight", "attn.k.weight", "attn.v.weight"):
        assert any(n.endswith(t) for n in names)  # separate q/k/v
    x = torch.randint(0, 256, (2, 20)); assert m(x).shape == (2, 20, 256)


def test_tied_embeddings_counted_once():
    u = M.param_counts(M.TransformerLM({"preset": "tiny"})); t = M.param_counts(M.TransformerLM({"preset": "tiny", "tie_embeddings": True}))
    assert u["total"] - t["total"] == 256 * 96
    assert t["hidden_2d"] == u["hidden_2d"]


def test_causality_and_rope_relative():
    m = M.TransformerLM({"preset": "tiny"}).eval(); x = torch.randint(0, 256, (1, 24)); y = x.clone(); y[0, 20:] = 7
    with torch.no_grad():
        a, b = m(x), m(y)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-5) and not torch.allclose(a[:, 20:], b[:, 20:])
    # RoPE: dot products depend only on relative offset
    cos, sin = M.rope_cache(32, 16, 10000.0); q = torch.randn(1, 1, 1, 16); k = torch.randn(1, 1, 1, 16)
    def dot(i, j):
        qi = M.apply_rope(q.expand(1, 32, 1, 16).contiguous(), cos, sin)[0, i, 0]; kj = M.apply_rope(k.expand(1, 32, 1, 16).contiguous(), cos, sin)[0, j, 0]
        return (qi * kj).sum()
    assert torch.allclose(dot(5, 2), dot(15, 12), atol=1e-4)


def test_unknown_cfg_key_rejected():
    with pytest.raises(ValueError):
        M.resolve_config({"bogus": 1})


@pytest.mark.parametrize("name", ["adamw", "sgdm"])
def test_registry_routing_and_interface(name):
    assert name in available() and name in LIBRARY_DEFAULTS
    m = M.TransformerLM({"preset": "tiny"})
    h = build(name, m, dict(lr=1e-2, wd=0.1, aux_lr=3e-3, betas=(0.9, 0.95)))
    mat, aux, names = route_params(m, {})
    assert all(p.ndim == 2 for p in mat) and len(mat) == 3 * 7
    groups = {g["name"]: g for g in h.param_groups}
    assert groups["matrix"]["lr"] == 1e-2 and groups["aux"]["lr"] == 3e-3
    assert not any(n.startswith("blocks.") and p.ndim == 2 for n, p in m.named_parameters() if n in names["aux"])
    h.set_lr_factor(0.5)
    assert groups["matrix"]["lr"] == 5e-3 and groups["aux"]["lr"] == 1.5e-3
    for meth in ("step", "zero_grad", "train_mode", "eval_mode", "state_dict", "load_state_dict"):
        assert callable(getattr(h, meth))


def test_aux_lr_none_defaults_to_lr_and_matrix_extra():
    m = M.TransformerLM({"preset": "tiny"})
    h = build("adamw", m, dict(lr=1e-2, aux_lr=None)); assert {g["name"]: g["lr"] for g in h.param_groups} == {"matrix": 1e-2, "aux": 1e-2}
    mat, aux, _ = route_params(m, dict(matrix_extra=["embed"])); assert len(mat) == 22 and len(aux) == 8
    with pytest.raises(ValueError):
        route_params(M.TransformerLM({"preset": "tiny", "tie_embeddings": True}), dict(matrix_extra=["head"]))
    with pytest.raises(KeyError):
        build("nope", m, {})


@pytest.mark.parametrize("name", ["adamw", "sgdm"])
def test_optimizer_reduces_loss_and_state_roundtrip(name):
    torch.manual_seed(0)
    m = M.TransformerLM({"preset": "tiny"}); x = torch.randint(0, 256, (4, 32))
    h = build(name, m, dict(lr=3e-3 if name == "adamw" else 3e-2, aux_lr=3e-3))
    def step():
        h.zero_grad(); l = torch.nn.functional.cross_entropy(m(x).view(-1, 256), x.view(-1)); l.backward(); h.step(); return l.item()
    ls = [step() for _ in range(15)]; assert ls[-1] < ls[0] - 0.3
    sd = h.state_dict(); import copy; msd = copy.deepcopy(m.state_dict()); sd = copy.deepcopy(sd)
    a = [step() for _ in range(3)]
    m.load_state_dict(msd); h.load_state_dict(sd)
    b = [step() for _ in range(3)]
    assert a == b  # exact
