"""Small decoder-only transformer: RMSNorm, RoPE, SwiGLU, separate q/k/v linears."""
from __future__ import annotations
import math, copy
import torch, torch.nn as nn, torch.nn.functional as F

PRESETS = {
    # ~0.33M params, CPU tests
    "tiny":  dict(d_model=96,  n_layers=3,  n_heads=4,  seq_len=128),
    # ~10M
    "small": dict(d_model=384, n_layers=6,  n_heads=6,  seq_len=256),
    # ~50M
    "base":  dict(d_model=640, n_layers=10, n_heads=10, seq_len=256),
}
BASE_CFG = dict(vocab_size=256, d_model=96, n_layers=3, n_heads=4, d_ff=None, seq_len=128,
                tie_embeddings=False, rope_base=10000.0, norm_eps=1e-6, init_std=0.02)


def resolve_config(cfg: dict | None) -> dict:
    """Return a fully-specified config. `preset` key expands PRESETS, other keys override."""
    cfg = dict(cfg or {})
    out = dict(BASE_CFG)
    out.update(PRESETS[cfg.pop("preset")] if "preset" in cfg else {})
    unknown = set(cfg) - set(BASE_CFG)
    if unknown:
        raise ValueError(f"unknown model config keys {unknown}")
    out.update(cfg)
    if out["d_ff"] is None:  # SwiGLU 8/3 rule, rounded to multiple of 8
        out["d_ff"] = int(8 * round(out["d_model"] * 8 / 3 / 8))
    assert out["d_model"] % out["n_heads"] == 0 and (out["d_model"] // out["n_heads"]) % 2 == 0
    return out


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_cache(seq_len, head_dim, base):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    ang = torch.outer(torch.arange(seq_len).float(), inv)
    return ang.cos(), ang.sin()  # (T, hd/2)


def apply_rope(x, cos, sin):  # x: (B,T,H,hd)
    T = x.shape[1]
    c = cos[:T][None, :, None, :].to(x.dtype); s = sin[:T][None, :, None, :].to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["d_model"]; self.h = c["n_heads"]
        self.q = nn.Linear(d, d, bias=False); self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False); self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape; hd = D // self.h
        q = apply_rope(self.q(x).view(B, T, self.h, hd), cos, sin)
        k = apply_rope(self.k(x).view(B, T, self.h, hd), cos, sin)
        v = self.v(x).view(B, T, self.h, hd)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, f = c["d_model"], c["d_ff"]
        self.gate = nn.Linear(d, f, bias=False); self.up = nn.Linear(d, f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm = RMSNorm(c["d_model"], c["norm_eps"]); self.attn = Attention(c)
        self.mlp_norm = RMSNorm(c["d_model"], c["norm_eps"]); self.mlp = SwiGLU(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.mlp(self.mlp_norm(x))


class TransformerLM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        c = self.cfg = resolve_config(cfg)
        self.embed = nn.Embedding(c["vocab_size"], c["d_model"])
        self.blocks = nn.ModuleList([Block(c) for _ in range(c["n_layers"])])
        self.final_norm = RMSNorm(c["d_model"], c["norm_eps"])
        self.head = nn.Linear(c["d_model"], c["vocab_size"], bias=False)
        if c["tie_embeddings"]:
            self.head.weight = self.embed.weight
        cos, sin = rope_cache(c["seq_len"], c["d_model"] // c["n_heads"], c["rope_base"])
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for b in self.blocks:  # GPT-2 style residual-output scaling
            for w in (b.attn.o.weight, b.mlp.down.weight):
                nn.init.normal_(w, std=c["init_std"] / math.sqrt(2 * c["n_layers"]))

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=self.cfg["init_std"])

    def forward(self, idx):
        x = self.embed(idx)
        for b in self.blocks:
            x = b(x, self.rope_cos, self.rope_sin)
        return self.head(self.final_norm(x))


def is_hidden_matrix(name: str, p: torch.Tensor) -> bool:
    """Hidden 2D matrices = 2D weights inside transformer blocks (q,k,v,o,gate,up,down)."""
    return name.startswith("blocks.") and p.ndim == 2


def param_counts(model: nn.Module) -> dict:
    """Unique-parameter counts (tied weights counted once)."""
    hid = oth = 0; detail = {"embed": 0, "head": 0, "norm": 0}
    seen = set()
    for n, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if is_hidden_matrix(n, p):
            hid += p.numel()
        else:
            oth += p.numel()
            k = "embed" if n.startswith("embed") else "head" if n.startswith("head") else "norm"
            detail[k] += p.numel()
    return {"total": hid + oth, "hidden_2d": hid, "other": oth,
            "hidden_frac": hid / (hid + oth), "other_detail": detail}
