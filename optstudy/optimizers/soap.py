"""SOAP (ShampoO with Adam in the Preconditioner's eigenbasis), written from scratch.

For a parameter W with gradient G (any ndim), keep one Kronecker factor per axis i:
    GG_i <- s GG_i + (1-s) G_(i) G_(i)^T       (G_(i): axis-i unfolding; s = shampoo_beta)
    Q_i  = eigenvectors of GG_i  (columns, descending eigenvalue)
Adam is run in the rotated coordinates  G' = G x_1 Q_1^T x_2 Q_2^T ...  (x_i: mode-i product):
    m'  <- b1 m' + (1-b1) G'                v' <- b2 v' + (1-b2) G'^2
    N'  =  m' / (sqrt(v') + eps)            N  = N' rotated back with Q
    W  <- W - lr * sqrt(1-b2^t)/(1-b1^t) * N                    (torch-style folded bias correction)
    W  <- W - lr * wd * W                                       (decoupled decay AFTER the update)

DEFAULT = REFERENCE SEMANTICS (SOAP/soap.py @a1e5535), including its quirks:
  1. the first call per parameter only seeds GG and Q from that gradient: no update, no decay,
     step counter stays 0;
  2. GG is updated AFTER the parameter step (the update uses the Q/GG from before this gradient);
  3. every `precondition_frequency` updates the basis is refreshed by ONE power iteration + QR
     (Q <- qr(GG @ Q_sorted)); eigenvalue estimates diag(Q^T GG Q) are used to sort the columns and
     v' is PERMUTED (not rotated) to follow the sorting; m' is rotated back/forth around the change;
  4. weight decay after the update with the raw lr;
  5. eps is added to the uncorrected sqrt(v'), bias correction folded into the step size.
`textbook=True` instead follows the paper's Algorithm 3 as I read it (arXiv 2409.11321; NOTES.md does
NOT describe Algorithm 3, so this reading comes from the paper text):
  - first call performs a real update (Q seeded by an eigendecomposition of the first gradient's
    Kronecker factors, used immediately, i.e. the first gradient IS used in its own projection);
  - v' is NOT permuted at a refresh;
  - AdamW-style: decay before the update, eps added after bias correction (sqrt(v'/bc2)+eps);
  - GG updated after the step, refresh at the end of step t when t % f == 0 (t counts real updates).
Individual switches (overriding `textbook`): skip_first, permute_v, wd_after, eps_folded.

Defaults (soap.py:47-62): lr=3e-3, betas=(0.95, 0.95), shampoo_beta=-1 (-> betas[1]), eps=1e-8,
weight_decay=0.01, precondition_frequency=10, max_precond_dim=10000, precondition_1d=False,
normalize_grads=False, correct_bias=True. 1D params get plain Adam unless precondition_1d; axes longer
than max_precond_dim are left unrotated. NOT implemented: merge_dims, channels_last handling.
GG, Q and the Adam moments are kept in float32 for fp16/bf16/fp32 params (float64 for float64 params, which the
reference cannot do except via set_default_dtype; used by the float64 equivalence test). Params with grad None are skipped.
"""
import math
import torch
from torch.optim import Optimizer
from ._common import check_finite_grads


def _cd(t):
    """Compute dtype for preconditioner math: float32 (or float64 for float64 params)."""
    return torch.promote_types(t.dtype, torch.float32)


def _unfold_outer(g, i):
    gi = g.movedim(i, 0).reshape(g.shape[i], -1)
    return gi @ gi.T


def _project(x, Qs, back=False):
    """Rotate every axis of x by its Q (Q^T x if not back, Q x if back); None => identity on that axis."""
    for i, Q in enumerate(Qs):
        if Q is None:
            continue
        x = torch.tensordot(x, Q, dims=([i], [1] if back else [0])).movedim(-1, i)
    return x


class SOAP(Optimizer):
    def __init__(self, params, lr=3e-3, betas=(0.95, 0.95), shampoo_beta=-1, eps=1e-8,
                 weight_decay=0.01, precondition_frequency=10, max_precond_dim=10000,
                 precondition_1d=False, normalize_grads=False, correct_bias=True,
                 textbook=False, skip_first=None, permute_v=None, wd_after=None, eps_folded=None,
                 nonfinite="propagate"):
        defaults = dict(lr=lr, betas=tuple(betas), shampoo_beta=shampoo_beta, eps=eps,
                        weight_decay=weight_decay, precondition_frequency=precondition_frequency,
                        max_precond_dim=max_precond_dim, precondition_1d=precondition_1d,
                        normalize_grads=normalize_grads, correct_bias=correct_bias,
                        textbook=textbook)
        super().__init__(params, defaults)
        tb = textbook
        self.skip_first = (not tb) if skip_first is None else skip_first
        self.permute_v = (not tb) if permute_v is None else permute_v
        self.wd_after = (not tb) if wd_after is None else wd_after
        self.eps_folded = (not tb) if eps_folded is None else eps_folded
        self.nonfinite = nonfinite

    # ---- state -------------------------------------------------------------------------------
    def _init_state(self, p, group):
        st = self.state[p]
        st["step"] = 0
        st["exp_avg"] = torch.zeros_like(p, dtype=_cd(p))        # moments in compute dtype (fp32 for fp16/bf16 params)
        st["exp_avg_sq"] = torch.zeros_like(p, dtype=_cd(p))
        pre = []
        for d in p.shape:
            ok = d <= group["max_precond_dim"] and (p.ndim > 1 or group["precondition_1d"])
            pre.append(ok)
        st["GG"] = [torch.zeros(d, d, device=p.device, dtype=_cd(p)) if ok else None
                    for d, ok in zip(p.shape, pre)]
        st["Q"] = None
        st["precondition_frequency"] = group["precondition_frequency"]
        st["shampoo_beta"] = group["shampoo_beta"] if group["shampoo_beta"] >= 0 else group["betas"][1]
        return st

    @staticmethod
    def _eigh_basis(GG):
        """Full eigenbasis, columns by DESCENDING eigenvalue (soap.py:355-368)."""
        if GG is None:
            return None
        mat = GG
        eye = torch.eye(mat.shape[0], device=mat.device, dtype=mat.dtype)
        try:
            _, Q = torch.linalg.eigh(mat + 1e-30 * eye)
        except Exception:
            _, Q = torch.linalg.eigh(mat.double() + 1e-30 * eye.double())
            Q = Q.to(GG.dtype)
        return torch.flip(Q, [1])

    def _refresh_Q(self, st, permute_v):
        """One power iteration + QR per axis (soap.py:373-430)."""
        v = st["exp_avg_sq"]
        newQ = []
        for i, (GG, Q) in enumerate(zip(st["GG"], st["Q"])):
            if GG is None:
                newQ.append(None)
                continue
            est = torch.diag(Q.T @ GG @ Q)
            idx = torch.argsort(est, descending=True)
            if permute_v:
                v = v.index_select(i, idx)
            Qs = Q[:, idx]
            newQ.append(torch.linalg.qr(GG @ Qs)[0])
        st["exp_avg_sq"] = v
        st["Q"] = newQ

    def _update_preconditioner(self, grad, st):
        """GG EMA update, (first-time seeding of Q), periodic refresh. m' rotated back & forth."""
        g = grad.to(_cd(grad))
        if st["Q"] is not None:
            st["exp_avg"] = _project(st["exp_avg"], st["Q"], back=True)
        for i, GG in enumerate(st["GG"]):
            if GG is not None:
                GG.lerp_(_unfold_outer(g, i), 1.0 - st["shampoo_beta"])
        if st["Q"] is None:
            st["Q"] = [self._eigh_basis(GG) for GG in st["GG"]]
        if st["step"] > 0 and st["step"] % st["precondition_frequency"] == 0:
            self._refresh_Q(st, self._permute_v_now)
        if st["step"] > 0:
            st["exp_avg"] = _project(st["exp_avg"], st["Q"])

    # ---- step --------------------------------------------------------------------------------
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not check_finite_grads(self, self.nonfinite):
            return loss
        self._permute_v_now = self.permute_v
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                if not st:
                    st = self._init_state(p, group)
                if st["step"] == 0 and st["Q"] is None and self.skip_first:
                    # quirk 1: seed GG and Q only; no update, no decay, step stays 0
                    self._update_preconditioner(grad, st)
                    continue
                if st["Q"] is None:  # textbook: seed Q from the first gradient, then use it right away
                    seed = [None if GG is None else _unfold_outer(grad.to(_cd(grad)), i)
                            for i, GG in enumerate(st["GG"])]
                    st["Q"] = [self._eigh_basis(S) for S in seed]
                gp = _project(grad.to(_cd(grad)), st["Q"])
                st["step"] += 1
                t = st["step"]
                m, v = st["exp_avg"], st["exp_avg_sq"]
                m.mul_(b1).add_(gp, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(gp, gp, value=1.0 - b2)
                bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
                if self.eps_folded:
                    denom = v.sqrt().add_(eps)
                    step_size = lr * (math.sqrt(bc2) / bc1 if group["correct_bias"] else 1.0)
                else:
                    denom = (v.sqrt() / (math.sqrt(bc2) if group["correct_bias"] else 1.0)).add_(eps)
                    step_size = lr / (bc1 if group["correct_bias"] else 1.0)
                n = _project((m / denom).to(_cd(m)), st["Q"], back=True).to(p.dtype)
                if group["normalize_grads"]:
                    n = n / (1e-30 + n.square().mean().sqrt())
                if wd > 0 and not self.wd_after:
                    p.mul_(1.0 - lr * wd)
                p.add_(n, alpha=-step_size)
                if wd > 0 and self.wd_after:
                    p.add_(p, alpha=-lr * wd)
                self._update_preconditioner(grad, st)
        return loss

    def load_state_dict(self, state_dict):
        # torch casts every floating tensor in state to the param dtype; GG, Q and the moments must stay in
        # the compute dtype (float32 for fp16/bf16 params), so they are restored from the unmodified input.
        saved = {k: (v.get("GG"), v.get("Q"), v.get("exp_avg"), v.get("exp_avg_sq"))
                 for k, v in state_dict["state"].items()}
        super().load_state_dict(state_dict)
        ids = [i for g in state_dict["param_groups"] for i in g["params"]]
        params = [p for g in self.param_groups for p in g["params"]]
        for pid, p in zip(ids, params):
            if pid in saved and p in self.state:
                GG, Q, m_, v_ = saved[pid]
                st = self.state[p]
                if m_ is not None:
                    st["exp_avg"] = m_.detach().clone().to(device=p.device, dtype=_cd(p))
                    st["exp_avg_sq"] = v_.detach().clone().to(device=p.device, dtype=_cd(p))
                if GG is not None:
                    st["GG"] = [None if x is None else x.detach().clone().to(device=p.device, dtype=_cd(p)) for x in GG]
                if Q is not None:
                    st["Q"] = [None if x is None else x.detach().clone().to(device=p.device, dtype=_cd(p)) for x in Q]
