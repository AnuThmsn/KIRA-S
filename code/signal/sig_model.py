"""KIRA-S (voxel-wise KIRA) and the baseline MLP.

KIRA-S keeps M2 (scale-shape split), M1 (PLD tokens + 2-layer set attention), M4 (regime experts + flag),
M5 (log-additive CBF head) and M6 re-synthesis at the 12 dense PLDs (Buxton only; residual basis off, as in
the final slab runs). M3 is replaced by a residual MLP trunk (4 blocks, width 64, LayerNorm, GELU) on the
32-d token embedding + mean rho. No spatial layers, no partial-volume or M0 inputs (M0 = 1).
Inputs: ybar, sig [M, K] (dM/M0, sigma already floored), plds [K]; every signal in a batch shares the protocol.
"""
from __future__ import annotations

import math

import sig_common as sc  # noqa: F401  (path + envguard)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import model as M
import physics as ph

KMAX = M.KMAX


class ResBlock(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.ln, self.f1, self.f2 = nn.LayerNorm(w), nn.Linear(w, w), nn.Linear(w, w)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.f2(F.gelu(self.f1(self.ln(x))))


class KiraS(nn.Module):
    def __init__(self, width: int = 64, blocks: int = 4, rho_clamp: tuple = (-6.0, 3.0), expert_lv_min: float = -7.0,
                 r_bound: float | None = None, log_tokens: bool = False):
        super().__init__()
        self.log_tokens = log_tokens                                       # True: log(max(u, 1e-3)) as an extra token feature
        self.r_bound = r_bound                                             # None = unbounded r (original); b: r = b tanh(r / b)
        self.rho_clamp = rho_clamp                                         # stabiliser (user, 2026-12-13)
        self.m1 = M.TokenEncoder(n_extra=1 if log_tokens else 0)          # 32-d embedding
        self.trunk_in = nn.Linear(32 + 1, width)
        self.trunk = nn.Sequential(*[ResBlock(width) for _ in range(blocks)], nn.LayerNorm(width))
        self.m4 = M.RegimeExperts(c=width, lv_min=expert_lv_min)        # 1x1x1 convs on [M, C, 1, 1, 1]; log-var in [-7, 2]
        dd = 2 * KMAX + 2
        self.g = nn.Sequential(nn.Linear(width + 1 + 3 + dd, 96), nn.GELU(), nn.Linear(96, 1))
        self.r = nn.Sequential(nn.Linear(KMAX, 32), nn.GELU(), nn.Linear(32, 1))   # pointwise shape term (sorted u)
        nn.init.zeros_(self.r[-1].weight)
        nn.init.zeros_(self.r[-1].bias)
        self.cbf_var = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))

    def _g(self, h, att, pi, desc):
        return self.g(torch.cat([h, att[:, None], pi, desc], 1)).float()[:, 0]

    def forward(self, ybar: Tensor, sig: Tensor, plds: Tensor, kmask: Tensor | None = None, n_avg: float = 4.0) -> dict:
        Mn, K = ybar.shape
        dev = ybar.device
        if kmask is None:
            kmask = torch.ones(1, K, dtype=torch.bool, device=dev)
        plds = plds.reshape(1, K).float()
        tau = torch.full((1,), ph.TAU, device=dev)
        y5 = ybar.float().t().reshape(1, K, Mn, 1, 1)
        s5 = sig.float().t().reshape(1, K, Mn, 1, 1)
        inv = 1.0 / s5 ** 2
        km5 = kmask[:, :, None, None, None].float()
        w5 = inv / ((inv * km5).sum(1, keepdim=True) / km5.sum(1, keepdim=True))
        s, u, rho, norm = M.scale_shape(y5, s5, w5, kmask)                # M2 (fp32)
        rho = rho.clamp(*self.rho_clamp) * km5                            # rho in [-6, 3]; padded tokens stay 0
        ex = torch.log(u.clamp(min=1e-3))[:, :, None] * km5[:, :, None] if self.log_tokens else None
        e = self.m1(u, rho, plds, tau, kmask, ex)                         # [1, 32, M, 1, 1]
        e = e.reshape(32, Mn).t()
        rho_mean = ((rho * km5).sum(1) / km5.sum(1)).reshape(Mn, 1)
        h = self.trunk(self.trunk_in(torch.cat([e, rho_mean.to(e.dtype)], 1)))       # [M, width]
        o = self.m4(h.float()[:, :, None, None, None], rho_mean[:, :, None, None, None])
        o = {k: v.reshape(v.shape[0], -1).squeeze(1) if torch.is_tensor(v) else v for k, v in o.items()}
        desc = M.protocol_descriptor(plds, kmask, tau, torch.full((1,), n_avg, device=dev)).expand(Mn, -1)
        order = plds.masked_fill(~kmask, float("inf")).argsort(1)[0]
        us = u.reshape(K, Mn).t()[:, order]
        if K < KMAX:
            us = F.pad(us, (0, KMAX - K))
        hf = h.float()
        g0 = self._g(hf, o["att"], o["pi"], desc)
        with torch.no_grad():
            dg = (self._g(hf, o["att"] + 0.01, o["pi"], desc) - g0) / 0.01
        r = self.r(us.float())[:, 0]
        if self.r_bound:
            r = self.r_bound * torch.tanh(r / self.r_bound)
        s_ = s.reshape(Mn)
        log_cbf = s_ - g0 + r + math.log(ph.CBF_CONST)                    # M5, log-additive (m0rel = 1)
        lv_c = -9.0 + 11.0 * torch.sigmoid(self.cbf_var(hf)[:, 0])
        o.update(log_cbf=log_cbf, cbf=log_cbf.exp(), logvar_cbf=lv_c, var_log_cbf=lv_c.exp() + dg ** 2 * o["att_var"],
                 norm=norm.reshape(Mn), s=s_)
        return o

    @staticmethod
    def resynth(o: dict, w: Tensor) -> Tensor:
        """M6: Buxton re-synthesis at PLDs w [P] -> [M, P] (dM/M0)."""
        return ph.buxton(o["cbf"][:, None].float(), o["att"][:, None].float(), w[None].float())


class MLP(nn.Module):
    """4 hidden layers x 128, ReLU; input y/||y|| and log||y||; outputs standardised ATT and log(CBF + 1)."""

    def __init__(self, k: int, hidden: int = 128, layers: int = 4):
        super().__init__()
        dims = [k + 1] + [hidden] * layers
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU()]
        self.net = nn.Sequential(*mods, nn.Linear(hidden, 2))
        self.register_buffer("tmean", torch.zeros(2))
        self.register_buffer("tstd", torch.ones(2))

    def forward(self, ybar: Tensor, sig: Tensor | None = None, plds=None) -> dict:
        n = torch.linalg.vector_norm(ybar.float(), dim=1, keepdim=True).clamp(min=1e-12)
        z = self.net(torch.cat([ybar.float() / n, torch.log(n)], 1)).float()
        t = z * self.tstd + self.tmean
        return dict(z=z, att=t[:, 0], cbf=(t[:, 1].exp() - 1).clamp(min=0))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def param_report(m: KiraS) -> dict:
    rep = dict(M1=n_params(m.m1), trunk=n_params(m.trunk_in) + n_params(m.trunk), M4=n_params(m.m4),
               M5=n_params(m.g) + n_params(m.r) + n_params(m.cbf_var), M6=0)
    rep["total"] = n_params(m)
    return rep
