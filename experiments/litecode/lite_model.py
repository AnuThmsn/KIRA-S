"""KIRA-Lite (urgent job, docs/KIRA-Lite_Urgent_Prompt.md): a <= 25k-parameter signal model for KIRA's own benchmark.
Pure PyTorch, [M, K] signal layout (no 5-D voxel tensors). New module: nothing existing is changed.

Blocks (default sizes in brackets):
  M2 split   s = log||y||_W, u = y / ||y||_W with EQUAL weights (= weights from one pooled sigma_hat per signal),
             sigma_pool^2 = mean_k sigma_hat_k^2 (over acquired PLDs), rho = nu = log(sigma_pool / ||y||_W) (clamped
             [-6, 3]) on every token. Scaling (y, sigma_hat) by c shifts s by log c and leaves u, rho, nu unchanged.
  encoder    per-PLD token [u_k, rho_k, gamma(tau + w_k), gamma(w_k)] (4 log-spaced Fourier pairs 0.1-4 Hz) -> Linear -> d [24];
             1 pre-norm attention layer (2 heads, FFN 48) with a key mask for padded PLDs; mean + max pool over the
             acquired PLDs -> Linear -> 24.
  FiLM(nu)   MLP 1 -> 16 -> 2 * 2 blocks * 48 (gamma, beta per trunk block); last layer zero = identity at init.
  trunk      Linear(24 + 1 (nu) -> 48); 2 residual blocks: z + gamma * Lin(GELU(Lin(LN(z)))) + beta.
  ATT head   3-component Gaussian mixture density head (hidden 32): pi_r (softmax; supervised by the regime CE
             decay / inflow / no arrival), mu_r = 0.1 + 4 sigmoid, log sigma_r^2 = -9 + 11 sigmoid (smooth clamp to
             [-9, 2]). ATT = sum pi mu, att_var = mixture variance, flag = pi_decay + pi_none.
  CBF head   log CBF_1 = s - g + r + log(6000 lambda / 2 alpha); g from [h, ATT, pi, nu, protocol descriptor]
             (hidden 32), which also gives the 2-component mixture on log CBF (as E73 but on log CBF so that the CBF
             scale equivariance is exact): component 1 = (log CBF_1, v1), component 2 = (log CBF_1 + offset, v2),
             weight logits (0, z - 2); v_r = exp(-9 + 11 sigmoid) + (dg/dATT)^2 att_var (ATT variance propagated, as
             KIRA-S). r = linear map of the PLD-sorted u (zero init). o['cbf'] = mixture mean sum w exp(m + v / 2).
  aux head   training only: log sigma(ybar) = s + Linear(48 -> 1)(h) (scale-equivariant form of the true simulator
             noise SD of the averaged signal, sigma_pwi / sqrt(N)).
Outputs also the log(CBF + 1) moments (delta method per component, then mixture moments) for the distillation loss and
the calibration tables.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "signal"))
import sig_common as sc  # noqa: E402,F401,I001  (envguard first)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

import model as M  # noqa: E402
import physics as ph  # noqa: E402

KMAX = M.KMAX
DD = 2 * KMAX + 2
EPS = M.EPS
LOGC = math.log(ph.CBF_CONST)
RHO_CLAMP = (-6.0, 3.0)
LV_LO, LV_HI = -9.0, 2.0
EXP_MAX = 20.0


def lv_map(x: Tensor) -> Tensor:
    return LV_LO + (LV_HI - LV_LO) * torch.sigmoid(x)


class LiteEncoder(nn.Module):
    """PLD tokens -> 1 pre-norm attention layer over the acquired PLDs -> mean / max pool -> e [M, d]."""

    def __init__(self, d: int = 24, heads: int = 2, ff: int = 48, layers: int = 1, nf: int = 4):
        super().__init__()
        assert d % heads == 0
        self.d, self.heads, self.nf = d, heads, nf
        self.inp = nn.Linear(2 + 4 * nf, d)
        self.layers = nn.ModuleList([nn.ModuleDict(dict(
            ln1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d), out=nn.Linear(d, d),
            ln2=nn.LayerNorm(d), ff1=nn.Linear(d, ff), ff2=nn.Linear(ff, d))) for _ in range(layers)])
        self.pool = nn.Linear(2 * d, d)

    def forward(self, u: Tensor, rho: Tensor, plds: Tensor, tau: float, kmask: Tensor) -> Tensor:
        Mn, K = u.shape
        d, H = self.d, self.heads
        dh = d // H
        tf = torch.cat([M.fourier(tau + plds, self.nf), M.fourier(plds, self.nf)], -1)        # [K, 4 nf]
        W = self.inp.weight                                                                   # [d, 2 + 4 nf]
        x = u[..., None] * W[:, 0] + rho[..., None] * W[:, 1] + (tf @ W[:, 2:].t() + self.inp.bias)[None]   # [M, K, d]
        km = kmask.reshape(-1, K)                                                             # [1 or M, K] bool
        kbias = torch.zeros(km.shape, device=u.device, dtype=x.dtype).masked_fill(~km, float("-inf"))
        for L in self.layers:
            h = L["ln1"](x)
            q, k, v = L["qkv"](h).reshape(Mn, K, 3, H, dh).permute(2, 0, 3, 1, 4)           # [M, H, K, dh] each
            sc_ = (q @ k.transpose(-1, -2)) / math.sqrt(dh) + kbias[:, None, None, :]
            a = torch.softmax(sc_, -1) @ v                                                    # [M, H, K, dh]
            x = x + L["out"](a.transpose(1, 2).reshape(Mn, K, d))
            x = x + L["ff2"](F.gelu(L["ff1"](L["ln2"](x))))
        m = km[..., None].to(x.dtype)
        mean = (x * m).sum(1) / m.sum(1)
        mx = x.masked_fill(~km[..., None], float("-inf")).max(1).values
        return self.pool(torch.cat([mean, mx], -1))


class NuFiLM(nn.Module):
    """nu -> (gamma, beta) for each trunk block; identity at init."""

    def __init__(self, hidden: int = 16, blocks: int = 2, c: int = 48):
        super().__init__()
        self.blocks, self.c = blocks, c
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Linear(hidden, 2 * blocks * c))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, nu: Tensor) -> tuple[Tensor, Tensor]:
        o = self.net(nu).reshape(-1, self.blocks, 2, self.c)
        return 1.0 + o[:, :, 0], o[:, :, 1]


class FiLMBlock(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.ln, self.f1, self.f2 = nn.LayerNorm(w), nn.Linear(w, w), nn.Linear(w, w)

    def forward(self, z: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        return z + gamma * self.f2(F.gelu(self.f1(self.ln(z)))) + beta


def log1p_moments(m: Tensor, v: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """log(CBF + 1) mean / variance of a log-CBF Gaussian mixture (delta method per component, then mixture moments)."""
    m1 = F.softplus(m)
    v1 = v * torch.sigmoid(m) ** 2
    mean = (w * m1).sum(1)
    var = (w * (v1 + m1 ** 2)).sum(1) - mean ** 2
    return mean, var.clamp(min=1e-6)


class KiraLite(nn.Module):
    def __init__(self, d: int = 24, heads: int = 2, ff: int = 48, layers: int = 1, nf: int = 4, width: int = 48,
                 blocks: int = 2, film_hidden: int = 16, att_hidden: int = 32, g_hidden: int = 32):
        super().__init__()
        self.enc = LiteEncoder(d=d, heads=heads, ff=ff, layers=layers, nf=nf)
        self.film = NuFiLM(hidden=film_hidden, blocks=blocks, c=width)
        self.trunk_in = nn.Linear(d + 1, width)
        self.blocks = nn.ModuleList([FiLMBlock(width) for _ in range(blocks)])
        self.att_head = nn.Sequential(nn.Linear(width, att_hidden), nn.GELU(), nn.Linear(att_hidden, 9))
        self.g = nn.Sequential(nn.Linear(width + 1 + 3 + 1 + DD, g_hidden), nn.GELU(), nn.Linear(g_hidden, 5))
        nn.init.zeros_(self.g[-1].weight[2:])                # offset, lv2, weight logit of component 2 start at 0
        nn.init.zeros_(self.g[-1].bias[2:])
        self.r = nn.Linear(KMAX, 1)
        nn.init.zeros_(self.r.weight)
        nn.init.zeros_(self.r.bias)
        self.aux = nn.Linear(width, 1)

    # ------------------------------------------------------------------ helpers
    def _gout(self, h, att, pi, nu, desc):
        return self.g(torch.cat([h, att[:, None], pi, nu, desc.to(h.dtype)], 1))

    def resynth(self, o: dict, w: Tensor) -> Tensor:
        return ph.buxton(o["cbf"][:, None], o["att"][:, None], w[None])

    # ------------------------------------------------------------------ forward
    def forward(self, ybar: Tensor, sig: Tensor, plds: Tensor, kmask: Tensor | None = None, n_avg=4.0) -> dict:
        """ybar, sig [M, K] (sigma_hat after the usual floors), plds [K], kmask [1 or M, K] bool (True = acquired)."""
        Mn, K = ybar.shape
        dev = ybar.device
        if kmask is None:
            kmask = torch.ones(1, K, dtype=torch.bool, device=dev)
        kmask = kmask.reshape(-1, K)
        dt = self.trunk_in.weight.dtype                                                # float32 (float64 in tests)
        plds = plds.reshape(K).to(dt)
        y, s_in = ybar.to(dt), sig.to(dt)
        m = kmask.to(dt)
        nk = m.sum(1, keepdim=True)
        norm = torch.sqrt((y ** 2 * m).sum(1, keepdim=True)) + EPS                    # [M, 1] (equal weights)
        spool = torch.sqrt((s_in ** 2 * m).sum(1, keepdim=True) / nk)                 # [M, 1]
        s = torch.log(norm)[:, 0]
        u = y / norm * m
        nu = torch.log(spool / norm + EPS).clamp(*RHO_CLAMP)                          # [M, 1]
        rho = nu.expand(Mn, K) * m
        e = self.enc(u, rho, plds, ph.TAU, kmask)
        gam, bet = self.film(nu)
        z = self.trunk_in(torch.cat([e, nu], 1))
        for i, b in enumerate(self.blocks):
            z = b(z, gam[:, i], bet[:, i])
        h = z
        # ATT mixture density head
        a = self.att_head(h)
        logits = a[:, 0:3]
        pi = torch.softmax(logits, 1)
        mu = 0.1 + 4.0 * torch.sigmoid(a[:, 3:6])
        lv = lv_map(a[:, 6:9])
        att = (pi * mu).sum(1)
        att_var = ((pi * (lv.exp() + mu ** 2)).sum(1) - att ** 2).clamp(min=1e-8)
        # protocol descriptor (sorted PLDs + mask, tau, log N)
        pl1, km1 = plds[None].expand(kmask.shape[0], K), kmask
        if torch.is_tensor(n_avg) and n_avg.dim() > 0:
            desc = M.protocol_descriptor(pl1[:1], km1[:1], torch.full((1,), ph.TAU, device=dev), torch.ones(1, device=dev))
            desc = desc.expand(Mn, -1).clone()
            desc[:, -1] = torch.log(n_avg.to(desc.dtype))
        else:
            desc = M.protocol_descriptor(pl1, km1, torch.full((pl1.shape[0],), ph.TAU, device=dev),
                                         torch.full((pl1.shape[0],), float(n_avg), device=dev)).expand(Mn, -1)
        # CBF head
        go = self._gout(h, att, pi, nu, desc)
        with torch.no_grad():
            dg = (self._gout(h, att + 0.01, pi, nu, desc)[:, 0] - go[:, 0]) / 0.01
        order = plds[None].expand(Mn, K).masked_fill(~kmask, float("inf")).argsort(1)
        us = u.gather(1, order)
        if K < KMAX:
            us = F.pad(us, (0, KMAX - K))
        r = self.r(us)[:, 0]
        lc1 = s - go[:, 0] + r + LOGC
        prop = dg ** 2 * att_var
        v1 = lv_map(go[:, 1]).exp() + prop
        v2 = lv_map(go[:, 3]).exp() + prop
        mm = torch.stack([lc1, lc1 + go[:, 2]], 1)
        vv = torch.stack([v1, v2], 1).clamp(min=1e-6)
        lg = torch.stack([torch.zeros_like(go[:, 4]), go[:, 4] - 2.0], 1)        # component 2 starts at weight 0.12
        pw = torch.softmax(lg, 1)
        ex = torch.exp((mm + 0.5 * vv).clamp(max=EXP_MAX))          # safety clamp only (CBF > 4.8e8)
        cbf = (pw * ex).sum(1)
        cbf_var = ((pw * ex ** 2 * torch.expm1(vv.clamp(max=8.0))).sum(1) + (pw * ex ** 2).sum(1) - cbf ** 2).clamp(min=0)
        lc_mu, lc_var = log1p_moments(mm, vv, pw)
        log_sigma = s + self.aux(h)[:, 0]
        return dict(pi=pi, router_logits=logits, mu=mu, logvar=lv, att=att, att_var=att_var, flag=pi[:, 0] + pi[:, 2],
                    log_cbf=lc1, mix_m=mm, mix_v=vv, mix_logit=lg, cbf=cbf, cbf_var=cbf_var, lc_mu=lc_mu, lc_var=lc_var,
                    log_sigma=log_sigma, s=s, nu=nu[:, 0], norm=norm[:, 0])


def param_report(net: KiraLite) -> dict:
    groups = dict(encoder=net.enc, film=net.film, trunk=[net.trunk_in, net.blocks], att_head=net.att_head,
                  cbf_g=net.g, r=net.r, aux_train_only=net.aux)
    out = {}
    for k, mods in groups.items():
        mods = mods if isinstance(mods, list) else [mods]
        out[k] = sum(p.numel() for mm in mods for p in mm.parameters())
    out["total"] = sum(p.numel() for p in net.parameters())
    out["inference"] = out["total"] - out["aux_train_only"]
    assert sum(v for k, v in out.items() if k not in ("total", "inference")) == out["total"]
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(param_report(KiraLite()), indent=1))
