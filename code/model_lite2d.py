"""KIRA-Lite-2D (LK2D; docs/KIRA-Lite-2D_Prompt.md): the KIRA spatial design with KIRA-Lite's lessons, 3 PLDs, in-plane
(1, k, k) kernels only, <= 40,000 inference parameters. New module: model.py is imported, nothing in it is changed.

Inputs and outputs = KiraNet (model.py): x = dict(ybar, sig, w, plds, kmask, tau, n_avg, pv, m0rel) with ybar / sig
[B, K, Z, Y, X]; the output dict has the keys losses.total and the evaluation use (pi, router_logits, mu, logvar, att,
att_var, flag, log_cbf, cbf, logvar_cbf, var_log_cbf, c, norm, s, h) and resynth(o, m0rel, w) is KiraNet's re-synthesis
with the residual basis off (kira3_fix: residual_basis false).

Blocks (defaults):
  M2     no weights. sigma_hat pooled over the acquired PLDs per voxel (sigma_pool^2 = mean_k sigma_hat_k^2, E71a2), so the
         M2 weights are equal: s = log||y||, u = y / ||y||, rho = log(sigma_pool / ||y|| + eps) on every token. fp32.
  M1     KIRA-Lite token encoder: d 24, 1 pre-norm attention layer, 2 heads, FFN 48, 4 Fourier pairs, mean + max pool.
         attn = 'einsum' (KiraNet's explicit attention) | 'pad4' (token axis padded 3 -> 4 with a masked dummy token)
         | 'sdpa' (F.scaled_dot_product_attention, boolean mask) | 'bcast' (scores and mixing by broadcast multiply-sum,
         no bmm). All four are the same function (unit test); the fastest is chosen by profiling.
  FiLM   [protocol descriptor (14), nu] -> 16 -> 2 x 3 blocks x C; nu = per-slice tissue-weighted mean of rho
         (weights pv_GM + pv_WM + 1e-3; clamped [-6, 3]), so FiLM is per (patch, slice) and slices stay independent.
         Last layer zero = identity at init.
  M3     stem 1x1 (24 + 3 -> C); 3 blocks: depthwise (1, 7, 7) conv (replicate pad), channel norm, MLP C -> r C -> C (1x1),
         FiLM, tissue (pv) gate; residual. C = 32, r = 2.
  M4     3-component Gaussian mixture ATT head on [h, rho]: 1x1 (C + 1 -> 32) -> GELU -> 1x1 (32 -> 9); pi = softmax
         (router_logits, supervised by the regime CE as in KIRA), mu = 0.1 + 4 sigmoid, log var in [-9, 2].
  M5     log CBF = s - log m0rel - g + r + log(6000 lambda / 2 alpha) (exact scale equivariance); CBF stream = two (1, 3, 3)
         convs x 12 on [PLD-sorted u padded to 6, pv, m0rel]; g: 1x1 ([h, ATT, pi, descriptor] -> 48 -> 1); r: 1x1
         (12 -> 16 -> 1, zero init); Gaussian log-CBF variance exp(lv) + (dg/dATT)^2 att_var, lv from 1x1 ([h, f] -> 16 -> 1).
         Point estimate CBF = exp(log CBF) (the median of the log-normal, as KIRA; not exp(m + v/2)).
  M6     Buxton re-synthesis (in train.forward_loss: acquired + dense PLDs >= the first PLD); residual basis off: c = 0,
         no parameters.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import model as M
import physics as ph

KMAX = M.KMAX
EPS = M.EPS
DD = 2 * KMAX + 2
RHO_CLAMP = (-6.0, 3.0)
ATTN_MODES = ("einsum", "pad4", "sdpa", "bcast")


class LiteTokenEncoder(nn.Module):
    """KIRA-Lite encoder on [B, K, Z, Y, X] voxel tokens -> e [B, d, Z, Y, X]."""

    def __init__(self, d: int = 24, heads: int = 2, ff: int = 48, nf: int = 4, attn: str = "einsum"):
        super().__init__()
        assert d % heads == 0 and attn in ATTN_MODES
        self.d, self.heads, self.nf, self.attn = d, heads, nf, attn
        self.inp = nn.Linear(2 + 4 * nf, d)
        self.ln1, self.qkv, self.out = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln2, self.ff1, self.ff2 = nn.LayerNorm(d), nn.Linear(d, ff), nn.Linear(ff, d)
        self.pool = nn.Linear(2 * d, d)

    def _attend(self, q: Tensor, k: Tensor, v: Tensor, km: Tensor, mode: str) -> Tensor:
        """q, k, v [N, H, K, dh]; km [N, K] bool (True = acquired) -> [N, H, K, dh]."""
        scale = q.shape[-1] ** -0.5
        if mode == "sdpa":
            return F.scaled_dot_product_attention(q, k, v, attn_mask=km[:, None, None, :])
        if mode == "bcast":
            sc = (q[:, :, :, None, :] * k[:, :, None, :, :]).sum(-1) * scale             # [N, H, Kq, Kk]
            sc = sc.float().masked_fill(~km[:, None, None, :], float("-inf"))
            p = torch.softmax(sc, -1).to(v.dtype)
            return (p[..., None] * v[:, :, None, :, :]).sum(-2)
        sc = torch.einsum("nhqd,nhkd->nhqk", q, k) * scale
        sc = sc.float().masked_fill(~km[:, None, None, :], float("-inf"))
        return torch.einsum("nhqk,nhkd->nhqd", torch.softmax(sc, -1).to(v.dtype), v)

    def forward(self, u: Tensor, rho: Tensor, plds: Tensor, tau: Tensor, kmask: Tensor, attn: str | None = None) -> Tensor:
        mode = attn or self.attn
        B, K, Z, Y, X = u.shape
        V = Z * Y * X
        d, H = self.d, self.heads
        tfeat = torch.cat([M.fourier(tau[:, None] + plds, self.nf), M.fourier(plds, self.nf)], -1)    # [B, K, 4 nf]
        W = self.inp.weight
        bias = tfeat @ W[:, 2:].t() + self.inp.bias                                                   # [B, K, d]
        x = (u.reshape(B, K, V, 1) * W[:, 0] + rho.reshape(B, K, V, 1) * W[:, 1]) + bias[:, :, None]
        x = x.permute(0, 2, 1, 3).reshape(B * V, K, d)
        km = kmask[:, None, :].expand(B, V, K).reshape(B * V, K)
        kt = K
        if mode == "pad4" and K % 4 != 0:                     # masked dummy token(s): identical outputs for real tokens
            kt = 4 * math.ceil(K / 4)
            x = F.pad(x, (0, 0, 0, kt - K))
            km = F.pad(km, (0, kt - K), value=False)
        h = self.ln1(x)
        q, k, v = self.qkv(h).reshape(B * V, kt, 3, H, d // H).permute(2, 0, 3, 1, 4)
        a = self._attend(q, k, v, km, "einsum" if mode == "pad4" else mode)
        x = x + self.out(a.transpose(1, 2).reshape(B * V, kt, d))
        x = x + self.ff2(F.gelu(self.ff1(self.ln2(x))))
        m = km[..., None].to(x.dtype)
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        mx = x.masked_fill(~km[..., None], float("-inf")).amax(1)
        e = self.pool(torch.cat([mean, mx], -1))
        return e.reshape(B, V, d).permute(0, 2, 1).reshape(B, d, Z, Y, X)


class SliceFiLM(nn.Module):
    """[descriptor, nu] per (patch, slice) -> gamma, beta [B, blocks, C, Z]; identity at init."""

    def __init__(self, din: int = DD + 1, hidden: int = 16, blocks: int = 3, c: int = 32):
        super().__init__()
        self.blocks, self.c = blocks, c
        self.net = nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Linear(hidden, 2 * blocks * c))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, desc: Tensor, nu: Tensor) -> tuple[Tensor, Tensor]:
        B, Z = nu.shape
        inp = torch.cat([desc[:, None].expand(B, Z, -1), nu[..., None]], -1)                 # [B, Z, din]
        o = self.net(inp).reshape(B, Z, self.blocks, 2, self.c).permute(0, 2, 3, 4, 1)          # [B, blocks, 2, C, Z]
        return 1.0 + o[:, :, 0], o[:, :, 1]


class LiteATTBlock(nn.Module):
    def __init__(self, c: int = 32, k: int = 7, ratio: int = 2):
        super().__init__()
        self.dw = M.PConv3d(c, c, (1, k, k), groups=c)
        self.norm = M.ChannelNorm(c)
        self.mlp = nn.Sequential(M.conv1(c, ratio * c), nn.GELU(), M.conv1(ratio * c, c))
        self.gate = M.conv1(3, c)

    def forward(self, z: Tensor, pv: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        h = self.mlp(self.norm(self.dw(z)))
        h = gamma[..., None, None] * h + beta[..., None, None]                                 # gamma [B, C, Z]
        return z + torch.sigmoid(self.gate(pv)) * h


class KiraLite2D(nn.Module):
    def __init__(self, cfg: dict | None = None):
        super().__init__()
        a = dict((cfg or {}).get("arch", {}))
        c = int(a.get("c", 32))
        self.c = c
        self.nblocks = int(a.get("blocks", 3))
        ratio = int(a.get("mlp_ratio", 2))
        kk = int(a.get("m3_k", 7))
        cf = int(a.get("cbf_ch", 12))
        d = int(a.get("d", 24))
        self.m1 = LiteTokenEncoder(d=d, heads=2, ff=48, nf=4, attn=a.get("attn", "einsum"))
        self.film = SliceFiLM(hidden=int(a.get("film_hidden", 16)), blocks=self.nblocks, c=c)
        self.stem = M.conv1(d + 3, c)
        self.blocks = nn.ModuleList([LiteATTBlock(c, kk, ratio) for _ in range(self.nblocks)])
        ah = int(a.get("att_hidden", 32))
        self.att_head = nn.Sequential(M.conv1(c + 1, ah), nn.GELU(), M.conv1(ah, 9))
        self.cbf_stream = nn.Sequential(M.PConv3d(KMAX + 3 + 1, cf, (1, 3, 3)), nn.GELU(), M.PConv3d(cf, cf, (1, 3, 3)), nn.GELU())
        gh = int(a.get("g_hidden", 48))
        self.g = nn.Sequential(M.conv1(c + 1 + 3 + DD, gh), nn.GELU(), M.conv1(gh, 1))
        rh = int(a.get("r_hidden", 16))
        self.r = nn.Sequential(M.conv1(cf, rh), nn.GELU(), M.conv1(rh, 1))
        nn.init.zeros_(self.r[-1].weight)
        nn.init.zeros_(self.r[-1].bias)
        self.cbf_var = nn.Sequential(M.conv1(c + cf, int(a.get("var_hidden", 16))), nn.GELU(), M.conv1(int(a.get("var_hidden", 16)), 1))

    def _g(self, h, att, pi, desc_map):
        return self.g(torch.cat([h, att[:, None], pi, desc_map], 1).to(h.dtype)).float()[:, 0]

    def forward(self, x: dict, attn: str | None = None) -> dict:
        ybar, sig, kmask = x["ybar"].float(), x["sig"].float(), x["kmask"]
        pv, m0rel = x["pv"].float(), x["m0rel"].float()
        B, K, Z, Y, X = ybar.shape
        with torch.autocast("cuda", enabled=False):
            m = kmask[:, :, None, None, None].float()
            nk = m.sum(1, keepdim=True)
            norm = torch.sqrt((ybar ** 2 * m).sum(1, keepdim=True)) + EPS                      # [B, 1, Z, Y, X]
            spool = torch.sqrt((sig ** 2 * m).sum(1, keepdim=True) / nk)
            u = ybar / norm * m
            rho1 = torch.log(spool / norm + EPS)                                                # [B, 1, Z, Y, X]
            rho = rho1 * m
            s = torch.log(norm[:, 0])
            wt = pv[:, 0] + pv[:, 1] + 1e-3                                                     # [B, Z, Y, X]
            nu = ((rho1[:, 0] * wt).sum((2, 3)) / wt.sum((2, 3))).clamp(*RHO_CLAMP)             # [B, Z]
        e = self.m1(u, rho, x["plds"], x["tau"], kmask, attn)
        desc = M.protocol_descriptor(x["plds"], kmask, x["tau"], x["n_avg"])
        gam, bet = self.film(desc, nu)
        h = self.stem(torch.cat([e, pv.to(e.dtype)], 1))
        for i, b in enumerate(self.blocks):
            h = b(h, pv.to(h.dtype), gam[:, i], bet[:, i])
        rc = rho1.clamp(*RHO_CLAMP)
        a = self.att_head(torch.cat([h, rc.to(h.dtype)], 1)).float()
        logits = a[:, 0:3]
        pi = torch.softmax(logits, 1)
        mu = 0.1 + 4.0 * torch.sigmoid(a[:, 3:6])
        lv = -9.0 + 11.0 * torch.sigmoid(a[:, 6:9])
        att = (pi * mu).sum(1)
        att_var = (pi * (lv.exp() + (mu - att[:, None]) ** 2)).sum(1).clamp(min=1e-8)      # centred (stable in fp32)
        o = dict(pi=pi, router_logits=logits, mu=mu, logvar=lv, att=att, att_var=att_var, flag=pi[:, 0] + pi[:, 2])
        order = x["plds"].masked_fill(~kmask, float("inf")).argsort(1)
        us = torch.gather(u, 1, order[:, :, None, None, None].expand_as(u))
        if K < KMAX:
            us = F.pad(us, (0, 0, 0, 0, 0, 0, 0, KMAX - K))
        f = self.cbf_stream(torch.cat([us, pv, m0rel[:, None]], 1))
        desc_map = desc[:, :, None, None, None].expand(-1, -1, Z, Y, X)
        with torch.autocast("cuda", enabled=False):
            hf = h.float()
            g0 = self._g(hf, att, pi, desc_map)
            with torch.no_grad():
                dg = (self._g(hf, att + 0.01, pi, desc_map) - g0) / 0.01
            r = self.r(f.float()).float()[:, 0]
            log_cbf = s - torch.log(m0rel.clamp(min=EPS)) - g0 + r + math.log(ph.CBF_CONST)
            lv_c = -9.0 + 11.0 * torch.sigmoid(self.cbf_var(torch.cat([hf, f.float()], 1))[:, 0])
            var_log_cbf = lv_c.exp() + dg ** 2 * att_var
        o.update(log_cbf=log_cbf, cbf=log_cbf.exp(), logvar_cbf=lv_c, var_log_cbf=var_log_cbf,
                 c=torch.zeros(B, 4, Z, Y, X, device=ybar.device), norm=norm[:, 0], s=s, h=h, nu=nu)
        return o

    def resynth(self, o: dict, m0rel: Tensor, w: Tensor) -> Tensor:
        """yhat(w) for w [B, P] -> [B, P, Z, Y, X] (normalised units), fp32; residual basis off (as kira3_fix)."""
        with torch.autocast("cuda", enabled=False):
            wv = w[:, :, None, None, None].float()
            return m0rel[:, None].float() * ph.buxton(o["cbf"][:, None].float(), o["att"][:, None].float(), wv)

    def set_basis(self, path) -> None:      # interface parity with KiraNet; the residual basis is off in LK2D
        return None


def param_report(m: KiraLite2D) -> dict[str, int]:
    groups = dict(M1=m.m1, FiLM=m.film, M3=nn.ModuleList([m.stem, m.blocks]), M4=m.att_head,
                  M5=nn.ModuleList([m.cbf_stream, m.g, m.r, m.cbf_var]))
    rep = {k: sum(p.numel() for p in v.parameters()) for k, v in groups.items()}
    rep["M6"] = 0
    rep["total"] = sum(p.numel() for p in m.parameters())
    rep["inference"] = rep["total"]
    assert sum(v for k, v in rep.items() if k not in ("total", "inference")) == rep["total"]
    return rep


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    print(json.dumps(param_report(KiraLite2D()), indent=1))
