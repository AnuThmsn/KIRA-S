"""KIRA-Lite-2D without a noise input (LK2D-NB; user brief 2026-12-16). Subclass of model_lite2d.KiraLite2D; nothing in
model_lite2d.py is changed. Identical to lite2d_3 in every respect except that NO input depends on sigma_hat
(x["sig"] and x["w"] are never read, so changing them cannot change any output).

Every use of sigma_hat in KiraLite2D at inference, and how it is removed here:
  1. M1 token input rho_k = log(sigma_pool / ||y|| + eps): dropped. The token encoder's input layer takes
     [u_k, gamma(tau + w_k), gamma(w_k)] (1 + 4 nf = 17 inputs instead of 18).
  2. FiLM input nu (per-slice tissue-weighted mean of rho): dropped. FiLM takes the protocol descriptor only (14 inputs:
     sorted PLDs, mask, tau, log n_avg) and is per patch (broadcast over slices; slices stay independent).
  3. M4 ATT head input channel rc = clamp(rho): dropped. Head = 1x1 (C -> 32) -> GELU -> 1x1 (32 -> 9).
  Not sigma_hat (kept): M2 s = log||y||, u = y / ||y|| (signal only); protocol descriptor (n_avg is a protocol setting,
  not a noise estimate); the CBF stream (PLD-sorted u, pv, m0rel), g, r and the CBF variance head (h, f).
  preprocess.finish still computes sig and w = 1 / sig^2 for the batch dict, but the model reads neither.
Training-only (not model inputs; train.py unchanged): the M6 re-synthesis loss weights residuals by the simulator's TRUE
single-average noise SD (batch["sigma_pwi1"]); train.validate builds the same weight from the val set's sigma_hat for
the validation loss (selection only). Router CE, ATT / CBF NLL and the edge loss use no sigma.
The CBF and ATT SD heads are unchanged and now learn the noise level from the data.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import model as M
import model_lite2d as L
import physics as ph


class TokenEncoderNB(L.LiteTokenEncoder):
    """LiteTokenEncoder with input [u, Fourier(tau + w), Fourier(w)] (no rho)."""

    def __init__(self, d: int = 24, heads: int = 2, ff: int = 48, nf: int = 4, attn: str = "einsum"):
        super().__init__(d, heads, ff, nf, attn)
        self.inp = nn.Linear(1 + 4 * nf, d)

    def forward(self, u: Tensor, plds: Tensor, tau: Tensor, kmask: Tensor, attn: str | None = None) -> Tensor:
        mode = attn or self.attn
        B, K, Z, Y, X = u.shape
        V = Z * Y * X
        d, H = self.d, self.heads
        tfeat = torch.cat([M.fourier(tau[:, None] + plds, self.nf), M.fourier(plds, self.nf)], -1)    # [B, K, 4 nf]
        W = self.inp.weight
        bias = tfeat @ W[:, 1:].t() + self.inp.bias                                                   # [B, K, d]
        x = u.reshape(B, K, V, 1) * W[:, 0] + bias[:, :, None]
        x = x.permute(0, 2, 1, 3).reshape(B * V, K, d)
        km = kmask[:, None, :].expand(B, V, K).reshape(B * V, K)
        kt = K
        if mode == "pad4" and K % 4 != 0:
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


class FiLMNB(L.SliceFiLM):
    """Protocol descriptor only -> gamma, beta [B, blocks, C, Z] (same for every slice); identity at init."""

    def __init__(self, hidden: int = 16, blocks: int = 3, c: int = 32):
        super().__init__(din=L.DD, hidden=hidden, blocks=blocks, c=c)

    def forward(self, desc: Tensor, Z: int) -> tuple[Tensor, Tensor]:
        B = desc.shape[0]
        o = self.net(desc).reshape(B, self.blocks, 2, self.c, 1).expand(-1, -1, -1, -1, Z)
        return 1.0 + o[:, :, 0], o[:, :, 1]


class KiraLite2DNB(L.KiraLite2D):
    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        a = dict((cfg or {}).get("arch", {}))
        c = self.c
        self.m1 = TokenEncoderNB(d=int(a.get("d", 24)), heads=2, ff=48, nf=4, attn=a.get("attn", "einsum"))
        self.film = FiLMNB(hidden=int(a.get("film_hidden", 16)), blocks=self.nblocks, c=c)
        ah = int(a.get("att_hidden", 32))
        self.att_head = nn.Sequential(M.conv1(c, ah), nn.GELU(), M.conv1(ah, 9))

    def forward(self, x: dict, attn: str | None = None) -> dict:
        ybar, kmask = x["ybar"].float(), x["kmask"]                 # x["sig"], x["w"] are never read
        pv, m0rel = x["pv"].float(), x["m0rel"].float()
        B, K, Z, Y, X = ybar.shape
        with torch.autocast("cuda", enabled=False):
            m = kmask[:, :, None, None, None].float()
            norm = torch.sqrt((ybar ** 2 * m).sum(1, keepdim=True)) + L.EPS                    # [B, 1, Z, Y, X]
            u = ybar / norm * m
            s = torch.log(norm[:, 0])
        e = self.m1(u, x["plds"], x["tau"], kmask, attn)
        desc = M.protocol_descriptor(x["plds"], kmask, x["tau"], x["n_avg"])
        gam, bet = self.film(desc, Z)
        h = self.stem(torch.cat([e, pv.to(e.dtype)], 1))
        for i, b in enumerate(self.blocks):
            h = b(h, pv.to(h.dtype), gam[:, i], bet[:, i])
        a = self.att_head(h).float()
        logits = a[:, 0:3]
        pi = torch.softmax(logits, 1)
        mu = 0.1 + 4.0 * torch.sigmoid(a[:, 3:6])
        lv = -9.0 + 11.0 * torch.sigmoid(a[:, 6:9])
        att = (pi * mu).sum(1)
        att_var = (pi * (lv.exp() + (mu - att[:, None]) ** 2)).sum(1).clamp(min=1e-8)
        o = dict(pi=pi, router_logits=logits, mu=mu, logvar=lv, att=att, att_var=att_var, flag=pi[:, 0] + pi[:, 2])
        order = x["plds"].masked_fill(~kmask, float("inf")).argsort(1)
        us = torch.gather(u, 1, order[:, :, None, None, None].expand_as(u))
        if K < L.KMAX:
            us = F.pad(us, (0, 0, 0, 0, 0, 0, 0, L.KMAX - K))
        f = self.cbf_stream(torch.cat([us, pv, m0rel[:, None]], 1))
        desc_map = desc[:, :, None, None, None].expand(-1, -1, Z, Y, X)
        with torch.autocast("cuda", enabled=False):
            hf = h.float()
            g0 = self._g(hf, att, pi, desc_map)
            with torch.no_grad():
                dg = (self._g(hf, att + 0.01, pi, desc_map) - g0) / 0.01
            r = self.r(f.float()).float()[:, 0]
            log_cbf = s - torch.log(m0rel.clamp(min=L.EPS)) - g0 + r + math.log(ph.CBF_CONST)
            lv_c = -9.0 + 11.0 * torch.sigmoid(self.cbf_var(torch.cat([hf, f.float()], 1))[:, 0])
            var_log_cbf = lv_c.exp() + dg ** 2 * att_var
        o.update(log_cbf=log_cbf, cbf=log_cbf.exp(), logvar_cbf=lv_c, var_log_cbf=var_log_cbf,
                 c=torch.zeros(B, 4, Z, Y, X, device=ybar.device), norm=norm[:, 0], s=s, h=h)
        return o


def param_report(m: KiraLite2DNB) -> dict[str, int]:
    return L.param_report(m)


if __name__ == "__main__":
    import json
    print(json.dumps(param_report(KiraLite2DNB()), indent=1))
    print("lite2d_3:", json.dumps(L.param_report(L.KiraLite2D())))
