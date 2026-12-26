"""KIRA-NB simplification flags (PREREG Amendment 7). New module: model_lite2d.py / model_lite2d_nb.py are imported, nothing in
them is changed. With every flag at its default the model is KIRA-NB (KiraLite2DNB) exactly: KiraLite2DNB.__init__ runs first and
unchanged (same modules, same creation order, so a seed gives the same initial weights), existing checkpoints load with
strict=True, and the forward pass runs the same operations (bit-identical; code/kim_compare/nbs_check.py).

arch flags (defaults first; selected with arch.nbs: true, which only switches the builder to this class):
  film         true | false     S1: no FiLM (blocks get gamma = 1, beta = 0; the FiLM MLP is removed)
  att_mix      3 | 1            S2: single-Gaussian ATT head (mu, log-variance; no pi, no router); flag = predicted ATT SD.
                                g gets [h, ATT, d] (there is no pi). Training: lam.router 0 (router_logits are constant zeros).
  blocks       3 | 2            S3: M3 depth (existing key of KiraLite2D)
  cbf_stream   true | false     S4: no CBF stream: r = MLP(h), CBF variance from h only
  g_mode       full | h_att     S5: g([h, ATT]) without pi and protocol descriptor
  token_mixer  attn | none      S7: attention residual branch removed (Deep Sets: per-token linear, FFN, mean + max pool kept)
  heads        2 | 1            S8: M1 attention heads (d = 24, QKV width unchanged)
  (S6, no edge loss, is the training key lam.grad: 0 and needs no model flag.)
Modules that a flag changes are replaced after KiraLite2DNB.__init__, so only those modules differ from a default model.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

import model as M  # noqa: E402
import model_lite2d as L  # noqa: E402
import model_lite2d_nb as NB  # noqa: E402
import physics as ph  # noqa: E402


class TokenEncoderS(NB.TokenEncoderNB):
    """TokenEncoderNB with a heads setting and an optional removal of the attention residual branch (mixer = none)."""

    def __init__(self, d: int = 24, heads: int = 2, ff: int = 48, nf: int = 4, attn: str = "einsum", mixer: str = "attn"):
        super().__init__(d, heads, ff, nf, attn)
        assert mixer in ("attn", "none") and d % heads == 0
        self.mixer = mixer
        if mixer == "none":
            del self.ln1, self.qkv, self.out

    def forward(self, u: Tensor, plds: Tensor, tau: Tensor, kmask: Tensor, attn: str | None = None) -> Tensor:
        mode = attn or self.attn
        B, K, Z, Y, X = u.shape
        V = Z * Y * X
        d, H = self.d, self.heads
        tfeat = torch.cat([M.fourier(tau[:, None] + plds, self.nf), M.fourier(plds, self.nf)], -1)
        W = self.inp.weight
        bias = tfeat @ W[:, 1:].t() + self.inp.bias
        x = u.reshape(B, K, V, 1) * W[:, 0] + bias[:, :, None]
        x = x.permute(0, 2, 1, 3).reshape(B * V, K, d)
        km = kmask[:, None, :].expand(B, V, K).reshape(B * V, K)
        kt = K
        if mode == "pad4" and K % 4 != 0:
            kt = 4 * math.ceil(K / 4)
            x = F.pad(x, (0, 0, 0, kt - K))
            km = F.pad(km, (0, kt - K), value=False)
        if self.mixer == "attn":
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


class KiraLite2DNBS(NB.KiraLite2DNB):
    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)                                   # KIRA-NB exactly (all default modules, same order)
        a = dict((cfg or {}).get("arch", {}))
        c = self.c
        d, ah = int(a.get("d", 24)), int(a.get("att_hidden", 32))
        gh, rh, vh = int(a.get("g_hidden", 48)), int(a.get("r_hidden", 16)), int(a.get("var_hidden", 16))
        self.use_film = bool(a.get("film", True))
        self.att_mix = int(a.get("att_mix", 3))
        self.use_cbf_stream = bool(a.get("cbf_stream", True))
        self.g_mode = a.get("g_mode", "full")
        self.heads = int(a.get("heads", 2))
        self.token_mixer = a.get("token_mixer", "attn")
        assert self.att_mix in (1, 3) and self.g_mode in ("full", "h_att") and self.token_mixer in ("attn", "none")
        # ---- flag changes (after every default module)
        if self.heads != 2 or self.token_mixer != "attn":
            self.m1 = TokenEncoderS(d=d, heads=self.heads, ff=48, nf=4, attn=a.get("attn", "einsum"), mixer=self.token_mixer)
        if not self.use_film:
            self.film = None
        if self.att_mix == 1:
            self.att_head = nn.Sequential(M.conv1(c, ah), nn.GELU(), M.conv1(ah, 2))
        if not self.use_cbf_stream:
            self.cbf_stream = None
            self.r = nn.Sequential(M.conv1(c, rh), nn.GELU(), M.conv1(rh, 1))
            nn.init.zeros_(self.r[-1].weight)
            nn.init.zeros_(self.r[-1].bias)
            self.cbf_var = nn.Sequential(M.conv1(c, vh), nn.GELU(), M.conv1(vh, 1))
        if self.g_mode == "h_att":
            self.g = nn.Sequential(M.conv1(c + 1, gh), nn.GELU(), M.conv1(gh, 1))
        elif self.att_mix == 1:
            self.g = nn.Sequential(M.conv1(c + 1 + L.DD, gh), nn.GELU(), M.conv1(gh, 1))

    def _g(self, h, att, pi, desc_map):
        if self.g_mode == "h_att":
            return self.g(torch.cat([h, att[:, None]], 1).to(h.dtype)).float()[:, 0]
        if self.att_mix == 1:
            return self.g(torch.cat([h, att[:, None], desc_map], 1).to(h.dtype)).float()[:, 0]
        return super()._g(h, att, pi, desc_map)

    def forward(self, x: dict, attn: str | None = None) -> dict:
        ybar, kmask = x["ybar"].float(), x["kmask"]                 # x["sig"], x["w"] are never read
        pv, m0rel = x["pv"].float(), x["m0rel"].float()
        B, K, Z, Y, X = ybar.shape
        with torch.autocast("cuda", enabled=False):
            m = kmask[:, :, None, None, None].float()
            norm = torch.sqrt((ybar ** 2 * m).sum(1, keepdim=True)) + L.EPS
            u = ybar / norm * m
            s = torch.log(norm[:, 0])
        e = self.m1(u, x["plds"], x["tau"], kmask, attn)
        desc = M.protocol_descriptor(x["plds"], kmask, x["tau"], x["n_avg"])
        if self.film is not None:
            gam, bet = self.film(desc, Z)
        h = self.stem(torch.cat([e, pv.to(e.dtype)], 1))
        if self.film is None:
            gam = torch.ones(B, self.nblocks, self.c, Z, device=h.device, dtype=h.dtype)
            bet = torch.zeros(B, self.nblocks, self.c, Z, device=h.device, dtype=h.dtype)
        for i, b in enumerate(self.blocks):
            h = b(h, pv.to(h.dtype), gam[:, i], bet[:, i])
        a = self.att_head(h).float()
        if self.att_mix == 3:
            logits = a[:, 0:3]
            pi = torch.softmax(logits, 1)
            mu = 0.1 + 4.0 * torch.sigmoid(a[:, 3:6])
            lv = -9.0 + 11.0 * torch.sigmoid(a[:, 6:9])
            att = (pi * mu).sum(1)
            att_var = (pi * (lv.exp() + (mu - att[:, None]) ** 2)).sum(1).clamp(min=1e-8)
            flag = pi[:, 0] + pi[:, 2]
        else:
            mu = 0.1 + 4.0 * torch.sigmoid(a[:, 0:1])
            lv = -9.0 + 11.0 * torch.sigmoid(a[:, 1:2])
            pi = torch.ones_like(mu)
            logits = torch.zeros(B, 3, Z, Y, X, device=a.device, dtype=a.dtype)   # constant: router loss weight is 0
            att = mu[:, 0]
            att_var = lv.exp()[:, 0].clamp(min=1e-8)
            flag = att_var.sqrt()                                   # predicted ATT SD (s); thresholded on val (Amendment 7)
        o = dict(pi=pi, router_logits=logits, mu=mu, logvar=lv, att=att, att_var=att_var, flag=flag)
        desc_map = desc[:, :, None, None, None].expand(-1, -1, Z, Y, X)
        f = None
        if self.cbf_stream is not None:
            order = x["plds"].masked_fill(~kmask, float("inf")).argsort(1)
            us = torch.gather(u, 1, order[:, :, None, None, None].expand_as(u))
            if K < L.KMAX:
                us = F.pad(us, (0, 0, 0, 0, 0, 0, 0, L.KMAX - K))
            f = self.cbf_stream(torch.cat([us, pv, m0rel[:, None]], 1))
        with torch.autocast("cuda", enabled=False):
            hf = h.float()
            g0 = self._g(hf, att, pi, desc_map)
            with torch.no_grad():
                dg = (self._g(hf, att + 0.01, pi, desc_map) - g0) / 0.01
            if f is not None:
                r = self.r(f.float()).float()[:, 0]
                vin = torch.cat([hf, f.float()], 1)
            else:
                r = self.r(hf).float()[:, 0]
                vin = hf
            log_cbf = s - torch.log(m0rel.clamp(min=L.EPS)) - g0 + r + math.log(ph.CBF_CONST)
            lv_c = -9.0 + 11.0 * torch.sigmoid(self.cbf_var(vin)[:, 0])
            var_log_cbf = lv_c.exp() + dg ** 2 * att_var
        o.update(log_cbf=log_cbf, cbf=log_cbf.exp(), logvar_cbf=lv_c, var_log_cbf=var_log_cbf,
                 c=torch.zeros(B, 4, Z, Y, X, device=ybar.device), norm=norm[:, 0], s=s, h=h)
        return o


def param_report(m: KiraLite2DNBS) -> dict[str, int]:
    def n(*mods):
        return sum(p.numel() for mm in mods if mm is not None for p in mm.parameters())
    rep = dict(M1=n(m.m1), FiLM=n(m.film), M3=n(m.stem, m.blocks), M4=n(m.att_head), M5=n(m.cbf_stream, m.g, m.r, m.cbf_var))
    rep["total"] = sum(p.numel() for p in m.parameters())
    assert sum(v for k, v in rep.items() if k != "total") == rep["total"]
    return rep
