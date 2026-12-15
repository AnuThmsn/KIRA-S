"""KIRA-Net v2 (brief v2, section 6). One architecture; KIRA-3 and KIRA-6 differ only in K.

Inputs (from preprocess.model_inputs): ybar, sig, w [B, K, Z, Y, X] (normalised units), plds [B, K],
kmask [B, K], tau [B], n_avg [B], pv [B, 3, Z, Y, X], m0rel [B, Z, Y, X].
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import physics as ph

KMAX = 6
EPS = ph.EPS


# ---------------------------------------------------------------- helpers
def fourier(t: Tensor, n: int = 8, f_lo: float = 0.1, f_hi: float = 4.0) -> Tensor:
    """gamma(t): n log-spaced sin/cos pairs, f in [f_lo, f_hi] Hz -> [..., 2n]."""
    f = torch.logspace(math.log10(f_lo), math.log10(f_hi), n, device=t.device, dtype=t.dtype)
    a = 2 * math.pi * t[..., None] * f
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class ChannelNorm(nn.Module):
    """LayerNorm over the channel dim of [B, C, ...]."""

    def __init__(self, c: int):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(self, x: Tensor) -> Tensor:
        mu = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        x = (x - mu) * torch.rsqrt(var + 1e-5)
        shape = (1, -1) + (1,) * (x.dim() - 2)
        return x * self.weight.reshape(shape) + self.bias.reshape(shape)


def conv1(cin: int, cout: int) -> nn.Conv3d:
    return nn.Conv3d(cin, cout, 1)


class PConv3d(nn.Conv3d):
    """Conv3d with replicate padding."""

    def __init__(self, cin, cout, k, groups=1):
        super().__init__(cin, cout, k, padding=0, groups=groups)
        k = self.kernel_size
        self._pad = (k[2] // 2, k[2] // 2, k[1] // 2, k[1] // 2, k[0] // 2, k[0] // 2)

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(F.pad(x, self._pad, mode="replicate"))


# ---------------------------------------------------------------- M2 (no weights)
def scale_shape(ybar: Tensor, sig: Tensor, w: Tensor, kmask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """s = log||y||_W, u = ybar/||y||_W, rho = log(sig/||y||_W + eps); padded PLDs zeroed."""
    m = kmask[:, :, None, None, None].float()
    norm = torch.sqrt((w * ybar ** 2 * m).sum(1, keepdim=True)) + EPS          # [B, 1, Z, Y, X]
    u = ybar / norm * m
    rho = torch.log(sig / norm + EPS) * m
    return torch.log(norm[:, 0]), u, rho, norm[:, 0]


# ---------------------------------------------------------------- M1
class TokenEncoder(nn.Module):
    """PLD tokens -> 2 pre-norm transformer layers over K -> mean/max pool -> e [B, 32, Z, Y, X]."""

    def __init__(self, d: int = 32, heads: int = 2, ff: int = 64, layers: int = 2, nf: int = 8, n_extra: int = 0):
        super().__init__()
        # n_extra > 0 (signal experiments, default 0 = unchanged): extra per-token input features, e.g. log u
        self.inp_extra = nn.Linear(n_extra, d, bias=False) if n_extra > 0 else None
        self.d, self.heads, self.nf = d, heads, nf
        self.inp = nn.Linear(2 + 4 * nf, d)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d), out=nn.Linear(d, d),
                ln2=nn.LayerNorm(d), ff1=nn.Linear(d, ff), ff2=nn.Linear(ff, d))))
        self.pool = nn.Linear(2 * d, d)

    def forward(self, u: Tensor, rho: Tensor, plds: Tensor, tau: Tensor, kmask: Tensor, extra: Tensor | None = None) -> Tensor:
        B, K, Z, Y, X = u.shape
        V = Z * Y * X
        d, H = self.d, self.heads
        # time features are the same for every voxel: fold them into a per-(B, K) bias
        tfeat = torch.cat([fourier(tau[:, None] + plds, self.nf), fourier(plds, self.nf)], -1)  # [B, K, 32]
        W = self.inp.weight
        bias = tfeat @ W[:, 2:].t() + self.inp.bias                                            # [B, K, d]
        x = (u.reshape(B, K, V, 1) * W[:, 0] + rho.reshape(B, K, V, 1) * W[:, 1]) + bias[:, :, None]
        if self.inp_extra is not None and extra is not None:                                    # extra [B, K, n, Z, Y, X]
            x = x + self.inp_extra(extra.reshape(B, K, -1, V).transpose(2, 3).to(x.dtype))
        x = x.permute(0, 2, 1, 3).reshape(B * V, K, d)                                         # tokens
        km = kmask[:, None, :].expand(B, V, K).reshape(B * V, K)
        attn_mask = km[:, None, None, :]                       # bool: True = attend (dtype-agnostic under AMP)
        for L in self.layers:
            h = L["ln1"](x)
            q, k, v = L["qkv"](h).reshape(B * V, K, 3, H, d // H).permute(2, 0, 3, 1, 4)
            # explicit attention over K <= 6 tokens (no launch-grid limit on the voxel count)
            sc = torch.einsum("nhqd,nhkd->nhqk", q, k) * (q.shape[-1] ** -0.5)
            sc = sc.float().masked_fill(~attn_mask, float("-inf"))
            a = torch.einsum("nhqk,nhkd->nhqd", torch.softmax(sc, -1).to(v.dtype), v)
            x = x + L["out"](a.transpose(1, 2).reshape(B * V, K, d))
            x = x + L["ff2"](F.gelu(L["ff1"](L["ln2"](x))))
        m = km[..., None].to(x.dtype)
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        mx = x.masked_fill(~km[..., None], float("-inf")).amax(1)
        e = self.pool(torch.cat([mean, mx], -1))                                               # [B V, d]
        return e.reshape(B, V, d).permute(0, 2, 1).reshape(B, d, Z, Y, X)


# ---------------------------------------------------------------- protocol descriptor and FiLM
def protocol_descriptor(plds: Tensor, kmask: Tensor, tau: Tensor, n_avg: Tensor) -> Tensor:
    """Sorted PLDs padded to KMAX with a mask, tau, log n_avg -> [B, 2 KMAX + 2]. Order invariant."""
    B, K = plds.shape
    p = plds.masked_fill(~kmask, float("inf")).sort(1).values
    mk = torch.isfinite(p)
    p = torch.where(mk, p, torch.zeros_like(p))
    pad = KMAX - K
    if pad > 0:
        p = F.pad(p, (0, pad))
        mk = F.pad(mk, (0, pad))
    return torch.cat([p, mk.float(), tau[:, None], torch.log(n_avg.float()[:, None])], 1)


class FiLM(nn.Module):
    def __init__(self, din: int = 2 * KMAX + 2, hidden: int = 36, blocks: int = 4, c: int = 48):
        super().__init__()
        self.blocks, self.c = blocks, c
        self.net = nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Linear(hidden, 2 * blocks * c))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, desc: Tensor) -> tuple[Tensor, Tensor]:
        o = self.net(desc).reshape(-1, self.blocks, 2, self.c)
        return 1.0 + o[:, :, 0], o[:, :, 1]        # gamma = 1, beta = 0 at init


# ---------------------------------------------------------------- M3
class ATTBlock(nn.Module):
    def __init__(self, c: int = 48, k: tuple[int, int, int] = (3, 7, 7)):
        super().__init__()
        self.dw = PConv3d(c, c, k, groups=c)
        self.norm = ChannelNorm(c)
        self.mlp = nn.Sequential(conv1(c, 2 * c), nn.GELU(), conv1(2 * c, c))
        self.gate = conv1(3, c)

    def forward(self, z: Tensor, pv: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        h = self.mlp(self.norm(self.dw(z)))
        h = gamma[:, :, None, None, None] * h + beta[:, :, None, None, None]
        return z + torch.sigmoid(self.gate(pv)) * h


class ATTStream(nn.Module):
    def __init__(self, cin: int = 32, c: int = 48, blocks: int = 4, k=(3, 7, 7), spatial: bool = True):
        super().__init__()
        self.stem = conv1(cin + 3, c)
        kk = k if spatial else (1, 1, 1)
        self.blocks = nn.ModuleList([ATTBlock(c, kk) for _ in range(blocks)])

    def forward(self, e: Tensor, pv: Tensor, gammas: Tensor, betas: Tensor) -> Tensor:
        z = self.stem(torch.cat([e, pv], 1))
        for i, b in enumerate(self.blocks):
            z = b(z, pv, gammas[:, i], betas[:, i])
        return z


# ---------------------------------------------------------------- M4
class RegimeExperts(nn.Module):
    def __init__(self, c: int = 48, hidden: int = 64, n: int = 3, single: bool = False, lv_min: float = -9.0):
        super().__init__()
        self.single, self.lv_min = single, lv_min     # lv_min: lower bound of the expert log-variance (slab models: -9)
        self.router = conv1(c + 1, n)
        n_exp = 1 if single else n
        self.experts = nn.ModuleList([nn.Sequential(conv1(c, hidden), nn.GELU(), conv1(hidden, 2))
                                      for _ in range(n_exp)])

    def forward(self, h: Tensor, rho_mean: Tensor) -> dict:
        logits = self.router(torch.cat([h, rho_mean], 1))
        pi = torch.softmax(logits.float(), 1)
        outs = [ex(h).float() for ex in self.experts]
        mu = torch.stack([0.1 + 4.0 * torch.sigmoid(o[:, 0]) for o in outs], 1)        # [B, R, Z, Y, X]
        lv = torch.stack([self.lv_min + (2.0 - self.lv_min) * torch.sigmoid(o[:, 1]) for o in outs], 1)  # log sigma^2 in [lv_min, 2]
        if self.single:   # ablation: one head, mixture of one component
            mu, lv = mu.expand(-1, 3, -1, -1, -1), lv.expand(-1, 3, -1, -1, -1)
            att = mu[:, 0]
            var = lv[:, 0].exp()
        else:
            att = (pi * mu).sum(1)
            var = (pi * (lv.exp() + mu ** 2)).sum(1) - att ** 2
        return dict(pi=pi, router_logits=logits.float(), mu=mu, logvar=lv, att=att,
                    att_var=var.clamp(min=1e-8), flag=pi[:, 0] + pi[:, 2])


# ---------------------------------------------------------------- full model
class KiraNet(nn.Module):
    def __init__(self, cfg: dict | None = None):
        super().__init__()
        a = (cfg or {}).get("arch", {})
        self.use_m2 = a.get("m2", True)
        self.spatial = a.get("m3_spatial", True)
        self.use_sigma = a.get("sigma_input", True)
        self.use_basis = a.get("residual_basis", True)
        c = 48
        self.m1 = TokenEncoder()
        self.film = FiLM()
        # depthwise M3 kernel and CBF-stream kernel (z, y, x); defaults = original 3-D model. (1, k, k) = pure 2-D (per slice)
        self.m3_kernel = tuple(int(v) for v in a.get("m3_kernel", (3, 7, 7)))
        self.cbf_kernel = tuple(int(v) for v in a.get("cbf_kernel", (3, 3, 3)))
        self.m3 = ATTStream(k=self.m3_kernel, spatial=self.spatial)
        self.m4 = RegimeExperts(single=a.get("single_head", False))
        self.cbf_stream = nn.Sequential(PConv3d(KMAX + 3 + 1, 16, self.cbf_kernel), nn.GELU())
        dd = 2 * KMAX + 2
        self.g = nn.Sequential(conv1(c + 1 + 3 + dd, 96), nn.GELU(), conv1(96, 1))
        self.r = nn.Sequential(conv1(16, 32), nn.GELU(), conv1(32, 1))
        nn.init.zeros_(self.r[-1].weight)
        nn.init.zeros_(self.r[-1].bias)
        self.cbf_var = nn.Sequential(conv1(c + 16, 32), nn.GELU(), conv1(32, 1))
        self.m6 = nn.Sequential(conv1(c + 16, 32), nn.GELU(), conv1(32, 4))
        self.register_buffer("basis_centres", torch.zeros(0), persistent=False)
        self.basis = None   # callable w -> [J, len(w)], set by set_basis

    # residual basis b_j(w): fine lookup table (spline or RBF, 0.01 s grid) from data/residual_basis.pt
    def set_basis(self, path) -> None:
        d = torch.load(path, map_location="cpu", weights_only=False)
        dev = next(self.parameters()).device
        self.register_buffer("basis_grid", d["grid"].float().to(dev), persistent=False)
        self.register_buffer("basis_table", d["table"].float().to(dev), persistent=False)   # [J, G]

    def basis_at(self, w: Tensor) -> Tensor:
        """b_j(w) for w [B, P] -> [B, J, P] by linear interpolation (zeros if no basis loaded)."""
        if not hasattr(self, "basis_table") or not self.use_basis:
            return torch.zeros(w.shape[0], 4, w.shape[1], device=w.device)
        gr, tb = self.basis_grid, self.basis_table
        step = float(gr[1] - gr[0])
        pos = ((w - gr[0]) / step).clamp(0, gr.numel() - 1.000001)
        i0 = pos.floor().long()
        t = pos - i0
        v0, v1 = tb[:, i0], tb[:, i0 + 1]                     # [J, B, P]
        return (v0 * (1 - t) + v1 * t).permute(1, 0, 2)

    def _g(self, h, att, pi, desc_map):
        return self.g(torch.cat([h, att[:, None], pi, desc_map], 1).to(h.dtype)).float()[:, 0]

    def forward(self, x: dict, oracle: dict | None = None) -> dict:
        """oracle (diagnostics only): dict(att [B, Z, Y, X], pi [B, 3, Z, Y, X]) replaces the predicted ATT and regime
        probabilities fed to the M5 CBF head g (and its ATT derivative). None = normal model."""
        ybar, sig, w, kmask = x["ybar"].float(), x["sig"].float(), x["w"].float(), x["kmask"]
        if not self.use_sigma:
            w = torch.ones_like(w)
            sig = torch.ones_like(sig) * ybar.abs().mean().clamp(min=EPS)
        with torch.autocast("cuda", enabled=False):
            s, u, rho, norm = scale_shape(ybar, sig, w, kmask)
            if not self.use_m2:   # ablation: ATT stream sees raw ybar
                u = ybar * kmask[:, :, None, None, None]
        pv, m0rel = x["pv"], x["m0rel"]
        B, K, Z, Y, X = u.shape
        e = self.m1(u, rho, x["plds"], x["tau"], kmask)
        desc = protocol_descriptor(x["plds"], kmask, x["tau"], x["n_avg"])
        gam, bet = self.film(desc)
        h = self.m3(e, pv, gam, bet)
        km = kmask[:, :, None, None, None].float()
        rho_mean = (rho * km).sum(1, keepdim=True) / km.sum(1, keepdim=True)
        o = self.m4(h, rho_mean)
        # CBF stream on u sorted by PLD time, padded to KMAX
        order = x["plds"].masked_fill(~kmask, float("inf")).argsort(1)
        us = torch.gather(u, 1, order[:, :, None, None, None].expand_as(u))
        if K < KMAX:
            us = F.pad(us, (0, 0, 0, 0, 0, 0, 0, KMAX - K))
        f = self.cbf_stream(torch.cat([us, pv, m0rel[:, None]], 1))
        desc_map = desc[:, :, None, None, None].expand(-1, -1, Z, Y, X)
        with torch.autocast("cuda", enabled=False):
            hf, pif = h.float(), o["pi"]
            att_in = o["att"]
            if oracle is not None:
                att_in, pif = oracle["att"].float(), oracle["pi"].float()
            g0 = self._g(hf, att_in, pif, desc_map)
            with torch.no_grad():
                dg = (self._g(hf, att_in + 0.01, pif, desc_map) - g0) / 0.01
            r = self.r(f.float()).float()[:, 0]
            log_cbf = s - torch.log(m0rel.clamp(min=EPS)) - g0 + r + math.log(ph.CBF_CONST)
            lv_c = -9.0 + 11.0 * torch.sigmoid(self.cbf_var(torch.cat([hf, f.float()], 1))[:, 0])
            var_log_cbf = lv_c.exp() + dg ** 2 * o["att_var"]
            c = 0.3 * torch.tanh(self.m6(torch.cat([hf, f.float()], 1)).float())
        o.update(log_cbf=log_cbf, cbf=log_cbf.exp(), logvar_cbf=lv_c, var_log_cbf=var_log_cbf, c=c, norm=norm,
                 s=s, h=h)
        return o

    def resynth(self, o: dict, m0rel: Tensor, w: Tensor) -> Tensor:
        """yhat(w) for w [B, P] -> [B, P, Z, Y, X] (normalised units), fp32."""
        with torch.autocast("cuda", enabled=False):
            wv = w[:, :, None, None, None].float()
            y = m0rel[:, None].float() * ph.buxton(o["cbf"][:, None].float(), o["att"][:, None].float(), wv)
            b = self.basis_at(w.float())                                            # [B, J, P]
            res = torch.einsum("bjzyx,bjp->bpzyx", o["c"].float(), b)
            return y + o["norm"][:, None].float() * res


def param_report(m: KiraNet) -> dict[str, int]:
    groups = dict(M1=m.m1, FiLM=m.film, M3=m.m3, M4=m.m4,
                  M5=nn.ModuleList([m.cbf_stream, m.g, m.r, m.cbf_var]), M6=m.m6)
    rep = {k: sum(p.numel() for p in v.parameters()) for k, v in groups.items()}
    rep["total"] = sum(p.numel() for p in m.parameters())
    return rep
