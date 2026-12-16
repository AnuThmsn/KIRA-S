"""KiraSX: KIRA-S with the Stage-2 (CBF-head input) and Stage-3 (block ablation) switches, for KIRA's own signal
benchmark. Subclass of sig_model.KiraS; with no switch set it computes exactly KiraS.forward (checked by
ks_tests.py) and shares its state-dict keys, so existing KIRA-S checkpoints load unchanged.

Switches (abl dict; default in brackets):
  cbf_in  ['full']  CBF head g input: full = (h, ATT, pi, protocol) | h_desc = (h, protocol)  [E21]
                    | h_detach = h.detach() only [E22] | own_trunk = own trunk on the M1 embedding [E23]
                    | own_branch = own token encoder + trunk on (u, rho) [E24]
                    | raw_branch = own encoder + trunk on the raw signal, log CBF regressed directly, no s / r term [E25]
  m2      [True]    False: no scale-shape split; tokens get y / snr_ref and log(sigma / snr_ref); s = 0   [E31]
  m1      ['attn']  'flat': MLP over the concatenated per-PLD features instead of set attention            [E32]
  fourier [True]    False: raw PLD and tau + PLD scalars instead of Fourier time features                  [E33]
  sigma   [True]    False: no noise input (rho = 0, equal PLD weights in the norm)                          [E34]
  trunk   [True]    False: heads directly on the 32-d M1 embedding                                          [E35]
  single_head [False]  one Gaussian ATT head                                                                [E36]
  r_term  [True]    False: CBF = s - g + const                                                              [E38]
  att_var_prop [True]  False: ATT variance not propagated into the CBF variance                             [E39]
  desc    [True]    False: protocol descriptor input to g set to zero                                       [E42]
Stage B (CBF-gap job, E7x; all off by default):
  m2_w    ['sigma'] 'equal': equal PLD weights in the M2 norm (= weights from a pooled sigma_hat); rho stays per PLD [E71b]
  pool_feat [False] True: log(sigma_pool / ||y||_W) (sigma_pool^2 = mean_k sigma_hat_k^2) as an extra input to g and to
                    the router                                                                            [E71c]
  cbf_mix [False]   True: CBF head = 2-component Gaussian mixture on log(CBF + 1) (component 1 = the original head,
                    component 2 = offset / variance / weight from a small head on (h, protocol)); o['cbf'] = mixture
                    mean in linear space; o['cbf_c1'] = exp(log CBF) of component 1                     [E73]
Lite/loss job (off by default):
  split_mv [False]  True: the CBF variances use detached means (sigmoid(log CBF).detach() in the delta method and the
                    ATT mixture variance detached), so a NLL with detached means trains only variances / weights; every
                    output value is unchanged                                                            [E82]
Size switches (lite/loss job Part B; constructor arguments, defaults = the current sizes, nothing rebuilt when default):
  tok_d [32] token width d of M1 (and its pool); tok_layers [2] transformer layers in M1; tok_nf [8] Fourier pairs;
  exp_hidden [64] hidden width of each ATT expert; g_hidden [96] hidden width of the CBF head g     [E93-E97]
forward(..., n_avg) accepts a per-signal tensor [M] (true N in the descriptor); oracle=dict(att, pi) feeds the true
ATT / regime probabilities to g (evaluation only).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "signal"))
import sig_common as sc  # noqa: E402,I001

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import model as M  # noqa: E402
import physics as ph  # noqa: E402
import sig_model as SM  # noqa: E402

KMAX = M.KMAX
DD = 2 * KMAX + 2
C0 = sc.snr_ref()                 # raw-signal scale for the no-split variants


class RawTimeEncoder(M.TokenEncoder):
    """TokenEncoder with raw (tau + PLD, PLD) scalars instead of Fourier features [E33]."""

    def __init__(self, d: int = 32, **kw):
        super().__init__(d=d, **kw)
        self.inp = nn.Linear(2 + 2, d)

    def forward(self, u, rho, plds, tau, kmask, extra=None):
        nf = self.nf
        saved = M.fourier
        try:
            M.fourier = lambda t, n=nf: t[..., None]      # [.., 1] instead of [.., 2 nf]
            return super().forward(u, rho, plds, tau, kmask, extra)
        finally:
            M.fourier = saved


class FlatEncoder(nn.Module):
    """[E32] MLP over the concatenated per-PLD (u, rho, Fourier time) features -> 32-d embedding (fixed K)."""

    def __init__(self, k: int, d: int = 32, ff: int = 64, nf: int = 8):
        super().__init__()
        self.nf = nf
        self.net = nn.Sequential(nn.Linear(k * (2 + 4 * nf), ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, u, rho, plds, tau, kmask, extra=None):
        B, K, Z, Y, X = u.shape
        V = Z * Y * X
        tfeat = torch.cat([M.fourier(tau[:, None] + plds, self.nf), M.fourier(plds, self.nf)], -1)   # [B, K, 32]
        x = torch.cat([u.reshape(B, K, V, 1), rho.reshape(B, K, V, 1), tfeat[:, :, None].expand(B, K, V, -1)], -1)
        x = x.permute(0, 2, 1, 3).reshape(B * V, -1)
        return self.net(x).reshape(B, V, -1).permute(0, 2, 1).reshape(B, -1, Z, Y, X)


def _trunk(din: int, width: int, blocks: int):
    return nn.Sequential(nn.Linear(din, width), *[SM.ResBlock(width) for _ in range(blocks)], nn.LayerNorm(width))


class KiraSX(SM.KiraS):
    def __init__(self, abl: dict | None = None, k: int = 3, width: int = 64, blocks: int = 4, tok_d: int = 32,
                 tok_layers: int = 2, tok_nf: int = 8, exp_hidden: int = 64, g_hidden: int = 96, **kw):
        a = dict(cbf_in="full", m2=True, m1="attn", fourier=True, sigma=True, trunk=True, single_head=False,
                 r_term=True, att_var_prop=True, desc=True, m2_w="sigma", pool_feat=False, cbf_mix=False, split_mv=False)
        a.update(abl or {})
        self.abl = a
        super().__init__(width=width, blocks=blocks, **kw)
        self.tok_d = tok_d
        if (tok_d, tok_layers, tok_nf) != (32, 2, 8):        # [E93/E94/E97] smaller token encoder
            assert a["m1"] == "attn" and a["fourier"], "token-size switches need the attention M1 with Fourier features"
            self.m1 = M.TokenEncoder(d=tok_d, layers=tok_layers, nf=tok_nf, n_extra=1 if self.log_tokens else 0)
            self.trunk_in = nn.Linear(tok_d + 1, width)
        if exp_hidden != 64:                                 # [E95] smaller ATT experts
            self.m4 = M.RegimeExperts(c=width, hidden=exp_hidden, lv_min=self.m4.lv_min)
        hw = width
        if not a["trunk"]:                                   # [E35] heads on the 32-d embedding
            del self.trunk_in, self.trunk
            hw = 32
            self.m4 = M.RegimeExperts(c=32, lv_min=self.m4.lv_min)
            self.cbf_var = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))
        if a["single_head"]:                                 # [E36]
            self.m4 = M.RegimeExperts(c=hw, single=True, lv_min=self.m4.lv_min)
        if a["m1"] == "flat":                                # [E32]
            self.m1 = FlatEncoder(k)
        elif not a["fourier"]:                               # [E33]
            self.m1 = RawTimeEncoder()
        ci = a["cbf_in"]
        gin = dict(full=hw + 1 + 3 + DD, h_desc=hw + DD, h_detach=hw, own_trunk=width, own_branch=width, raw_branch=width)[ci]
        if a["pool_feat"]:                                   # [E71c] pooled-noise scalar into g and the router
            assert ci == "full", "pool_feat needs cbf_in = full"
            gin += 1
            self.m4.router = M.conv1(hw + 2, 3)
        if ci != "full" or hw != width or a["pool_feat"] or g_hidden != 96:
            self.g = nn.Sequential(nn.Linear(gin, g_hidden), nn.GELU(), nn.Linear(g_hidden, 1))
        if ci == "own_trunk":                                # [E23]
            self.trunk_c = _trunk(32 + 1, width, blocks)
        if ci in ("own_branch", "raw_branch"):               # [E24] / [E25]
            self.m1_c = M.TokenEncoder()
            self.trunk_c = _trunk(32 + 1, width, blocks)
        if ci in ("own_trunk", "own_branch", "raw_branch"):
            self.cbf_var = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
        if a["cbf_mix"]:                                     # [E73] second mixture component on log(CBF + 1)
            self.mix = nn.Sequential(nn.Linear(hw + DD, 32), nn.GELU(), nn.Linear(32, 3))
            nn.init.zeros_(self.mix[-1].weight)
            nn.init.zeros_(self.mix[-1].bias)
        self.hw = hw

    def forward(self, ybar, sig, plds, kmask=None, n_avg=4.0, oracle: dict | None = None) -> dict:
        a = self.abl
        Mn, K = ybar.shape
        dev = ybar.device
        if kmask is None:
            kmask = torch.ones(1, K, dtype=torch.bool, device=dev)
        plds = plds.reshape(1, K).float()
        tau = torch.full((1,), ph.TAU, device=dev)
        y5 = ybar.float().t().reshape(1, K, Mn, 1, 1)
        s5 = sig.float().t().reshape(1, K, Mn, 1, 1)
        km5 = kmask[:, :, None, None, None].float()
        if a["sigma"] and a["m2_w"] == "equal":              # [E71b] equal weights, rho still per PLD
            w5 = torch.ones_like(s5)
        elif a["sigma"]:
            inv = 1.0 / s5 ** 2
            w5 = inv / ((inv * km5).sum(1, keepdim=True) / km5.sum(1, keepdim=True))
        else:                                                # [E34] equal weights
            w5 = torch.ones_like(s5)
        s, u, rho, norm = M.scale_shape(y5, s5, w5, kmask)   # M2 (fp32)
        if not a["m2"]:                                      # [E31] raw signal into the tokens, no scale term
            u = y5 / C0 * km5
            rho = torch.log(s5 / C0 + M.EPS) * km5
            s = torch.zeros_like(s)
        rho = rho.clamp(*self.rho_clamp) * km5
        if not a["sigma"]:
            rho = torch.zeros_like(rho)
        ex = torch.log(u.clamp(min=1e-3))[:, :, None] * km5[:, :, None] if self.log_tokens else None
        e = self.m1(u, rho, plds, tau, kmask, ex).reshape(-1, Mn).t()
        rho_mean = ((rho * km5).sum(1) / km5.sum(1)).reshape(Mn, 1)
        if a["trunk"]:
            h = self.trunk(self.trunk_in(torch.cat([e, rho_mean.to(e.dtype)], 1)))
        else:
            h = e
        rin = rho_mean
        if a["pool_feat"]:
            spool = torch.sqrt((s5 ** 2 * km5).sum(1) / km5.sum(1))            # [1, M, 1, 1]
            rp = torch.log(spool / norm + M.EPS).clamp(*self.rho_clamp).reshape(Mn, 1)
            rin = torch.cat([rho_mean, rp], 1)
        o = self.m4(h.float()[:, :, None, None, None], rin[:, :, None, None, None])
        o = {k: v.reshape(v.shape[0], -1).squeeze(1) if torch.is_tensor(v) else v for k, v in o.items()}
        if torch.is_tensor(n_avg) and n_avg.dim() > 0:       # true per-signal N in the descriptor
            desc = M.protocol_descriptor(plds, kmask, tau, torch.ones(1, device=dev)).expand(Mn, -1).clone()
            desc[:, -1] = torch.log(n_avg.float())
        else:
            desc = M.protocol_descriptor(plds, kmask, tau, torch.full((1,), float(n_avg), device=dev)).expand(Mn, -1)
        if not a["desc"]:                                    # [E42]
            desc = torch.zeros_like(desc)
        order = plds.masked_fill(~kmask, float("inf")).argsort(1)[0]
        us = u.reshape(K, Mn).t()[:, order]
        if K < KMAX:
            us = F.pad(us, (0, KMAX - K))
        hf = h.float()
        hg = torch.cat([hf, rp.float()], 1) if a["pool_feat"] else hf      # g input features
        att_in, pi_in = (o["att"], o["pi"]) if oracle is None else (oracle["att"], oracle["pi"])
        ci = a["cbf_in"]
        dg = torch.zeros(Mn, device=dev)
        hv = hf                                              # features of the CBF-variance head
        if ci == "full":
            g0 = self._g(hg, att_in, pi_in, desc)
            if a["att_var_prop"]:
                with torch.no_grad():
                    dg = (self._g(hg, att_in + 0.01, pi_in, desc) - g0) / 0.01
        elif ci == "h_desc":
            g0 = self.g(torch.cat([hf, desc], 1)).float()[:, 0]
        elif ci == "h_detach":
            hv = hf.detach()
            g0 = self.g(hv).float()[:, 0]
        else:
            if ci == "own_trunk":
                hc = self.trunk_c(torch.cat([e, rho_mean.to(e.dtype)], 1))
            else:
                if ci == "raw_branch":                       # raw signal tokens (no split)
                    uc = y5 / C0 * km5
                    rc = (torch.log(s5 / C0 + M.EPS) * km5).clamp(*self.rho_clamp) * km5 if a["sigma"] else torch.zeros_like(y5)
                else:
                    uc, rc = u, rho
                ec = self.m1_c(uc, rc, plds, tau, kmask).reshape(32, Mn).t()
                rcm = ((rc * km5).sum(1) / km5.sum(1)).reshape(Mn, 1)
                hc = self.trunk_c(torch.cat([ec, rcm.to(ec.dtype)], 1))
            hv = hc.float()
            g0 = self.g(hv).float()[:, 0]
        r = self.r(us.float())[:, 0]
        if self.r_bound:
            r = self.r_bound * torch.tanh(r / self.r_bound)
        if not a["r_term"] or ci == "raw_branch":
            r = torch.zeros_like(r)
        s_ = s.reshape(Mn)
        if ci == "raw_branch":                               # [E25] log CBF regressed directly
            log_cbf = -g0 + math.log(40.0)
        else:
            log_cbf = s_ - g0 + r + math.log(ph.CBF_CONST)
        lv_c = -9.0 + 11.0 * torch.sigmoid(self.cbf_var(hv)[:, 0])
        var = lv_c.exp() + dg ** 2 * o["att_var"]
        o.update(log_cbf=log_cbf, cbf=log_cbf.exp(), logvar_cbf=lv_c, var_log_cbf=var, norm=norm.reshape(Mn), s=s_)
        if a["cbf_mix"]:
            if a["split_mv"]:                                              # [E82] same values, means detached in variances
                sg = torch.sigmoid(log_cbf.detach())
                attv = o["att_var"].detach()
                varv = lv_c.exp() + dg ** 2 * attv
            else:
                sg = torch.sigmoid(log_cbf)
                attv, varv = o["att_var"], var
            m1 = F.softplus(log_cbf)                                       # component 1 = L.log1p_cbf_moments
            v1 = (varv * sg ** 2).clamp(min=1e-6)
            z = self.mix(torch.cat([hv, desc], 1)).float()
            m2 = m1 + z[:, 0]
            v2 = ((-9.0 + 11.0 * torch.sigmoid(z[:, 1])).exp() + (dg * sg) ** 2 * attv).clamp(min=1e-6)
            lg = torch.stack([torch.zeros_like(z[:, 2]), z[:, 2] - 2.0], 1)  # component 2 starts at weight 0.12
            mm, vv = torch.stack([m1, m2], 1), torch.stack([v1, v2], 1)
            pw = torch.softmax(lg, 1)
            mean = (pw * (torch.exp((mm + 0.5 * vv).clamp(max=8.0)) - 1.0)).sum(1)
            o.update(mix_m=mm, mix_v=vv, mix_logit=lg, cbf_c1=o["cbf"], cbf=mean.clamp(min=0.0))
        return o
