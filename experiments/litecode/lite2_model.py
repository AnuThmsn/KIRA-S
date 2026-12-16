"""KIRA-Lite L2 model variant (docs/KIRA-Lite_L2_Prompt.md). New module; lite_model.py is unchanged.
KiraLite2(cbf_space='log')   == KiraLite exactly (same parameters, same outputs; checked in lite2_tests.py).
KiraLite2(cbf_space='log1p') [E124]: the 2-component CBF mixture is on t = log(CBF + 1), as E73 / E78:
  location keeps the CBF structure: log CBF_1 = s - g + r + log C (as KiraLite), component 1 mean m1 = softplus(log CBF_1)
  = log(CBF_1 + 1), variance v1 = (exp(lv1) + (dg/dATT)^2 att_var) * sigmoid(log CBF_1)^2 (delta method, as E73);
  component 2 mean m1 + offset, variance exp(lv2) + (dg/dATT * sigmoid(log CBF_1))^2 att_var (as E73);
  o['cbf'] = mixture mean sum w (exp(m + v/2) - 1), clamped >= 0; lc_mu / lc_var = mixture moments of t.
  Scale equivariance becomes approximate (the + 1); parameter count unchanged (24,861 + 49 aux).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import model as M  # noqa: E402
import physics as ph  # noqa: E402

KMAX, EPS, LOGC, RHO_CLAMP, EXP_MAX = LM.KMAX, LM.EPS, LM.LOGC, LM.RHO_CLAMP, LM.EXP_MAX
lv_map = LM.lv_map


class KiraLite2(LM.KiraLite):
    def __init__(self, cbf_space: str = "log", **kw):
        super().__init__(**kw)
        assert cbf_space in ("log", "log1p")
        self.cbf_space = cbf_space

    def forward(self, ybar, sig, plds, kmask=None, n_avg=4.0) -> dict:
        if self.cbf_space == "log":
            return super().forward(ybar, sig, plds, kmask, n_avg)
        # ---- identical to KiraLite.forward up to the CBF mixture
        Mn, K = ybar.shape
        dev = ybar.device
        if kmask is None:
            kmask = torch.ones(1, K, dtype=torch.bool, device=dev)
        kmask = kmask.reshape(-1, K)
        dt = self.trunk_in.weight.dtype
        plds = plds.reshape(K).to(dt)
        y, s_in = ybar.to(dt), sig.to(dt)
        m = kmask.to(dt)
        nk = m.sum(1, keepdim=True)
        norm = torch.sqrt((y ** 2 * m).sum(1, keepdim=True)) + EPS
        spool = torch.sqrt((s_in ** 2 * m).sum(1, keepdim=True) / nk)
        s = torch.log(norm)[:, 0]
        u = y / norm * m
        nu = torch.log(spool / norm + EPS).clamp(*RHO_CLAMP)
        rho = nu.expand(Mn, K) * m
        e = self.enc(u, rho, plds, ph.TAU, kmask)
        gam, bet = self.film(nu)
        z = self.trunk_in(torch.cat([e, nu], 1))
        for i, b in enumerate(self.blocks):
            z = b(z, gam[:, i], bet[:, i])
        h = z
        a = self.att_head(h)
        logits = a[:, 0:3]
        pi = torch.softmax(logits, 1)
        mu = 0.1 + 4.0 * torch.sigmoid(a[:, 3:6])
        lv = lv_map(a[:, 6:9])
        att = (pi * mu).sum(1)
        att_var = ((pi * (lv.exp() + mu ** 2)).sum(1) - att ** 2).clamp(min=1e-8)
        pl1, km1 = plds[None].expand(kmask.shape[0], K), kmask
        if torch.is_tensor(n_avg) and n_avg.dim() > 0:
            desc = M.protocol_descriptor(pl1[:1], km1[:1], torch.full((1,), ph.TAU, device=dev), torch.ones(1, device=dev))
            desc = desc.expand(Mn, -1).clone()
            desc[:, -1] = torch.log(n_avg.to(desc.dtype))
        else:
            desc = M.protocol_descriptor(pl1, km1, torch.full((pl1.shape[0],), ph.TAU, device=dev),
                                         torch.full((pl1.shape[0],), float(n_avg), device=dev)).expand(Mn, -1)
        go = self._gout(h, att, pi, nu, desc)
        with torch.no_grad():
            dg = (self._gout(h, att + 0.01, pi, nu, desc)[:, 0] - go[:, 0]) / 0.01
        order = plds[None].expand(Mn, K).masked_fill(~kmask, float("inf")).argsort(1)
        us = u.gather(1, order)
        if K < KMAX:
            us = F.pad(us, (0, KMAX - K))
        r = self.r(us)[:, 0]
        lc1 = s - go[:, 0] + r + LOGC
        # ---- log(CBF + 1) mixture (E73 form)
        sg = torch.sigmoid(lc1)
        m1 = F.softplus(lc1)
        v1 = (lv_map(go[:, 1]).exp() + dg ** 2 * att_var) * sg ** 2
        v2 = lv_map(go[:, 3]).exp() + (dg * sg) ** 2 * att_var
        mm = torch.stack([m1, m1 + go[:, 2]], 1)
        vv = torch.stack([v1, v2], 1).clamp(min=1e-6)
        lg = torch.stack([torch.zeros_like(go[:, 4]), go[:, 4] - 2.0], 1)
        pw = torch.softmax(lg, 1)
        ex = torch.exp((mm + 0.5 * vv).clamp(max=EXP_MAX))
        cbf = ((pw * ex).sum(1) - 1.0).clamp(min=0.0)
        cbf_var = ((pw * ex ** 2 * torch.expm1(vv.clamp(max=8.0))).sum(1) + (pw * ex ** 2).sum(1) - (pw * ex).sum(1) ** 2).clamp(min=0)
        lc_mu = (pw * mm).sum(1)
        lc_var = ((pw * (vv + mm ** 2)).sum(1) - lc_mu ** 2).clamp(min=1e-6)
        log_sigma = s + self.aux(h)[:, 0]
        return dict(pi=pi, router_logits=logits, mu=mu, logvar=lv, att=att, att_var=att_var, flag=pi[:, 0] + pi[:, 2],
                    log_cbf=lc1, mix_m=mm, mix_v=vv, mix_logit=lg, cbf=cbf, cbf_var=cbf_var, lc_mu=lc_mu, lc_var=lc_var,
                    log_sigma=log_sigma, s=s, nu=nu[:, 0], norm=norm[:, 0])
