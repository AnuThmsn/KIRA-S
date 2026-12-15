"""Losses (brief v2, 7a). Every term is averaged over brain voxels and computed in fp32.

Note: the CBF NLL is on log(CBF + 1); the +1 keeps infarct voxels (CBF ~ 0) finite.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

LOG2PI = math.log(2 * math.pi)


def _bmean(x: Tensor, mask: Tensor) -> Tensor:
    m = mask.float()
    return (x * m).sum() / m.sum().clamp(min=1.0)


def mixture_logpdf(t: Tensor, pi: Tensor, mu: Tensor, logvar: Tensor) -> Tensor:
    """log sum_r pi_r N(t; mu_r, sigma_r^2); t [B, ...], pi/mu/logvar [B, R, ...]."""
    t = t[:, None].float()
    lp = -0.5 * (LOG2PI + logvar + (t - mu) ** 2 / logvar.exp())
    return torch.logsumexp(torch.log(pi.clamp(min=1e-12)) + lp, 1)


def att_nll(o: dict, att: Tensor, mask: Tensor) -> Tensor:
    return _bmean(-mixture_logpdf(att, o["pi"], o["mu"], o["logvar"]), mask)


def log1p_cbf_moments(o: dict) -> tuple[Tensor, Tensor]:
    """Mean and variance of log(CBF + 1) by the delta method from log CBF."""
    lc = o["log_cbf"].float()
    m = F.softplus(lc)                                   # log(exp(lc) + 1)
    d = torch.sigmoid(lc)                                # d m / d lc
    return m, (o["var_log_cbf"].float() * d ** 2).clamp(min=1e-6)


def cbf_nll(o: dict, cbf: Tensor, mask: Tensor) -> Tensor:
    m, v = log1p_cbf_moments(o)
    t = torch.log1p(cbf.float().clamp(min=0))
    return _bmean(0.5 * (LOG2PI + torch.log(v) + (t - m) ** 2 / v), mask)


def router_ce(o: dict, regime: Tensor, mask: Tensor) -> Tensor:
    ce = F.cross_entropy(o["router_logits"].float(), regime.long(), reduction="none")
    return _bmean(ce, mask)


def resynth(yhat: Tensor, y_clean: Tensor, sigma1: Tensor, mask: Tensor) -> Tensor:
    """sum over dense PLDs of (yhat - y)^2 / sigma_w^2 (single-average noise variance), brain mean."""
    r = ((yhat.float() - y_clean.float()) ** 2 / (sigma1.float()[:, None] ** 2).clamp(min=1e-20)).sum(1)
    return _bmean(r, mask)


def residual_penalty(o: dict, mask: Tensor) -> Tensor:
    return _bmean((o["c"].float() ** 2).sum(1), mask)


def cbf_grad_l1(o: dict, cbf: Tensor, mask: Tensor, axes=(1, 2, 3)) -> Tensor:
    """L1 between spatial finite differences of predicted and true log(CBF + 1), over brain pairs.
    axes: dims of [B, Z, Y, X] to difference along; (1, 2, 3) = 3-D (default), (2, 3) = in-plane only."""
    p, t = F.softplus(o["log_cbf"].float()), torch.log1p(cbf.float().clamp(min=0))
    tot, n = 0.0, 0.0
    for ax in axes:
        dp, dt = torch.diff(p, dim=ax), torch.diff(t, dim=ax)
        m = mask.narrow(ax, 0, mask.shape[ax] - 1) & mask.narrow(ax, 1, mask.shape[ax] - 1)
        tot = tot + ((dp - dt).abs() * m).sum()
        n = n + m.sum()
    return tot / max(float(n), 1.0)


def distill_kl(o: dict, teacher: dict, mask: Tensor, sd_max: float = 0.15, n_samples: int = 16) -> Tensor:
    """KL(teacher || student): ATT mixture by Monte Carlo (16 teacher samples) + Gaussian KL on log CBF,
    only where the teacher's ATT SD < sd_max."""
    sel = mask & (teacher["att_var"].float().sqrt() < sd_max)
    if sel.sum() == 0:
        return torch.zeros((), device=mask.device)
    pi_t, mu_t, lv_t = teacher["pi"].float(), teacher["mu"].float(), teacher["logvar"].float()
    kl_att = 0.0
    for _ in range(n_samples):
        comp = torch.distributions.Categorical(probs=pi_t.movedim(1, -1).clamp(min=1e-12)).sample()
        mu = torch.gather(mu_t, 1, comp[:, None])[:, 0]
        sd = torch.gather(lv_t, 1, comp[:, None])[:, 0].mul(0.5).exp()
        s = mu + sd * torch.randn_like(mu)
        kl_att = kl_att + (mixture_logpdf(s, pi_t, mu_t, lv_t) - mixture_logpdf(s, o["pi"], o["mu"], o["logvar"]))
    kl_att = kl_att / n_samples
    mt, vt = teacher["log_cbf"].float(), teacher["var_log_cbf"].float().clamp(min=1e-8)
    ms, vs = o["log_cbf"].float(), o["var_log_cbf"].float().clamp(min=1e-8)
    kl_cbf = 0.5 * (torch.log(vs / vt) + (vt + (mt - ms) ** 2) / vs - 1.0)
    return _bmean(kl_att + kl_cbf, sel)


def total(o: dict, batch: dict, lam: dict, yhat: Tensor | None = None, y_clean_n: Tensor | None = None,
          sigma1_n: Tensor | None = None, teacher: dict | None = None, phase_a: bool = False,
          edge_axes=(1, 2, 3)) -> tuple[Tensor, dict]:
    """Weighted sum of all active terms; returns (loss, per-term dict of floats)."""
    mask = batch["brain"]
    terms = dict(att_nll=att_nll(o, batch["att"], mask), cbf_nll=cbf_nll(o, batch["cbf"], mask),
                 router=router_ce(o, batch["regime"], mask), grad=cbf_grad_l1(o, batch["cbf"], mask, tuple(edge_axes)))
    loss = terms["att_nll"] + terms["cbf_nll"] + lam["router"] * terms["router"] + lam["grad"] * terms["grad"]
    if not phase_a and yhat is not None:
        terms["resynth"] = resynth(yhat, y_clean_n, sigma1_n, mask)
        terms["resid"] = residual_penalty(o, mask)
        loss = loss + lam["resynth"] * terms["resynth"] + lam["resid"] * terms["resid"]
    if teacher is not None:
        terms["distill"] = distill_kl(o, teacher, mask, lam.get("distill_sd", 0.15))
        loss = loss + lam["distill"] * terms["distill"]
    return loss, {k: float(v.detach()) for k, v in terms.items()}
