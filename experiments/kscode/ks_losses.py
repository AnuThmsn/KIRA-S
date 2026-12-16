"""Per-sample loss pieces for the lite/loss job, Part A (E80-E85). Used by ks_train.ks_loss only when one of the
Part-A flags is set; with every flag off ks_train keeps its original code path (bit-identical to E78).

  att_nll_ps / cbf_mix_nll_ps   per-sample NLL of the ATT expert mixture and of the log(CBF + 1) mixture [E73]
  mix_moments                   mean / variance of a Gaussian mixture (weights, means, variances on dim 1)
  beta_w                        beta-NLL weight sg(sigma^2)^beta (Seitzer et al. 2022), normalised to batch mean 1
  crps_gmm                      closed-form CRPS of a Gaussian mixture
  snr_decade_weights            weights equalising the training-SNR decades (from the training SNR distribution)
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

LOG2PI = math.log(2 * math.pi)
SQ2 = math.sqrt(2.0)
INV_SQ2PI = 1.0 / math.sqrt(2 * math.pi)


def att_nll_ps(pi: Tensor, mu: Tensor, logvar: Tensor, att: Tensor) -> Tensor:
    """-log sum_r pi_r N(att; mu_r, exp(logvar_r)); same expression as losses.mixture_logpdf, per sample [B]."""
    t = att[:, None].float()
    lp = -0.5 * (LOG2PI + logvar + (t - mu) ** 2 / logvar.exp())
    return -torch.logsumexp(torch.log(pi.clamp(min=1e-12)) + lp, 1)


def cbf_mix_nll_ps(mix_m: Tensor, mix_v: Tensor, mix_logit: Tensor, cbf: Tensor) -> Tensor:
    """Per-sample NLL of log(CBF + 1) under the 2-component mixture; same expression as ks_train.mix_nll."""
    t = torch.log1p(cbf.float().clamp(min=0))[:, None]
    lp = -0.5 * (LOG2PI + torch.log(mix_v) + (t - mix_m) ** 2 / mix_v) + torch.log_softmax(mix_logit, 1)
    return -torch.logsumexp(lp, 1)


def mix_moments(w: Tensor, mu: Tensor, var: Tensor) -> tuple[Tensor, Tensor]:
    """Mean and variance of sum_i w_i N(mu_i, var_i) (components on dim 1)."""
    m = (w * mu).sum(1)
    v = (w * (var + mu ** 2)).sum(1) - m ** 2
    return m, v.clamp(min=1e-12)


def beta_w(var: Tensor, beta: float) -> Tensor:
    """beta-NLL weight: stop-gradient(sigma^2)^beta, divided by its batch mean (so the NLL keeps its scale relative to
    the auxiliary loss terms; the direction within the batch is Seitzer's). beta = 0 -> exactly 1."""
    if beta == 0:
        return torch.ones_like(var)
    w = var.detach().clamp(min=1e-12) ** beta
    return w / w.mean()


def _A(m: Tensor, s2: Tensor) -> Tensor:
    """A(m, s^2) = 2 s phi(m / s) + m (2 Phi(m / s) - 1)."""
    s = torch.sqrt(s2)
    z = m / s
    return 2 * s * INV_SQ2PI * torch.exp(-0.5 * z * z) + m * torch.erf(z / SQ2)


def crps_gmm(y: Tensor, w: Tensor, mu: Tensor, var: Tensor) -> Tensor:
    """Closed-form CRPS of the mixture sum_i w_i N(mu_i, var_i) at y (Grimit et al. 2006), per sample [B]:
    sum_i w_i A(y - mu_i, var_i) - 1/2 sum_ij w_i w_j A(mu_i - mu_j, var_i + var_j)."""
    t1 = (w * _A(y[:, None] - mu, var)).sum(1)
    dm = mu[:, :, None] - mu[:, None, :]
    sv = var[:, :, None] + var[:, None, :]
    t2 = (w[:, :, None] * w[:, None, :] * _A(dm, sv)).sum((1, 2))
    return t1 - 0.5 * t2


def snr_decade_masses(cfg: dict) -> list[float]:
    """Probability of the training-SNR decades [1, 10), [10, 100), [100, inf] (noise-free counted in the last), from
    the training distribution: (1 - p_hi - p_nf) log-U(train_snr) + p_hi log-U(train_high_snr) + p_nf noise-free."""
    edges = [1.0, 10.0, 100.0, math.inf]

    def logu_mass(lo, hi, a, b):
        a, b = max(a, lo), min(b, hi)
        return max(0.0, math.log(b / a) / math.log(hi / lo)) if b > a else 0.0

    p_nf, p_hi = cfg["train_noise_free_share"], cfg["train_high_snr_share"]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (1 - p_hi - p_nf) * logu_mass(*cfg["train_snr"], a, b) + p_hi * logu_mass(*cfg["train_high_snr"], a, b)
        out.append(m)
    out[-1] += p_nf
    return out


def snr_decade_weights(snr: Tensor, cfg: dict) -> Tensor:
    """Per-sample weight 1 / (n_decades * P(decade of its SNR)), so every decade contributes equally and E[w] = 1 under
    the training distribution. snr = inf (noise-free) falls in the top decade."""
    mass = snr_decade_masses(cfg)
    wd = torch.tensor([1.0 / (len(mass) * m) for m in mass], device=snr.device)
    idx = (snr >= 10).long() + (snr >= 100).long()
    return wd[idx]
