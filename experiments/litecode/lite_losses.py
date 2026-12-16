"""KIRA-Lite losses (urgent job, step 2). Every term is per sample; reductions take per-sample weights.

  att_nll      ATT 3-component mixture NLL (= ks_losses.att_nll_ps)
  lcbf_nll     log-CBF 2-component mixture NLL; target log(max(CBF, CBF_FLOOR)) (CBF = 0 has no log; 0.15 % of the
               training truths are < 1 ml/100 g/min)
  beta-NLL     both NLLs x sg(mixture variance)^beta, normalised to mean 1 over the samples it applies to (beta = 1)
  regime CE    on the ATT mixture logits (decay / inflow / no arrival), weight 0.2
  aux          (log sigma_pred - log sigma_true)^2, sigma_true = sigma_pwi / sqrt(N) (noisy samples only), weight 0.1
  resynth      Buxton re-synthesis at the acquired + dense PLDs >= the first acquired, / sigma, clipped at 10, weight 0.1
  distill      (L1, distillation-set samples only) 0.5 x [z-MSE of log(CBF + 1) and ATT point estimates to the Bayes
               posterior means] + 0.5 x [Gaussian KL(Bayes || model) of log(CBF + 1) and ATT], weight 1.0
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

LOG2PI = math.log(2 * math.pi)
CBF_FLOOR = 1.0


def mix_nll(t: Tensor, w_logit: Tensor, mu: Tensor, var: Tensor) -> Tensor:
    """Per-sample -log sum_r softmax(w_logit)_r N(t; mu_r, var_r). t [B]; others [B, R]."""
    lp = -0.5 * (LOG2PI + torch.log(var) + (t[:, None] - mu) ** 2 / var) + torch.log_softmax(w_logit, 1)
    return -torch.logsumexp(lp, 1)


def att_nll(o: dict, att: Tensor) -> Tensor:
    return mix_nll(att.float(), o["router_logits"], o["mu"], o["logvar"].exp())


def lcbf_nll(o: dict, cbf: Tensor) -> Tensor:
    return mix_nll(torch.log(cbf.float().clamp(min=CBF_FLOOR)), o["mix_logit"], o["mix_m"], o["mix_v"])


def mix_var(w_logit: Tensor, mu: Tensor, var: Tensor) -> Tensor:
    w = torch.softmax(w_logit, 1)
    m = (w * mu).sum(1)
    return ((w * (var + mu ** 2)).sum(1) - m ** 2).clamp(min=1e-8)


def beta_w(var: Tensor, beta: float) -> Tensor:
    if not beta:
        return torch.ones_like(var)
    w = var.detach() ** beta
    return w / w.mean()


def gauss_kl(mp: Tensor, vp: Tensor, mq: Tensor, vq: Tensor) -> Tensor:
    """KL(N(mp, vp) || N(mq, vq)) per sample."""
    return 0.5 * (torch.log(vq / vp) + (vp + (mp - mq) ** 2) / vq - 1.0)


def truth_terms(o: dict, cbf: Tensor, att: Tensor, reg: Tensor, beta: float) -> dict:
    """Per-sample truth-target NLL / CE terms (beta weights normalised over these samples)."""
    a = att_nll(o, att) * beta_w(o["att_var"], beta)
    c = lcbf_nll(o, cbf) * beta_w(mix_var(o["mix_logit"], o["mix_m"], o["mix_v"]), beta)
    ce = torch.nn.functional.cross_entropy(o["router_logits"], reg.long(), reduction="none")
    return dict(att_nll=a, cbf_nll=c, regime=ce)


def aux_term(o: dict, sig_true: Tensor) -> tuple[Tensor, Tensor]:
    """(per-sample squared error, mask of noisy samples). sig_true = sigma of ybar (0 for noise-free)."""
    ok = sig_true > 0
    t = torch.log(torch.where(ok, sig_true, torch.ones_like(sig_true)))
    return (o["log_sigma"] - t) ** 2, ok.float()


def distill_terms(o: dict, b: dict, sd_lc: float, sd_att: float) -> Tensor:
    """b: Bayes targets lc_mean, lc_var (log(CBF + 1)), att_mean, att_var. Per sample."""
    mse = 0.5 * (((o["lc_mu"] - b["lc_mean"]) / sd_lc) ** 2 + ((o["att"] - b["att_mean"]) / sd_att) ** 2)
    kl = 0.5 * (gauss_kl(b["lc_mean"], b["lc_var"], o["lc_mu"], o["lc_var"])
                + gauss_kl(b["att_mean"], b["att_var"], o["att"], o["att_var"]))
    return 0.5 * mse + 0.5 * kl
