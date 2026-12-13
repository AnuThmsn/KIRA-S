"""Input preprocessing without weights (brief v2, 6.0). Always runs in fp32.

From raw averages to per-PLD mean ybar, noise sigma_hat and weights w, normalised by the
brain-median M0 (so PWIs are in units of a typical tissue M0).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

import physics as ph


def _box3(x: Tensor) -> Tensor:
    """3x3x3 box mean of [B, K, Z, Y, X] with replicate padding."""
    B, K = x.shape[:2]
    y = F.pad(x.reshape(B * K, 1, *x.shape[2:]), (1,) * 6, mode="replicate")
    return F.avg_pool3d(y, 3, stride=1).reshape(x.shape)


def _brain_median(x: Tensor, brain: Tensor) -> Tensor:
    """Median of x [B, ...] over brain voxels, per sample -> [B]."""
    out = []
    for b in range(x.shape[0]):
        v = x[b][brain[b]] if brain[b].any() else x[b].flatten()
        out.append(v.median())
    return torch.stack(out)


def summarise(y_avg: Tensor, n: int) -> tuple[Tensor, Tensor]:
    """Averages [B, K, n, Z, Y, X] (all valid) -> ybar and sigma_hat = std / sqrt(n), scanner units.

    n = 1 has no replicate variance: a local high-pass residual estimate is used instead.
    """
    y = y_avg.float()
    ybar = y.mean(2)
    if n > 1:
        var = y.var(2, unbiased=True)
    else:
        resid = ybar - _box3(ybar)
        var = _box3(resid ** 2) * (27.0 / 26.0)
    return ybar, (var / n).clamp(min=0).sqrt()


def from_averages(y_avg: Tensor, n_avg: Tensor, m0: Tensor, brain: Tensor) -> dict:
    """y_avg [B, K, N, Z, Y, X] (invalid averages beyond n_avg ignored) -> normalised ybar, sigma_hat, w."""
    parts = [summarise(y_avg[b:b + 1, :, :int(n_avg[b])], int(n_avg[b])) for b in range(y_avg.shape[0])]
    return finish(torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), n_avg, m0, brain)


def finish(ybar: Tensor, sig: Tensor, n_avg: Tensor, m0: Tensor, brain: Tensor, m0med: Tensor | None = None,
           normalise: bool = True) -> dict:
    """Small-N smoothing, floor, weights and M0 normalisation. ybar/sig in scanner units if normalise."""
    B = ybar.shape[0]
    if m0med is None:
        m0med = _brain_median(m0.float(), brain).clamp(min=ph.EPS)
    if normalise:
        scale = m0med.reshape(B, 1, 1, 1, 1)
        ybar, sig = ybar.float() / scale, sig.float() / scale
    small = (n_avg < 3).reshape(B, 1, 1, 1, 1)
    sig = torch.where(small, _box3(sig ** 2).sqrt(), sig)
    med = torch.stack([_brain_median(sig[:, k], brain) for k in range(sig.shape[1])], 1).median(1).values
    floor = (0.1 * med).clamp(min=ph.EPS).reshape(B, 1, 1, 1, 1)
    sig = torch.maximum(sig, floor)
    inv = 1.0 / sig ** 2
    w = inv / inv.mean(1, keepdim=True)
    return dict(ybar=ybar, sig=sig, w=w, m0rel=m0.float() / m0med.reshape(B, 1, 1, 1), m0med=m0med)


def model_inputs(batch: dict, plds_sub: list[float] | None = None) -> dict:
    """Build model inputs from a simulator batch (optionally sliced to a PLD subset)."""
    if plds_sub is not None:
        import kira_sim
        batch = kira_sim.subset_acq(batch, plds_sub)
    pre = finish(batch["ybar"], batch["sig"], batch["n_avg"], batch["m0"], batch["brain"])
    B, K = pre["ybar"].shape[:2]
    plds = batch["plds"].float()
    plds = plds[None].expand(B, -1) if plds.dim() == 1 else plds
    return dict(ybar=pre["ybar"], sig=pre["sig"], w=pre["w"], m0rel=pre["m0rel"], m0med=pre["m0med"],
                plds=plds, kmask=torch.ones(B, K, dtype=torch.bool, device=plds.device),
                tau=torch.full((B,), ph.TAU, device=plds.device), n_avg=batch["n_avg"].float(),
                pv=batch["pv"].float(), brain=batch["brain"])
