"""Batched Levenberg-Marquardt fit of the section 1a model on the GPU (NLLS baseline, residual basis).

Fits (CBF, ATT) per curve with box bounds (projected steps), several ATT starts, keeping the best.
"""
from __future__ import annotations

import torch
from torch import Tensor

import physics as ph


def _cost(y, wts, cbf, att, w, scale):
    r = scale * ph.buxton(cbf[:, None], att[:, None], w) - y
    return (wts * r * r).sum(1)


def fit_one_start(y: Tensor, w: Tensor, wts: Tensor, scale: Tensor, att0: float, bounds: dict,
                  iters: int = 40, lam0: float = 1e-2) -> tuple[Tensor, Tensor, Tensor]:
    """y [M, K]; w [K] or [M, K]; wts [M, K]; scale [M, 1] (signal = scale * buxton)."""
    M = y.shape[0]
    att = torch.full((M,), att0, device=y.device, dtype=y.dtype)
    s0 = scale * ph.buxton(torch.ones_like(att)[:, None], att[:, None], w)            # linear in CBF
    cbf = ((wts * y * s0).sum(1) / (wts * s0 * s0).sum(1).clamp(min=1e-20)).clamp(*bounds["cbf"])
    lam = torch.full((M,), lam0, device=y.device, dtype=y.dtype)
    cost = _cost(y, wts, cbf, att, w, scale)
    for _ in range(iters):
        f, jc, ja = ph.buxton_jac(cbf[:, None], att[:, None], w)
        r = scale * f - y
        jc, ja = scale * jc, scale * ja
        a11, a22, a12 = (wts * jc * jc).sum(1), (wts * ja * ja).sum(1), (wts * jc * ja).sum(1)
        g1, g2 = (wts * jc * r).sum(1), (wts * ja * r).sum(1)
        b11, b22 = a11 * (1 + lam) + 1e-20, a22 * (1 + lam) + 1e-20
        det = (b11 * b22 - a12 * a12).clamp(min=1e-30)
        d1 = -(b22 * g1 - a12 * g2) / det
        d2 = -(b11 * g2 - a12 * g1) / det
        c_new = (cbf + d1).clamp(*bounds["cbf"])
        a_new = (att + d2).clamp(*bounds["att"])
        new_cost = _cost(y, wts, c_new, a_new, w, scale)
        better = new_cost < cost
        cbf, att = torch.where(better, c_new, cbf), torch.where(better, a_new, att)
        cost = torch.where(better, new_cost, cost)
        lam = torch.where(better, lam * 0.3, lam * 10).clamp(1e-7, 1e7)
    return cbf, att, cost


def fit(y: Tensor, w: Tensor, wts: Tensor | None = None, scale: Tensor | None = None,
        starts=(0.5, 1.25, 2.0, 2.75, 3.5), bounds: dict | None = None, iters: int = 40,
        chunk: int = 200_000) -> tuple[Tensor, Tensor, Tensor]:
    """Best-of-starts LM fit. Returns cbf, att, weighted SSE (each [M])."""
    bounds = bounds or {"cbf": (0.0, 200.0), "att": (0.1, 4.0)}
    M = y.shape[0]
    wts = torch.ones_like(y) if wts is None else wts
    scale = torch.ones(M, 1, device=y.device, dtype=y.dtype) if scale is None else scale
    outs = []
    for s in range(0, M, chunk):
        sl = slice(s, s + chunk)
        ww = w if w.dim() == 1 else w[sl]
        best = None
        for a0 in starts:
            c, a, e = fit_one_start(y[sl], ww, wts[sl], scale[sl], a0, bounds, iters)
            if best is None:
                best = [c, a, e]
            else:
                m = e < best[2]
                best = [torch.where(m, c, best[0]), torch.where(m, a, best[1]), torch.where(m, e, best[2])]
        outs.append(best)
    return tuple(torch.cat([o[i] for o in outs]) for i in range(3))
