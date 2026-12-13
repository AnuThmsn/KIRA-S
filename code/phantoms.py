"""Tissue phantoms on the GPU (brief v2, 4c): fractal GM/WM/CSF on a 4x finer grid, averaged down
to give partial-volume fractions, plus a convex brain mask and Gaussian random fields.

Written from scratch (NAP-ASL's phantoms.py is not available on this machine).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def urand(g: torch.Generator, lo: float, hi: float, device: str = "cuda") -> float:
    return lo + (hi - lo) * float(torch.rand(1, generator=g, device=device))


def _freq_radius(shape: tuple[int, ...], device: str) -> Tensor:
    axes = [torch.fft.fftfreq(n, device=device) for n in shape[:-1]] + [torch.fft.rfftfreq(shape[-1], device=device)]
    grids = torch.meshgrid(*axes, indexing="ij")
    return torch.sqrt(sum(a ** 2 for a in grids))


def fractal_noise(shape: tuple[int, int, int], beta: float, g: torch.Generator, device: str = "cuda") -> Tensor:
    """Zero-mean unit-SD noise with power spectrum ~ 1/|k|^beta."""
    white = torch.randn(shape, generator=g, device=device)
    spec = torch.fft.rfftn(white)
    k = _freq_radius(shape, device)
    k[(0,) * 3] = 1.0
    spec = spec * k.pow(-beta / 2)
    spec[(0,) * 3] = 0
    x = torch.fft.irfftn(spec, s=shape)
    return (x - x.mean()) / x.std().clamp(min=1e-8)


def gaussian_field(shape: tuple[int, int, int], corr_vox: float, g: torch.Generator, device: str = "cuda") -> Tensor:
    """Unit-SD Gaussian random field with Gaussian correlation length corr_vox (voxels)."""
    white = torch.randn(shape, generator=g, device=device)
    spec = torch.fft.rfftn(white)
    k = _freq_radius(shape, device)
    sigma = corr_vox / 2.0
    spec = spec * torch.exp(-2 * (math.pi * sigma * k) ** 2)
    x = torch.fft.irfftn(spec, s=shape)
    return (x - x.mean()) / x.std().clamp(min=1e-8)


def _quantile(x: Tensor, q: float, g: torch.Generator, n: int = 200_000) -> float:
    flat = x.flatten()
    if flat.numel() > n:
        flat = flat[torch.randint(0, flat.numel(), (n,), generator=g, device=x.device)]
    return float(torch.quantile(flat, q))


def convex_mask_fine(shape: tuple[int, int, int], edge: bool, g: torch.Generator, device: str = "cuda") -> Tensor:
    """Ellipsoidal brain mask (fine grid). If `edge`, its surface cuts through the patch."""
    Z, Y, X = shape
    zz, yy, xx = torch.meshgrid(*[torch.linspace(-1, 1, n, device=device) for n in shape], indexing="ij")
    if edge:
        r = [urand(g, 1.2, 2.5, device) for _ in range(3)]
        direction = torch.randn(3, generator=g, device=device)
        direction = direction / direction.norm()
        s = urand(g, 0.2, 0.8, device)   # surface crosses the patch at distance s from its centre along `direction`
        c = [-direction[i].item() * (r[i] - s) for i in range(3)]
    else:
        r = [urand(g, 3.0, 5.0, device) for _ in range(3)]
        c = [urand(g, -0.5, 0.5, device) for _ in range(3)]
    d = ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2
    return d <= 1.0


def tissue_maps(shape: tuple[int, int, int], tcfg: dict, g: torch.Generator, device: str = "cuda",
                fine_factor: int = 4) -> tuple[Tensor, Tensor]:
    """Return pv [3, Z, Y, X] (GM, WM, CSF fractions) and brain_mask [Z, Y, X] (brain fraction >= 0.5)."""
    fine = tuple(n * fine_factor for n in shape)
    edge = float(torch.rand(1, generator=g, device=device)) < tcfg["edge_prob"]
    mask = convex_mask_fine(fine, edge, g, device)
    n_gm = fractal_noise(fine, urand(g, *tcfg["noise_beta"], device), g, device)
    n_csf = fractal_noise(fine, urand(g, *tcfg["noise_beta"], device), g, device)
    inside = n_gm[mask] if mask.any() else n_gm.flatten()
    csf_thr = _quantile(n_csf[mask] if mask.any() else n_csf.flatten(), 1 - urand(g, *tcfg["csf_share"], device), g)
    gm_thr = _quantile(inside, 1 - urand(g, *tcfg["gm_share"], device), g)
    csf = mask & (n_csf > csf_thr)
    gm = mask & ~csf & (n_gm > gm_thr)
    wm = mask & ~csf & ~gm
    stack = torch.stack([gm, wm, csf]).float()[None]
    pv = F.avg_pool3d(stack, fine_factor)[0]
    brain = pv.sum(0) >= 0.5
    return pv, brain


def edge_mask(brain: Tensor, width: int = 2) -> Tensor:
    """Brain voxels within `width` voxels of a non-brain voxel or of the patch border."""
    outside = (~brain).float()[None, None]
    outside = F.pad(outside, (width,) * 6, value=1.0)
    near = F.max_pool3d(outside, 2 * width + 1, stride=1)[0, 0] > 0
    return brain & near


def blob_mask(shape: tuple[int, int, int], brain: Tensor, n: int, radius: tuple[float, float],
              g: torch.Generator, device: str = "cuda") -> Tensor:
    """Union of n ellipsoidal blobs centred on random brain voxels."""
    out = torch.zeros(shape, dtype=torch.bool, device=device)
    idx = brain.nonzero()
    if idx.shape[0] == 0:
        return out
    zz, yy, xx = torch.meshgrid(*[torch.arange(s, device=device, dtype=torch.float32) for s in shape], indexing="ij")
    for _ in range(n):
        c = idx[int(torch.randint(0, idx.shape[0], (1,), generator=g, device=device))].float()
        r = [urand(g, *radius, device) for _ in range(3)]
        d = ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2
        out |= d <= 1.0
    return out & brain
