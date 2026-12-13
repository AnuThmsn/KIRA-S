"""Space-colonisation vessel trees -> ATT and territory fields (brief v2, 4c).

A tree is stored as nodes (position in voxels, normalised transit time, inlet id, depth).
Normalised time T_n = sum(segment_length * (1/v_decay)^depth) in voxels, so the transit time is
T_n * voxel_cm / v0. Rasterisation assigns each voxel the nearest node.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


@dataclass
class Tree:
    pos: Tensor      # [M, 3] float, voxel coordinates (z, y, x)
    tn: Tensor       # [M] normalised transit time (voxel units)
    inlet: Tensor    # [M] int, 0..n_inlets-1
    depth: Tensor    # [M] int


def _rand(g: torch.Generator, lo: float, hi: float, n=(), device="cuda") -> Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=g, device=device)


def grow_tree(shape: tuple[int, int, int], tcfg: dict, g: torch.Generator, device: str = "cuda") -> Tree:
    """Grow one tree from n_inlets inlets on one face of the box towards random attractors."""
    Z, Y, X = shape
    size = torch.tensor([Z, Y, X], dtype=torch.float32, device=device)
    n_att = int(torch.randint(tcfg["n_attractors"][0], tcfg["n_attractors"][1] + 1, (1,), generator=g, device=device))
    attr = torch.rand(n_att, 3, generator=g, device=device) * (size - 1)
    face_axis = 1 + int(torch.randint(0, 2, (1,), generator=g, device=device))   # a y or x face
    face_side = int(torch.randint(0, 2, (1,), generator=g, device=device))
    n_in = tcfg["n_inlets"]
    inl = torch.rand(n_in, 3, generator=g, device=device) * (size - 1)
    inl[:, face_axis] = 0.0 if face_side == 0 else float(size[face_axis] - 1)
    pos, tn = [inl], [torch.zeros(n_in, device=device)]
    inlet = [torch.arange(n_in, device=device)]
    depth = [torch.zeros(n_in, dtype=torch.long, device=device)]
    nchild = torch.zeros(n_in, dtype=torch.long, device=device)
    P, T, I, D = inl, tn[0], inlet[0], depth[0]
    alive = torch.ones(n_att, dtype=torch.bool, device=device)
    seg_lo, seg_hi = tcfg["seg_len"]
    growth = 1.0 / tcfg["v_decay"]
    for _ in range(tcfg["max_iter"]):
        A = attr[alive]
        if A.shape[0] == 0:
            break
        d = torch.cdist(A, P)                                   # [nA, M]
        near = d.argmin(1)
        vec = A - P[near]
        vec = vec / vec.norm(dim=1, keepdim=True).clamp(min=1e-6)
        M = P.shape[0]
        acc = torch.zeros(M, 3, device=device).index_add_(0, near, vec)
        cnt = torch.zeros(M, device=device).index_add_(0, near, torch.ones_like(near, dtype=torch.float32))
        grow = cnt > 0
        if not grow.any():
            break
        idx = grow.nonzero().squeeze(1)
        dirn = acc[idx] / acc[idx].norm(dim=1, keepdim=True).clamp(min=1e-6)
        seg = _rand(g, seg_lo, seg_hi, (idx.numel(),), device)
        newp = (P[idx] + dirn * seg[:, None]).clamp(min=torch.zeros_like(size), max=size - 1)
        newd = D[idx] + (nchild[idx] > 0).long()                # first child continues, later ones branch
        newt = T[idx] + seg * growth ** newd.float()
        nchild = nchild.index_add(0, idx, torch.ones_like(idx))
        P = torch.cat([P, newp]); T = torch.cat([T, newt]); I = torch.cat([I, I[idx]]); D = torch.cat([D, newd])
        nchild = torch.cat([nchild, torch.zeros(idx.numel(), dtype=torch.long, device=device)])
        # kill attractors reached by the new nodes
        dk = torch.cdist(attr, newp).min(1).values
        alive &= dk > tcfg["kill_radius"]
    return Tree(P, T, I, D)


def tree_bytes(t: Tree) -> int:
    return t.pos.shape[0] * (3 * 2 + 2 + 1 + 1)


# ---------------------------------------------------------------- rasterisation
def rasterise(t: Tree, shape: tuple[int, int, int], chunk: int = 8192) -> tuple[Tensor, Tensor]:
    """Nearest-node normalised transit time and inlet id for every voxel."""
    Z, Y, X = shape
    dev = t.pos.device
    zz, yy, xx = torch.meshgrid(torch.arange(Z, device=dev), torch.arange(Y, device=dev),
                                torch.arange(X, device=dev), indexing="ij")
    grid = torch.stack([zz, yy, xx], -1).reshape(-1, 3).float()
    tn = torch.empty(grid.shape[0], device=dev)
    inl = torch.empty(grid.shape[0], dtype=torch.long, device=dev)
    pos = t.pos.float()
    for s in range(0, grid.shape[0], chunk):
        dmin, j = torch.cdist(grid[s:s + chunk], pos).min(1)
        tn[s:s + chunk] = t.tn.float()[j] + dmin        # capillary bed: one extra voxel-length per voxel distance
        inl[s:s + chunk] = t.inlet.long()[j]
    return tn.reshape(shape), inl.reshape(shape)


def gaussian_smooth3d(x: Tensor, sigma: float) -> Tensor:
    """Separable Gaussian smoothing of a [..., Z, Y, X] tensor with replicate padding."""
    if sigma <= 0:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    shp = x.shape
    y = x.reshape(-1, 1, *shp[-3:])
    for axis in range(3):
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
        y = torch.nn.functional.pad(y, pad, mode="replicate")
        kshape = [1, 1, 1, 1, 1]
        kshape[2 + axis] = 2 * r + 1
        y = torch.nn.functional.conv3d(y, k.reshape(kshape))
    return y.reshape(shp)


# ---------------------------------------------------------------- bank
class TreeBank:
    """Pre-built rasterised trees: transit time as uint8 (per-tree scale) + inlet id as uint8.

    2 bytes/voxel, so 2,000 trees of 24x64x64 take about 393 MB.
    Sampling applies random flips, a random in-plane 90-degree rotation and spatial rescaling.
    """

    def __init__(self, path: Path, device: str = "cuda"):
        d = torch.load(path, map_location="cpu", weights_only=True)
        self.tq = d["tq"]                    # [n, Z, Y, X] uint8 (kept on CPU, ~200 KB each)
        self.inl = d["inl"]                  # [n, Z, Y, X] uint8
        self.tmax = d["tmax"]                # [n] float32
        self.device = device

    def __len__(self) -> int:
        return self.tq.shape[0]

    def sample(self, g: torch.Generator, shape: tuple[int, int, int], tcfg: dict) -> tuple[Tensor, Tensor]:
        """Return (normalised transit time, inlet id) fields of `shape`."""
        dev = self.device
        i = int(torch.randint(0, len(self), (1,), generator=g, device=dev))
        tn = self.tq[i].to(dev).float() * (float(self.tmax[i]) / 255.0)
        inl = self.inl[i].to(dev).long()
        for ax in range(3):
            if float(torch.rand(1, generator=g, device=dev)) < 0.5:
                tn, inl = tn.flip(ax), inl.flip(ax)
        if tn.shape[1] == tn.shape[2] and float(torch.rand(1, generator=g, device=dev)) < 0.5:
            tn, inl = tn.transpose(1, 2), inl.transpose(1, 2)
        sc = float(_rand(g, *tcfg["space_scale"], (), dev))
        # spatial rescale about the centre at the bank's own size (trilinear / nearest) ...
        bz, by, bx = tn.shape
        lin = [torch.linspace(-1, 1, n, device=dev) / sc for n in (bz, by, bx)]
        gz, gy, gx = torch.meshgrid(*lin, indexing="ij")
        grid = torch.stack([gx, gy, gz], -1)[None].clamp(-1, 1)
        tn = torch.nn.functional.grid_sample(tn[None, None], grid, mode="bilinear", align_corners=True)[0, 0]
        inl = torch.nn.functional.grid_sample(inl[None, None].float(), grid, mode="nearest",
                                              align_corners=True)[0, 0].long()
        # ... then a random crop when a smaller patch is requested (keeps the physical voxel scale)
        Z, Y, X = shape
        if (Z, Y, X) != (bz, by, bx):
            if Z > bz or Y > by or X > bx:
                raise ValueError(f"requested patch {shape} larger than bank trees {(bz, by, bx)}")
            o = [int(torch.randint(0, n - m + 1, (1,), generator=g, device=dev)) for n, m in ((bz, Z), (by, Y), (bx, X))]
            tn = tn[o[0]:o[0] + Z, o[1]:o[1] + Y, o[2]:o[2] + X]
            inl = inl[o[0]:o[0] + Z, o[1]:o[1] + Y, o[2]:o[2] + X]
        return tn * sc, inl


def build_bank(shape: tuple[int, int, int], tcfg: dict, out: Path, seed: int, log=print) -> None:
    """Build bank_size rasterised trees and save to `out`; resumable from a partial file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".partial.pt")
    n = tcfg["bank_size"]
    tq = torch.zeros(n, *shape, dtype=torch.uint8)
    inl = torch.zeros(n, *shape, dtype=torch.uint8)
    tmax = torch.zeros(n)
    start = 0
    if part.exists():
        d = torch.load(part, weights_only=True)
        start = int(d["done"])
        tq[:start], inl[:start], tmax[:start] = d["tq"][:start], d["inl"][:start], d["tmax"][:start]
        log(f"resuming tree bank from {start} trees")
    est_mb = n * 2 * int(np.prod(shape)) / 1e6
    if est_mb > tcfg["bank_max_mb"]:
        raise RuntimeError(f"tree bank would be {est_mb:.0f} MB > {tcfg['bank_max_mb']} MB")
    t0 = time.time()
    for i in range(start, n):
        g = torch.Generator(device="cuda").manual_seed(seed + i)
        t = grow_tree(shape, tcfg, g)
        f, k = rasterise(t, shape)
        tmax[i] = f.max().item()
        tq[i] = (f / tmax[i] * 255.0).round().clamp(0, 255).to(torch.uint8).cpu()
        inl[i] = k.to(torch.uint8).cpu()
        if (i + 1) % 50 == 0 or i + 1 == n:
            torch.save(dict(done=i + 1, tq=tq[:i + 1], inl=inl[:i + 1], tmax=tmax[:i + 1]), part)
            el = time.time() - t0
            log(f"tree {i + 1}/{n}  {el:.0f}s elapsed  ~{el / (i + 1 - start) * (n - i - 1) / 60:.0f} min left")
    torch.save(dict(tq=tq, inl=inl, tmax=tmax, shape=torch.tensor(shape)), out)
    part.unlink(missing_ok=True)
    log(f"tree bank written: {out} ({out.stat().st_size / 1e6:.1f} MB)")
