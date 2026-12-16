"""Bench-H shared pieces: test-set iterators (test_main, test_snr_slab), base mask, voxel inputs, subset masks."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "code", ROOT / "code" / "signal", ROOT / "experiments" / "e7code", ROOT / "experiments" / "litecode",
          ROOT / "experiments" / "kscode", ROOT / "code" / "bench_h"):
    sys.path.insert(0, str(p))
import sig_common as sc  # noqa: E402,I001  (envguard first)

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
import eval_sets as es  # noqa: E402
import physics as ph  # noqa: E402
import sig_eval as SE  # noqa: E402

OUT = ROOT / "results" / "bench_h"
EVAL = OUT / "eval"
PLD3 = list(ph.PHYS["pld3"])
LEVELS = list(sc.LEVEL_NAMES)          # noise-free, 10, 20, 30, 40, 50
SUBSET = OUT / "subset_idx.npz"


def one(d, b):
    Bc = d["cbf"].shape[0]
    return {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}


def base_mask(db):
    return db["brain"] & ((db["pv"][:, 0] >= 0.5) | (db["pv"][:, 1] >= 0.5))


def iter_main(n=None):
    cfg = config.load()
    P = n or json.loads((es.set_dir(cfg, "test_main") / "manifest.json").read_text())["n"]
    p = 0
    for d in es.iter_chunks(cfg, "test_main"):
        for b in range(d["cbf"].shape[0]):
            yield p, one(d, b)
            p += 1
            if p >= P:
                return


def iter_slab(level, n=None):
    p = 0
    for d in SE.iter_dir(sc.DATA / "test_snr_slab" / level.replace("-", "_")):
        for b in range(d["cbf"].shape[0]):
            if n is not None and p >= n:
                return
            yield p, one(d, b)
            p += 1


def vox_inputs(db, mask):
    """dM/M0 and sigma_hat/M0 at the PLD3 channels for the voxels in mask [1, Z, Y, X] -> y, s [n, 3] (as eval_lite2d)."""
    m = mask[0]
    m0 = db["m0"][0][m].clamp(min=1e-8)
    y = (db["ybar"][0][:, m] / m0)[sc.IDX3].t().contiguous().float()
    s = (db["sig"][0][:, m] / m0)[sc.IDX3].t().contiguous().float()
    return y, s


def scatter(db, mask, c, a):
    pc, pa = torch.zeros_like(db["cbf"]), torch.zeros_like(db["att"])
    pc[mask] = torch.as_tensor(c, dtype=pc.dtype, device=pc.device)
    pa[mask] = torch.as_tensor(a, dtype=pa.dtype, device=pa.device)
    return dict(cbf=pc, att=pa)


def load_subset():
    z = np.load(SUBSET)
    return z["main"], z["slab"]


def subset_mask(db, idx_row):
    idx = idx_row[idx_row >= 0]
    m = torch.zeros(db["cbf"][0].numel(), dtype=torch.bool, device=db["cbf"].device)
    m[torch.as_tensor(idx, device=m.device, dtype=torch.long)] = True
    m = m.reshape(db["cbf"].shape)
    assert bool((m & ~base_mask(db)).sum() == 0)
    return m
