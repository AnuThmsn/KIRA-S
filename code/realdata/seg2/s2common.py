"""seg2 common paths and helpers (results/realdata/seg2/README.md). Adds code/realdata (rd_common, envguard) and
cache/pylib (antspyx) to sys.path. Outputs only under results/realdata/seg2/."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rd_common as R  # noqa: E402  (envguard first: D: only)

PYLIB = R.ROOT.parent / "cache" / "pylib"
if str(PYLIB) not in sys.path:
    sys.path.append(str(PYLIB))           # appended: system numpy / scipy stay first

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

OUT2 = R.OUT / "seg2"
assert str(OUT2).lower().startswith("d:")
PV_ORDER = ("GM", "WM", "CSF")


def save_pv(pv: np.ndarray, sub: dict, path: Path) -> None:
    """pv [3, x, y, z] (GM, WM, CSF) -> 4-D NIfTI (x, y, z, 3) as the old pv.nii.gz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    assert str(path).lower().startswith(str(OUT2).lower())
    nib.save(nib.Nifti1Image(np.moveaxis(pv, 0, -1).astype(np.float32), sub["affine"]), str(path))


def load_pv(path: Path) -> np.ndarray:
    return np.moveaxis(np.asarray(nib.load(str(path)).dataobj, dtype=np.float32), -1, 0)


def fractions(pv: np.ndarray, sel: np.ndarray) -> dict:
    return {k: float(pv[i][sel].mean()) for i, k in enumerate(PV_ORDER)}


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def plausible(fr: dict) -> dict:
    ok = dict(GM=0.35 <= fr["GM"] <= 0.60, WM=0.25 <= fr["WM"] <= 0.50, CSF=fr["CSF"] <= 0.30)
    ok["all"] = all(ok.values())
    return ok
