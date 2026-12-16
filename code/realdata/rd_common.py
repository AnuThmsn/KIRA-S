"""Real-data common code (results/realdata/README.md). Read-only access to s8 work/newdata; outputs only under
results/realdata/ (git-ignored). Subjects are addressed by ID only (sub-15, sub-16, sub-17); folder names never leave here.

Conventions (user, 2026-12-16; from the earlier real-data Bayesian notebook in the project root (bayesian_nifti_<subject>_final.ipynb) on these files):
- dM = Perfusion / 100 (scanner normalisation); M0 = |mean of the four M0 volumes|; voxels with M0 <= 500 excluded
  (brain = brain_mask & M0 > 500); tau 1.8 s, T1b 1.65 s, alpha 0.85, lambda 0.9 (= configs/physics.yaml).
- Every series is put on the brain-mask grid: identical affine -> used as is; different affine (sub-17's 2025 / 2525 / 3025
  series, 3-5 mm shifts) -> resampled by the header affines (world coordinates, trilinear).
- Arrays are kept in the files' (x, y, z) RAS order here; to_model() turns them into KIRA's [B, ., Z, Y, X].
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import envguard  # noqa: E402,F401  (D: only; must precede torch users)

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = envguard.KIRA_ROOT
DATA = ROOT.parent / "newdata"
OUT = ROOT / "results" / "realdata"
PLD_MS = (1525, 2025, 2525, 3025)
PLD_S = {1525: 1.525, 2025: 2.025, 2525: 2.525, 3025: 3.025}
MODEL_PLDS = (1525, 2025, 3025)          # 2525 held out
HELD_OUT = 2525
PERF_SCALE = 100.0
M0_MIN = 500.0
assert str(OUT).lower().startswith("d:"), "real-data outputs must stay on D:"


def subjects() -> dict[str, Path]:
    out = {}
    for d in sorted(DATA.iterdir()):
        m = re.match(r"^(\d+)\s", d.name)
        if d.is_dir() and m:
            out[f"sub-{m.group(1)}"] = d
    return out


def _find(d: Path, stem: str) -> Path:
    for f in d.iterdir():
        if f.is_file() and f.name.lower() == f"{stem.lower()}.nii.gz":
            return f
    raise FileNotFoundError(f"{stem} missing")


def to_grid(img, ref) -> tuple[np.ndarray, bool]:
    """Image data on the reference grid: (array, resampled?)."""
    a = np.asarray(img.dataobj, dtype=np.float64)
    if img.shape[:3] == ref.shape[:3] and np.allclose(img.affine, ref.affine, atol=1e-3):
        return a, False
    M = np.linalg.inv(img.affine) @ ref.affine                 # ref voxel -> img voxel
    return ndimage.affine_transform(a, M[:3, :3], offset=M[:3, 3], output_shape=ref.shape[:3], order=1, mode="constant", cval=0.0), True


def load_subject(sid: str) -> dict:
    d = subjects()[sid]
    mimg = nib.load(str(_find(d, "brain_mask")))
    mask = np.asarray(mimg.dataobj) > 0
    perf_raw, dm, m0s, resampled = {}, {}, {}, []
    for p in PLD_MS:
        a, r = to_grid(nib.load(str(_find(d, f"Perfusion_{p}"))), mimg)
        perf_raw[p] = a
        dm[p] = a / PERF_SCALE
        if r:
            resampled.append(f"Perfusion_{p}")
        b, r = to_grid(nib.load(str(_find(d, f"M0_{p}"))), mimg)
        m0s[p] = b
        if r:
            resampled.append(f"M0_{p}")
    m0 = np.abs(np.mean(np.stack([m0s[p] for p in PLD_MS]), 0))
    brain = mask & (m0 > M0_MIN)
    return dict(sid=sid, affine=mimg.affine, header=mimg.header, shape=mask.shape, mask=mask, brain=brain, dm=dm,
                perf_raw=perf_raw, m0=m0, m0s=m0s, resampled=resampled, zooms=tuple(float(z) for z in mimg.header.get_zooms()[:3]),
                structural_path=_find(d, "Structural"))


def save_nii(arr: np.ndarray, sub: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert str(path).lower().startswith(str(OUT).lower()), "real-data maps only under results/realdata"
    nib.save(nib.Nifti1Image(arr.astype(np.float32), sub["affine"]), str(path))


# ---------------------------------------------------------------- noise (user's choice A, 2026-12-16)
def background(sub: dict) -> np.ndarray:
    """Outside the brain mask and away from the head: M0_mean < 5 % of the brain-median M0, dilated 3 voxels with the mask."""
    head = sub["m0"] >= 0.05 * np.median(sub["m0"][sub["brain"]])
    head = ndimage.binary_dilation(head | sub["mask"], iterations=3)
    return ~head


def sigma_k(sub: dict) -> dict:
    """sigma_k per PLD (dM units) = 1.4826 * MAD of the positive background values, using only background voxels at least
    2 voxels from any exact-zero (scanner-masked) voxel: the non-zero region is eroded twice (3x3x3), so interpolation into
    the scanner mask (sub-17's resampled series) does not enter. Returns {pld_ms: dict(sigma, n, offset_mean)}."""
    bg = background(sub)
    out = {}
    for p in PLD_MS:
        x = sub["dm"][p]
        nz = ndimage.binary_erosion(x != 0, structure=np.ones((3, 3, 3)), iterations=2)
        v = x[bg & nz & (x > 0)]
        med = np.median(v)
        out[p] = dict(sigma=float(1.4826 * np.median(np.abs(v - med))), n=int(v.size), offset_mean=float(v.mean()), offset_median=float(med))
    return out
