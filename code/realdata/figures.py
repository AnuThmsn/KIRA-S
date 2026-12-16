"""Real-data figures in the style of the reference "biji Dataset - NLLS ASL Results (Slices 15, 20, 25)" (the earlier
notebook's plotting cell: np.rot90(vol[:, :, z]), jet, CBF 0-80, ATT 0.5-3.0, one colour bar per panel, figsize 12 x 12,
200 dpi). Panel titles give the 1st-99th percentiles inside the brain mask of that slice; white outside the brain.
Output (local): results/realdata/figures/<sub>_<model>.png and <sub>_side_by_side_slice20.png.
Usage: python code/realdata/figures.py"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

import rd_common as R  # noqa: E402

OUTF = R.OUT / "figures"
LABEL = {"lk2d": "KIRA-Lite-2D (3 PLD)", "kira3_fix": "KIRA-3 fix (3D, 3 PLD)", "nlls3": "NLLS (3 PLD)", "nlls4": "NLLS (4 PLD)"}
SLICES = (15, 20, 25)


def cmap():
    c = matplotlib.colormaps["jet"].copy()
    c.set_bad("white")
    return c


def load(sid, m, k):
    return np.asarray(nib.load(str(R.OUT / sid / f"{m}_{k}.nii.gz")).dataobj, dtype=np.float64)


def slices_for(nz):
    if nz > max(SLICES):
        return list(SLICES), ""
    zs = [int(round(z / 40 * nz)) for z in SLICES]
    return zs, f" (fewer slices: relative positions of 15/20/25 of 40)"


def panel(ax, vol, mask, z, kind):
    s = np.where(mask[:, :, z], vol[:, :, z], np.nan)
    v = s[np.isfinite(s)]
    lo, hi = (np.percentile(v, 1), np.percentile(v, 99)) if v.size else (np.nan, np.nan)
    im = ax.imshow(np.rot90(s), cmap=cmap(), vmin=0 if kind == "CBF" else 0.5, vmax=80 if kind == "CBF" else 3.0)
    unit = "ml/100g/min" if kind == "CBF" else "s"
    d = 1 if kind == "CBF" else 2
    ax.set_title(f"{kind} Slice {z} ({lo:.{d}f}-{hi:.{d}f} {unit})", fontsize=10)
    ax.axis("off")
    plt.colorbar(im, ax=ax)


def main():
    OUTF.mkdir(parents=True, exist_ok=True)
    paths = []
    for sid in R.subjects():
        sub = R.load_subject(sid)
        mask = sub["mask"]
        zs, note = slices_for(mask.shape[2])
        for m, lab in LABEL.items():
            c, a = load(sid, m, "cbf"), load(sid, m, "att")
            fig, axg = plt.subplots(len(zs), 2, figsize=(12, 12), facecolor="white")
            for i, z in enumerate(zs):
                panel(axg[i, 0], c, mask, z, "CBF")
                panel(axg[i, 1], a, mask, z, "ATT")
            fig.suptitle(f"{sid} - {lab} ASL Results (Slices {', '.join(str(z) for z in zs)}){note}", fontsize=13, fontweight="bold")
            fig.tight_layout()
            p = OUTF / f"{sid}_{m}.png"
            fig.savefig(p, dpi=200, facecolor="white")
            plt.close(fig)
            paths.append(p)
        z = zs[1]
        order = ("nlls4", "nlls3", "kira3_fix", "lk2d")
        fig, axg = plt.subplots(2, 4, figsize=(20, 9.5), facecolor="white")
        for j, m in enumerate(order):
            panel(axg[0, j], load(sid, m, "cbf"), mask, z, "CBF")
            panel(axg[1, j], load(sid, m, "att"), mask, z, "ATT")
            axg[0, j].set_title(f"{LABEL[m]}\n" + axg[0, j].get_title(), fontsize=10)
        fig.suptitle(f"{sid} - NLLS-4 | NLLS-3 | kira3_fix | KIRA-Lite-2D (slice {z})", fontsize=13, fontweight="bold")
        fig.tight_layout()
        p = OUTF / f"{sid}_side_by_side_slice{z}.png"
        fig.savefig(p, dpi=200, facecolor="white")
        plt.close(fig)
        paths.append(p)
    print("\n".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
