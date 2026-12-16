"""seg2 figures in the reference style of code/realdata/figures.py (slices 15/20/25, jet, CBF 0-80, ATT 0.5-3.0, 200 dpi):
LK2D and kira3_fix re-run with the seg2 fractions (results/realdata/seg2/<sub>/), NLLS-3 / NLLS-4 reused; plus a side-by-side
NLLS-4 | NLLS-3 | kira3_fix | LK2D at slice 20 and a GM / WM mask panel (pv > 0.7, old vs new).
Output: results/realdata/seg2/figures_seg2/<sub>_<model>.png, <sub>_side_by_side_slice20.png, <sub>_tissue_masks.png.
Usage: python code/realdata/seg2/figures2.py [extra LK2D tags, e.g. lk2d_s2 lk2d_s3]"""
from __future__ import annotations

import sys

import s2common as S  # noqa: I001

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figures as F  # noqa: E402

R = S.R
OUTF = S.OUT2 / "figures_seg2"
LABEL = dict(F.LABEL, lk2d_s2="KIRA-Lite-2D seed 2 (3 PLD)", lk2d_s3="KIRA-Lite-2D seed 3 (3 PLD)")
NEWMAPS = {"lk2d", "kira3_fix", "lk2d_s2", "lk2d_s3"}


def load(sid, m, k):
    d = S.OUT2 / sid if m in NEWMAPS else R.OUT / sid
    return F.ld(d / f"{m}_{k}.nii.gz") if hasattr(F, "ld") else np.asarray(F.nib.load(str(d / f"{m}_{k}.nii.gz")).dataobj, dtype=np.float64)


def main(extra):
    OUTF.mkdir(parents=True, exist_ok=True)
    paths = []
    for sid in R.subjects():
        sub = R.load_subject(sid)
        mask = sub["mask"]
        zs, note = F.slices_for(mask.shape[2])
        models = ["lk2d", "kira3_fix", "nlls3", "nlls4"] + list(extra)
        for m in models:
            c, a = load(sid, m, "cbf"), load(sid, m, "att")
            fig, axg = plt.subplots(len(zs), 2, figsize=(12, 12), facecolor="white")
            for i, z in enumerate(zs):
                F.panel(axg[i, 0], c, mask, z, "CBF")
                F.panel(axg[i, 1], a, mask, z, "ATT")
            src = "seg2 tissue fractions" if m in NEWMAPS else "maps unchanged (no tissue input)"
            fig.suptitle(f"{sid} - {LABEL[m]} ASL Results (Slices {', '.join(str(z) for z in zs)}){note}\n{src}", fontsize=13, fontweight="bold")
            fig.tight_layout()
            p = OUTF / f"{sid}_{m}.png"
            fig.savefig(p, dpi=200, facecolor="white")
            plt.close(fig)
            paths.append(p)
        z = zs[1]
        order = ("nlls4", "nlls3", "kira3_fix", "lk2d")
        fig, axg = plt.subplots(2, 4, figsize=(20, 9.5), facecolor="white")
        for j, m in enumerate(order):
            F.panel(axg[0, j], load(sid, m, "cbf"), mask, z, "CBF")
            F.panel(axg[1, j], load(sid, m, "att"), mask, z, "ATT")
            axg[0, j].set_title(f"{LABEL[m]}\n" + axg[0, j].get_title(), fontsize=10)
        fig.suptitle(f"{sid} - NLLS-4 | NLLS-3 | kira3_fix | KIRA-Lite-2D (slice {z}; seg2 tissue fractions)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        p = OUTF / f"{sid}_side_by_side_slice{z}.png"
        fig.savefig(p, dpi=200, facecolor="white")
        plt.close(fig)
        paths.append(p)
        # GM / WM masks used for the tissue statistics: old vs new
        po = np.moveaxis(np.asarray(F.nib.load(str(R.OUT / sid / "pv.nii.gz")).dataobj, dtype=np.float32), -1, 0)
        pn = S.load_pv(S.OUT2 / sid / "pv.nii.gz")
        br = sub["brain"]
        fig, axg = plt.subplots(2, len(zs), figsize=(15, 10), facecolor="white")
        for i, (nm, pv) in enumerate((("old 4-class GMM", po), ("seg2 Method A", pn))):
            for j, zz in enumerate(zs):
                rgb = np.zeros(mask.shape[:2] + (3,))
                rgb[..., 0] = br[:, :, zz] & (pv[0][:, :, zz] > 0.7)
                rgb[..., 2] = br[:, :, zz] & (pv[1][:, :, zz] > 0.7)
                rgb[..., 1] = 0.35 * (br[:, :, zz] & ~(rgb[..., 0] > 0) & ~(rgb[..., 2] > 0))
                axg[i, j].imshow(np.rot90(rgb))
                axg[i, j].set_title(f"{nm}, slice {zz}", fontsize=10)
                axg[i, j].axis("off")
        fig.suptitle(f"{sid} - tissue masks for the GM / WM statistics: GM > 0.7 (red), WM > 0.7 (blue), other brain (green)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        p = OUTF / f"{sid}_tissue_masks.png"
        fig.savefig(p, dpi=150, facecolor="white")
        plt.close(fig)
        paths.append(p)
    print("\n".join(str(p) for p in paths))


if __name__ == "__main__":
    main(sys.argv[1:])
