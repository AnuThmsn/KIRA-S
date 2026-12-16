"""Tissue fractions (pv: GM, WM, CSF) in ASL space for each subject (results/realdata/README.md section 1). No install:
- every Structural voxel is mapped to its ASL voxel through the header affines (scanner coordinates, no registration);
- structural voxels whose ASL voxel lies inside the brain mask are "in mask";
- bias correction: Structural / (Gaussian-smoothed Structural inside the mask), sigma 20 mm, computed on a 4x-downsampled grid;
- Gaussian mixture (scikit-learn, fitted on 400k in-mask voxels, seed 0) on the corrected intensities. The Structural is
  FLAIR-like (CSF dark, GM slightly brighter than WM) and the brain mask includes skull and scalp, so 4 classes are used:
  by ascending mean = dark (CSF, bone), WM, GM, bright (scalp fat, non-brain); pv_CSF = dark + bright (non-perfused).
  (The first run with 3 classes and T2 ordering mislabelled the brain as GM: GM fraction 0.68-0.79; superseded.)
- pv of an ASL voxel = mean posterior over the structural voxels inside it (sums to 1 in the mask).
Output (local): results/realdata/<sub>/pv.nii.gz (4-D, GM/WM/CSF), qc_segmentation.png, segment.json (timing, fractions).
Usage: python code/realdata/segment.py [sub-15 ...]"""
from __future__ import annotations

import json
import sys
import time

import nibabel as nib
import numpy as np
from scipy import ndimage

import rd_common as R

SIGMA_MM = 20.0
DS = 4
NFIT = 400_000


def map_to_asl(simg, sub):
    """Flat ASL index of every structural voxel (-1 outside the ASL grid or mask), computed in slabs."""
    T = np.linalg.inv(sub["affine"]) @ simg.affine
    sh = simg.shape[:3]
    out = np.full(sh, -1, dtype=np.int64)
    mask = sub["mask"]
    j, k = np.meshgrid(np.arange(sh[1]), np.arange(sh[2]), indexing="ij")
    for i0 in range(0, sh[0], 8):
        i1 = min(i0 + 8, sh[0])
        ii = np.arange(i0, i1)[:, None, None] * np.ones((1, sh[1], sh[2]))
        pts = np.stack([ii, np.broadcast_to(j, ii.shape), np.broadcast_to(k, ii.shape)], 0).reshape(3, -1)
        a = np.rint(T[:3, :3] @ pts + T[:3, 3:4]).astype(np.int64)
        ok = (a >= 0).all(0) & (a[0] < mask.shape[0]) & (a[1] < mask.shape[1]) & (a[2] < mask.shape[2])
        flat = np.full(a.shape[1], -1, dtype=np.int64)
        f = np.ravel_multi_index(tuple(a[:, ok]), mask.shape)
        flat[ok] = np.where(mask.ravel()[f], f, -1)
        out[i0:i1] = flat.reshape(i1 - i0, sh[1], sh[2])
    return out


def segment(sid: str) -> dict:
    from sklearn.mixture import GaussianMixture
    t0 = time.time()
    sub = R.load_subject(sid)
    simg = nib.load(str(sub["structural_path"]))
    S = np.asarray(simg.dataobj, dtype=np.float32)
    idx = map_to_asl(simg, sub)
    inm = idx >= 0
    # bias field on a downsampled grid
    zoom = np.array(simg.header.get_zooms()[:3]) * DS
    Sd, Md = (S * inm)[::DS, ::DS, ::DS], inm[::DS, ::DS, ::DS].astype(np.float32)
    sg = SIGMA_MM / zoom
    field = ndimage.gaussian_filter(Sd, sg) / np.maximum(ndimage.gaussian_filter(Md, sg), 1e-3)
    field = np.repeat(np.repeat(np.repeat(field, DS, 0), DS, 1), DS, 2)[:S.shape[0], :S.shape[1], :S.shape[2]]
    v = S[inm] / np.maximum(field[inm], 1e-3)
    fl = idx[inm]
    del field
    rng = np.random.default_rng(0)
    fit = v[rng.choice(v.size, size=min(NFIT, v.size), replace=False)][:, None]
    gm = GaussianMixture(4, random_state=0, n_init=3).fit(fit)
    order = np.argsort(gm.means_[:, 0])                     # ascending: dark (CSF/bone), WM, GM, bright (non-brain)
    p4 = np.concatenate([gm.predict_proba(v[i:i + 2_000_000, None]) for i in range(0, v.size, 2_000_000)])[:, order]
    post = np.stack([p4[:, 1], p4[:, 2], p4[:, 0] + p4[:, 3]], 1)   # WM, GM, CSF + non-brain
    del p4
    n = sub["mask"].size
    cnt = np.bincount(fl, minlength=n).astype(np.float64)
    pv = np.zeros((3,) + sub["mask"].shape, dtype=np.float32)
    for c, cls in enumerate((1, 0, 2)):                     # pv order GM, WM, CSF
        s = np.bincount(fl, weights=post[:, cls], minlength=n)
        pv[c] = np.where(cnt > 0, s / np.maximum(cnt, 1), 0).reshape(sub["mask"].shape)
    struct_asl = np.where(cnt > 0, np.bincount(fl, weights=v, minlength=n) / np.maximum(cnt, 1), 0).reshape(sub["mask"].shape)
    uncovered = int((sub["mask"].ravel() & (cnt == 0)).sum())
    if uncovered:                                           # mask voxels without structural coverage: training-mean fractions
        um = sub["mask"] & (cnt.reshape(sub["mask"].shape) == 0)
        for c, f in enumerate((0.4324, 0.4659, 0.0984)):
            pv[c][um] = f
    t_seg = time.time() - t0
    od = R.OUT / sid
    od.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.moveaxis(pv, 0, -1), sub["affine"]), str(od / "pv.nii.gz"))
    m = sub["mask"]
    res = dict(seconds=t_seg, structural_shape=list(S.shape), structural_voxels_in_mask=int(inm.sum()),
               gmm_means_sorted=[float(gm.means_[i, 0]) for i in order], gmm_sd_sorted=[float(np.sqrt(gm.covariances_[i].ravel()[0])) for i in order],
               gmm_weights_sorted=[float(gm.weights_[i]) for i in order],
               volume_fraction=dict(GM=float(pv[0][m].mean()), WM=float(pv[1][m].mean()), CSF=float(pv[2][m].mean())),
               gm07=int((pv[0][m] > 0.7).sum()), wm07=int((pv[1][m] > 0.7).sum()), uncovered_mask_voxels=uncovered)
    (od / "segment.json").write_text(json.dumps(res, indent=1))
    qc(sub, pv, struct_asl, od / "qc_segmentation.png")
    return res


def qc(sub, pv, struct_asl, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zs = [15, 20, 25]
    fig, ax = plt.subplots(len(zs), 3, figsize=(12, 12))
    for i, z in enumerate(zs):
        m0 = np.rot90(sub["m0"][:, :, z])
        st = np.rot90(struct_asl[:, :, z])
        g = np.rot90(pv[0][:, :, z])
        w = np.rot90(pv[1][:, :, z])
        ax[i, 0].imshow(m0, cmap="gray")
        ax[i, 0].contour(np.rot90(sub["mask"][:, :, z]).astype(float), [0.5], colors="y", linewidths=0.6)
        ax[i, 0].set_title(f"M0 + brain mask, slice {z}", fontsize=9)
        ax[i, 1].imshow(st, cmap="gray")
        ax[i, 1].contour(g, [0.5], colors="r", linewidths=0.5)
        ax[i, 1].contour(w, [0.5], colors="c", linewidths=0.5)
        ax[i, 1].set_title(f"Structural in ASL space; GM (red) / WM (cyan) 0.5", fontsize=9)
        rgb = np.stack([np.rot90(pv[2][:, :, z]), g, w], -1)
        ax[i, 2].imshow(np.clip(rgb, 0, 1))
        ax[i, 2].set_title("pv: R = CSF, G = GM, B = WM", fontsize=9)
        for a in ax[i]:
            a.axis("off")
    fig.suptitle(f"{sub['sid']} - segmentation QC (slices 15, 20, 25)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    for sid in (sys.argv[1:] or list(R.subjects())):
        r = segment(sid)
        print(sid, "%.0f s" % r["seconds"], {k: round(v, 3) for k, v in r["volume_fraction"].items()}, "GM>0.7", r["gm07"], "WM>0.7", r["wm07"],
              "means", [round(x) for x in r["gmm_means_sorted"]], "uncovered", r["uncovered_mask_voxels"])
