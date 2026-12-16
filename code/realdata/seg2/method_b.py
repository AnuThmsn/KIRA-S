"""Method B (results/realdata/seg2/README.md 1b): 3-class Gaussian mixture on the mean M0 inside brain = brain_mask & M0 > 500,
ASL resolution, posteriors as fractions; classes named by mean M0: CSF > GM > WM. Mask voxels with M0 <= 500: pv (0, 0, 1).
Output: results/realdata/seg2/<sub>/pv_B.nii.gz, method_b.json, qc_B_<sub>.png.
Usage: python code/realdata/seg2/method_b.py"""
from __future__ import annotations

import json
import time

import s2common as S  # noqa: I001

import numpy as np

R = S.R


def run(sid: str) -> dict:
    from sklearn.mixture import GaussianMixture
    t0 = time.time()
    sub = R.load_subject(sid)
    br = sub["brain"]
    v = sub["m0"][br][:, None]
    gm = GaussianMixture(3, random_state=0, n_init=3).fit(v)
    order = np.argsort(-gm.means_[:, 0])                     # descending mean: CSF, GM, WM
    p = gm.predict_proba(v)[:, order]                         # columns CSF, GM, WM
    pv = np.zeros((3,) + sub["shape"], dtype=np.float32)
    pv[0][br], pv[1][br], pv[2][br] = p[:, 1], p[:, 2], p[:, 0]
    pv[2][sub["mask"] & ~br] = 1.0
    S.save_pv(pv, sub, S.OUT2 / sid / "pv_B.nii.gz")
    res = dict(sid=sid, seconds=time.time() - t0, n_brain=int(br.sum()),
               class_means_m0=dict(CSF=float(gm.means_[order[0], 0]), GM=float(gm.means_[order[1], 0]), WM=float(gm.means_[order[2], 0])),
               class_sd_m0=dict(CSF=float(np.sqrt(gm.covariances_[order[0]].ravel()[0])), GM=float(np.sqrt(gm.covariances_[order[1]].ravel()[0])),
                                WM=float(np.sqrt(gm.covariances_[order[2]].ravel()[0]))),
               class_weights=dict(CSF=float(gm.weights_[order[0]]), GM=float(gm.weights_[order[1]]), WM=float(gm.weights_[order[2]])),
               fractions_brain=S.fractions(pv, br), n_gm07=int((br & (pv[0] > 0.7)).sum()), n_wm07=int((br & (pv[1] > 0.7)).sum()))
    res["plausible"] = S.plausible(res["fractions_brain"])
    (S.OUT2 / sid / "method_b.json").write_text(json.dumps(res, indent=1))
    qc(sub, pv, S.OUT2 / "qc" / f"qc_B_{sid}.png", f"{sid} - Method B (3-class GMM on mean M0)")
    return res


def qc(sub, pv, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zs = (15, 20, 25)
    fig, ax = plt.subplots(len(zs), 2, figsize=(9, 13))
    for i, z in enumerate(zs):
        m0 = np.rot90(sub["m0"][:, :, z])
        ax[i, 0].imshow(m0, cmap="gray")
        ax[i, 0].contour(np.rot90(pv[0][:, :, z]), [0.5], colors="r", linewidths=0.6)
        ax[i, 0].contour(np.rot90(pv[1][:, :, z]), [0.5], colors="c", linewidths=0.6)
        ax[i, 0].contour(np.rot90(sub["brain"][:, :, z]).astype(float), [0.5], colors="y", linewidths=0.5)
        ax[i, 0].set_title(f"M0, slice {z}: GM 0.5 (red), WM 0.5 (cyan), brain (yellow)", fontsize=8)
        ax[i, 1].imshow(np.clip(np.stack([np.rot90(pv[2][:, :, z]), np.rot90(pv[0][:, :, z]), np.rot90(pv[1][:, :, z])], -1), 0, 1))
        ax[i, 1].set_title("pv: R = CSF / non-brain, G = GM, B = WM", fontsize=8)
        for a in ax[i]:
            a.axis("off")
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    for sid in R.subjects():
        r = run(sid)
        print(sid, "%.0fs" % r["seconds"], "means", {k: round(v) for k, v in r["class_means_m0"].items()},
              "fractions", {k: round(v, 3) for k, v in r["fractions_brain"].items()}, "plausible", r["plausible"]["all"], flush=True)
