"""Real-data noise diagnosis (user's rule, 2026-12-16): per subject and PLD, on the background (outside the brain mask and
away from the head: M0_mean < 5 % of the brain-median M0, at least 3 voxels from any such head voxel):
- fraction of exact zeros; whether zeros are interleaved (salt and pepper) or contiguous (a mask): mean fraction of a zero
  voxel's 8 in-plane neighbours that are also zero (vs the zero fraction expected if interleaved at random), and the
  largest zero component; histogram of the positive values (PNG).
- estimators (all in dM units = Perfusion / 100):
  (a) clipped zero-mean Gaussian: sigma = sqrt(mean x^2 over positives); cross-check 1.2533 * mean(positives);
  (b) Rayleigh: sigma = mean / 1.2533 over the non-zero voxels;
  (2) within-brain: 1.4826 * MAD(x - 3x3 in-plane median(x)) / c, with c the same statistic on unit white noise
      (computed here by simulation), inside brain = mask & M0 > 500.
Rule: a) zeros ~50 % and interleaved -> (a); b) zeros contiguous and positives Rayleigh-like (no values near 0) -> (b);
c) otherwise stop. If the chosen estimate and (2) differ by > 1.5x, stop and ask.
Output (local): results/realdata/noise/{noise.json, noise.md, hist_<sub>.png}.
Usage: python code/realdata/noise_diag.py"""
from __future__ import annotations

import json

import numpy as np
from scipy import ndimage

import rd_common as R

OUT = R.OUT / "noise"


def white_noise_factor(n=256, reps=8, seed=0) -> float:
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(reps):
        x = rng.standard_normal((n, n))
        r = x - ndimage.median_filter(x, size=3, mode="reflect")
        v.append(1.4826 * np.median(np.abs(r - np.median(r))))
    return float(np.mean(v))


def background(sub) -> np.ndarray:
    head = sub["m0"] >= 0.05 * np.median(sub["m0"][sub["brain"]])
    head = ndimage.binary_dilation(head | sub["mask"], iterations=3)
    return ~head


def zero_layout(x, bg):
    z = (x == 0) & bg
    k = np.ones((3, 3, 1))
    k[1, 1, 0] = 0
    nz = ndimage.convolve(z.astype(float), k, mode="constant")
    nb = ndimage.convolve(bg.astype(float), k, mode="constant")
    sel = z & (nb > 0)
    neigh_zero = float(np.mean(nz[sel] / nb[sel])) if sel.any() else float("nan")
    lab, n = ndimage.label(z, structure=np.ones((3, 3, 3)))
    largest = int(np.bincount(lab.ravel())[1:].max()) if n else 0
    return float(z.sum() / bg.sum()), neigh_zero, largest, int(n)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    c = white_noise_factor()
    res = dict(white_noise_mad_factor=c, subjects={})
    for sid in R.subjects():
        sub = R.load_subject(sid)
        bg = background(sub)
        fig, axs = plt.subplots(1, 4, figsize=(14, 3), dpi=110)
        rs = {}
        for ai, p in enumerate(R.PLD_MS):
            x = sub["dm"][p]
            zf, nzf, largest, ncomp = zero_layout(x, bg)
            pos = x[bg & (x > 0)]
            nonzero = x[bg & (x != 0)]
            neg = int((x[bg] < 0).sum())
            s_a = float(np.sqrt(np.mean(pos ** 2)))
            s_a_x = float(1.2533 * pos.mean())
            s_b = float(nonzero.mean() / 1.2533)
            q = np.percentile(pos, [1, 5, 25, 50, 75, 95, 99])
            near0 = float(np.mean(pos < 0.25 * np.median(pos)))
            # within brain, 3x3 in-plane median residual
            xb = x.copy()
            r = xb - ndimage.median_filter(xb, size=(3, 3, 1), mode="reflect")
            rb = r[sub["brain"]]
            s_w = float(1.4826 * np.median(np.abs(rb - np.median(rb))) / c)
            rs[p] = dict(bg_voxels=int(bg.sum()), zero_frac=zf, zero_neighbour_zero_frac=nzf, largest_zero_component=largest,
                         n_zero_components=ncomp, negatives=neg, n_pos=int(pos.size), pos_percentiles_1_5_25_50_75_95_99=q.tolist(),
                         pos_frac_below_quarter_median=near0, sigma_halfnormal_rms=s_a, sigma_halfnormal_meanx1p2533=s_a_x,
                         sigma_rayleigh=s_b, sigma_within_brain=s_w)
            ax = axs[ai]
            ax.hist(pos, bins=120, color="0.3")
            ax.set_title(f"{sid} PLD {p}: positives (zeros {zf:.0%})", fontsize=8)
            ax.set_xlabel("background dM (Perfusion/100)", fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"hist_{sid}.png")
        plt.close(fig)
        res["subjects"][sid] = dict(resampled=sub["resampled"], plds=rs)
    (OUT / "noise.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Background noise diagnosis (dM = Perfusion / 100 units)", "", f"white-noise factor of the 3x3-median MAD statistic: {c:.4f}", "",
         "| Subject | PLD | bg voxels | zero frac | zero nbrs zero | largest zero comp. | neg | pos p1 / p50 / p99 | pos < ¼ median | σ half-normal rms | 1.2533·mean | σ Rayleigh | σ within brain |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid, s in res["subjects"].items():
        for p, r in s["plds"].items():
            q = r["pos_percentiles_1_5_25_50_75_95_99"]
            L.append(f"| {sid} | {p} | {r['bg_voxels']:,} | {r['zero_frac']:.3f} | {r['zero_neighbour_zero_frac']:.3f} | {r['largest_zero_component']:,} | "
                     f"{r['negatives']} | {q[0]:.2f} / {q[3]:.2f} / {q[6]:.2f} | {r['pos_frac_below_quarter_median']:.3f} | {r['sigma_halfnormal_rms']:.3f} | "
                     f"{r['sigma_halfnormal_meanx1p2533']:.3f} | {r['sigma_rayleigh']:.3f} | {r['sigma_within_brain']:.3f} |")
    (OUT / "noise.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
