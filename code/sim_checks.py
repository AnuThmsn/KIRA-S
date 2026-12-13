"""Simulator checks (brief v2, 4j): example figures, histograms and shares over 1,000 patches,
generation speed, same-seed determinism. Writes results/sim_checks.json and figures."""
import envguard  # noqa: F401  (must be first)

import json
import math
import sys
import time

import matplotlib
import numpy as np
import torch

import config
import diskguard
import kira_sim as ks
import physics as ph

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = envguard.KIRA_ROOT / "results"
EX = RES / "phantom_examples"


def example_figures(sim: ks.KiraSim, n: int = 8) -> None:
    EX.mkdir(parents=True, exist_ok=True)
    pld3, pld6 = ph.PHYS["pld3"], ph.PHYS["pld6"]
    for i in range(n):
        b = sim.sample(1, pld6, ks.SampleOpts(robust_share=0.0), seeds=[555 + i])
        b3 = ks.subset_acq(b, pld3)
        z = b["cbf"].shape[1] // 2
        nav = int(b["n_avg"][0])
        ybar = b["ybar"][0, :, z].cpu() / b["m0"][0][b["brain"][0]].median().item() * 100
        panels = [("GM frac", b["pv"][0, 0, z], "gray", (0, 1)), ("WM frac", b["pv"][0, 1, z], "gray", (0, 1)),
                  ("CSF frac", b["pv"][0, 2, z], "gray", (0, 1)), ("CBF", b["cbf"][0, z], "viridis", (0, 100)),
                  ("ATT (s)", b["att"][0, z], "magma", (0.3, 3.8)), ("ATT band A/B/C", b["band"][0, z], "Set2", (0, 2)),
                  ("regime PLD3", b3["regime"][0, z], "Set1", (0, 2)), ("regime PLD6", b["regime"][0, z], "Set1", (0, 2)),
                  ("lesion bits", b["lesion"][0, z], "tab10", (0, 15)), ("territory", b["terr"][0, z], "Pastel1", (0, 2))]
        for k in range(6):
            panels.append((f"PWI {pld6[k]} s (%M0)", ybar[k], "inferno", (0, float(ybar.max()))))
        fig, ax = plt.subplots(4, 4, figsize=(13, 11))
        for a, (t, im, cm, (lo, hi)) in zip(ax.flat, panels):
            h = a.imshow(im.float().cpu().numpy() * (b["brain"][0, z].cpu().numpy() if t.startswith(("CBF", "ATT", "reg")) else 1),
                         cmap=cm, vmin=lo, vmax=hi)
            a.set_title(t, fontsize=9)
            a.axis("off")
            plt.colorbar(h, ax=a, fraction=0.046)
        fig.suptitle(f"Example patch {i + 1}: SNR {b['snr'][0]:.1f}, N={nav}, slice z={z}")
        fig.tight_layout()
        diskguard.check("figure")
        fig.savefig(EX / f"example_{i + 1}.png", dpi=100)
        plt.close(fig)


def stats(sim: ks.KiraSim, n: int = 1000, B: int = 2) -> dict:
    pld3, pld6 = ph.PHYS["pld3"], ph.PHYS["pld6"]
    bins_c, bins_a = np.linspace(0, 150, 76), np.linspace(0.3, 3.8, 71)
    hc, ha = np.zeros(75), np.zeros(70)
    band, reg3, reg6 = np.zeros(3), np.zeros(3), np.zeros(3)
    snrs, gm_share, brain_share, robust, lesions = [], [], [], 0, np.zeros(4)
    t_gen = []
    for i in range(0, n, B):
        torch.cuda.synchronize()
        t0 = time.time()
        b = sim.sample(B, pld6, ks.SampleOpts(shortcut_noise=True), seed=10_000_000 + i)
        torch.cuda.synchronize()
        t_gen.append((time.time() - t0) / B)
        m = b["brain"]
        c, a = b["cbf"][m].cpu().numpy(), b["att"][m].cpu().numpy()
        hc += np.histogram(c, bins_c)[0]
        ha += np.histogram(a, bins_a)[0]
        band += np.bincount(b["band"][m].cpu().numpy(), minlength=3)
        reg6 += np.bincount(b["regime"][m].cpu().numpy(), minlength=3)
        reg3 += np.bincount(ks.subset_acq(b, pld3)["regime"][m].cpu().numpy(), minlength=3)
        snrs += b["snr"].tolist()
        gm_share.append(float(b["gm"].sum() / m.sum()))
        brain_share.append(float(m.float().mean()))
        robust += int(b["robust"].sum())
        les = b["lesion"]
        for j, bit in enumerate((1, 2, 4, 8)):
            lesions[j] += sum(int(((les[k] & bit) > 0).any()) for k in range(B))
        del b
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].bar(bins_c[:-1], hc / hc.sum(), width=2, align="edge")
    ax[0].set_title("CBF (brain voxels)")
    ax[1].bar(bins_a[:-1], ha / ha.sum(), width=0.05, align="edge")
    for x in ph.PHYS["att_bands"]:
        ax[1].axvline(x, color="k", ls="--")
    ax[1].set_title("ATT (brain voxels); band edges dashed")
    ax[2].hist(snrs, bins=np.logspace(math.log10(3), math.log10(30), 20))
    ax[2].set_xscale("log")
    ax[2].set_title("SNR per patch")
    fig.tight_layout()
    diskguard.check("figure")
    fig.savefig(RES / "sim_histograms.png", dpi=110)
    plt.close(fig)
    tot = band.sum()
    return dict(n_patches=n, band_share_A_B_C=(band / tot).round(4).tolist(),
                regime_share_pld3=(reg3 / tot).round(4).tolist(), regime_share_pld6=(reg6 / tot).round(4).tolist(),
                mean_brain_voxels=float(np.mean(brain_share) * np.prod(sim.shape)),
                gm_share_of_brain=float(np.mean(gm_share)), robust_share=robust / n,
                lesion_patch_share=dict(zip(("stenosis", "infarct", "hyper", "independent"), (lesions / n).round(3).tolist())),
                snr_median=float(np.median(snrs)), gen_s_per_patch=float(np.median(t_gen)),
                cbf_mean=float((hc * (bins_c[:-1] + 1)).sum() / hc.sum()))


def determinism(sim: ks.KiraSim) -> bool:
    a = sim.sample(1, ph.PHYS["pld6"], seed=31337)
    b = sim.sample(1, ph.PHYS["pld6"], seed=31337)
    keys = ("ybar", "sig", "cbf", "att", "pv", "m0", "lesion")
    return all(torch.equal(a[k], b[k]) for k in keys)


def main() -> None:
    cfg = config.load()
    sim = ks.KiraSim(cfg)
    assert sim.bank is not None, "tree bank missing"
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    example_figures(sim)
    rep = stats(sim, n)
    rep["determinism_same_seed"] = determinism(sim)
    rep["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (RES / "sim_checks.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
