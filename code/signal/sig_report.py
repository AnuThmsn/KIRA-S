"""Tables and figures for the signal experiment -> results/signal/.
signal_table.md, snr_sweep_table.md (+ snr_sweep_ci.csv), snr_sweep_signal.png, snr_sweep_slab.png,
signal_learning_curves.png. Usage: python signal/sig_report.py"""
import sig_common as sc  # noqa: I001

import csv
import json

import matplotlib
import numpy as np
import torch

import metrics as MX
import os  # noqa: E402
if int(os.environ.get("KIRA_SIG_SMOKE", "0")):
    sc.RES = sc.ROOT / "tmp" / "signal_smoke"

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["KIRA-S3", "KIRA-S6", "MLP-3", "MLP-6", "NLLS-3", "NLLS-6", "KIRA-3", "KIRA-6"]
FAMILY = {"KIRA-S": "#257de0", "MLP": "#f47230", "NLLS": "#00b894", "KIRA": "#f2a600"}   # validated categorical slots 1-4
MARK = {"KIRA-S": "o", "MLP": "s", "NLLS": "^", "KIRA": "D"}
SPATIAL = {"KIRA-3", "KIRA-6"}
UNIT = {"cbf": "mL/100 g/min", "att": "s"}
STRATUM_TITLE = dict(all="Overall", brain="All brain voxels", gm="Grey matter", wm="White matter",
                     bandA="ATT band A (< 1.525 s)", bandB="ATT band B (1.525-2.525 s)", bandC="ATT band C (> 2.525 s)")


def family(n: str) -> str:
    return n.split("-")[0] if not n.startswith("KIRA-S") else "KIRA-S"


def k_of(n: str) -> int:
    return 3 if n.endswith("3") else 6


def fmt(t, d):
    v, lo, hi = t
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(v) else "n/a"


class Stats:
    def __init__(self):
        z = np.load(sc.RES / "eval_stats.npz")
        self.s = {k.replace("~", "/"): z[k] for k in z.files}
        j = json.loads((sc.RES / "eval_strata.json").read_text())
        self.strata = j["strata"]
        self._idx = {}

    def methods(self, set_key):
        return [m for m in ORDER if f"{set_key}|{m}" in self.s]

    def ci(self, set_key, m, stratum, tgt):
        a = self.s[f"{set_key}|{m}"][0 if tgt == "cbf" else 1][:, self.strata[set_key].index(stratum)]
        P = a.shape[0]
        if P not in self._idx:
            self._idx[P] = MX.boot_idx(P)
        return MX.pooled_ci(a, self._idx[P])


def block_table(S, set_key, stratum, title):
    lines = [f"#### {title}", ""]
    for tgt in ("cbf", "att"):
        d = 2 if tgt == "cbf" else 3
        lines += [f"**{tgt.upper()}** ({UNIT[tgt]})", "", "| Method | PLDs | MAE | RMSE | Lin's CCC | n |", "|---|---|---|---|---|---|"]
        for m in S.methods(set_key):
            r = S.ci(set_key, m, stratum, tgt)
            lines.append(f"| {m} | {k_of(m)} | {fmt(r['mae'], d)} | {fmt(r['rmse'], d)} | {fmt(r['ccc'], 3)} | {r['n_voxels']:,} |")
        lines.append("")
    return lines


def training_summary():
    rows = ["| Model | Params | Epochs run | Stopping | Best epoch | Training signals | Time (min) | Best val loss |",
            "|---|---|---|---|---|---|---|---|"]
    hist = {}
    for run, nm in (("kiras6", "KIRA-S6"), ("kiras3", "KIRA-S3"), ("mlp6", "MLP-6"), ("mlp3", "MLP-3")):
        d = sc.CKPT / run
        eps = sorted(d.glob("epoch_*[0-9].pt"))
        if not eps:
            rows.append(f"| {nm} | - | not trained | | | | | |")
            continue
        st = torch.load(eps[-1], map_location="cpu", weights_only=False)["state"]
        hist[nm] = st
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        ex = meta.get("extra", meta)
        stop = ex.get("stop", "running" if not (d / "FINISHED").exists() else "?")
        rows.append(f"| {nm} | {ex.get('params', '')} | {st['epoch']} | {stop} | {st['best_epoch']} | {st['signals']:,} | "
                    f"{st['train_time_s'] / 60:.1f} | {st['best']:.5g} |")
    return rows, hist


def fig_learning(hist):
    if not hist:
        return
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    for nm, st in hist.items():
        h = st["history"]
        e = [r["epoch"] for r in h]
        kw = dict(color=FAMILY[family(nm)], ls="-" if k_of(nm) == 3 else "--", lw=2, label=nm)
        ax[0].plot(e, [r["train_loss"] for r in h], **kw)
        ax[1].plot(e, [r["val_loss"] for r in h], **kw)
        ax[1].plot([st["best_epoch"]], [st["best"]], marker=MARK[family(nm)], ms=8, color=kw["color"], mec="white", mew=2)
        ax[2].plot(e, [r["val_mae_cbf"] for r in h], **kw)
        ax[3].plot(e, [r["val_mae_att"] for r in h], **kw)
    for a, t in zip(ax, ("train loss (own loss per model)", "val loss (marker = best epoch)", "val CBF MAE (mL/100 g/min)",
                         "val ATT MAE (s)")):
        a.set_title(t, fontsize=10)
        a.set_xlabel("epoch (2,000,000 fresh-noise signals each)")
        a.grid(alpha=0.25, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Signal models — learning curves (KIRA-S: NLL-based loss; MLP: MSE on standardised targets — not comparable)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(sc.RES / "signal_learning_curves.png", dpi=150)
    plt.close(fig)


def sweep_tables(S, prefix, title, lines, csv_rows):
    levels = sc.LEVEL_NAMES
    keys = [f"{prefix}/{l}" for l in levels]
    if not all(k in S.strata for k in keys):
        lines += [f"## {title}: not evaluated", ""]
        return
    meths = S.methods(keys[0])
    lines += [f"## {title}", ""]
    for stratum in ("all", "bandA", "bandB", "bandC"):
        lines += [f"### {STRATUM_TITLE[stratum]}", ""]
        for tgt in ("cbf", "att"):
            d = 2 if tgt == "cbf" else 3
            head = "| Method | PLDs | " + " | ".join(f"{l}: MAE | RMSE | CCC" for l in levels) + " |"
            lines += [f"**{tgt.upper()}** ({UNIT[tgt]})", "", head, "|---|---|" + "---|" * (3 * len(levels))]
            for m in meths:
                cells = []
                for l, k in zip(levels, keys):
                    r = S.ci(k, m, stratum, tgt)
                    mark = "†" if (m in SPATIAL and l in ("40", "50", "noise-free")) else ""
                    cells.append(f"{r['mae'][0]:.{d}f}{mark} | {r['rmse'][0]:.{d}f}{mark} | {r['ccc'][0]:.3f}{mark}")
                    for met in ("mae", "rmse", "ccc"):
                        csv_rows.append([prefix, stratum, tgt, m, l, met, *r[met], r["n_voxels"]])
                lines.append(f"| {m} | {k_of(m)} | " + " | ".join(cells) + " |")
            lines.append("")


def fig_sweep(S, prefix, fname, title):
    levels = sc.LEVEL_NAMES
    keys = [f"{prefix}/{l}" for l in levels]
    if not all(k in S.strata for k in keys):
        return
    xs = {"noise-free": 62.0, "10": 10, "20": 20, "30": 30, "40": 40, "50": 50}
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))
    for m in S.methods(keys[0]):
        fam = family(m)
        for ri, tgt in enumerate(("cbf", "att")):
            for ci, met in enumerate(("mae", "rmse", "ccc")):
                r = [S.ci(k, m, "all", tgt)[met] for k in keys]
                x = [xs[l] for l in levels]
                order = np.argsort(x)
                xo = [x[i] for i in order]
                v = [r[i][0] for i in order]
                lo = [r[i][1] for i in order]
                hi = [r[i][2] for i in order]
                a = ax[ri, ci]
                a.plot(xo, v, color=FAMILY[fam], ls="-" if k_of(m) == 3 else "--", lw=2, marker=MARK[fam], ms=8,
                       mec="white", mew=1.5, label=m)
                a.fill_between(xo, lo, hi, color=FAMILY[fam], alpha=0.12, lw=0)
    for ri, tgt in enumerate(("cbf", "att")):
        for ci, met in enumerate(("MAE", "RMSE", "Lin's CCC")):
            a = ax[ri, ci]
            a.set_xticks([10, 20, 30, 40, 50, 62])
            a.set_xticklabels(["10", "20", "30", "40", "50", "noise-\nfree"])
            a.set_xlabel("SNR (GM, one PWI, PLD 1.525 s)")
            a.set_title(f"{tgt.upper()} {met}" + (f" ({UNIT[tgt]})" if met != "Lin's CCC" else ""), fontsize=10)
            a.grid(alpha=0.25, lw=0.6)
            a.spines[["top", "right"]].set_visible(False)
            if met != "Lin's CCC":
                a.set_yscale("log")
            if prefix == "test_snr_slab":
                a.axvspan(35, 66, color="0.85", alpha=0.35, lw=0)
    if prefix == "test_snr_slab":
        ax[0, 0].text(50, ax[0, 0].get_ylim()[1], "outside spatial KIRA\ntraining range (3-30)", ha="center", va="top",
                      fontsize=8, color="0.3")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=8, frameon=False, fontsize=9)
    fig.suptitle(f"{title} — solid 3 PLDs, dashed 6 PLDs; band = 95 % bootstrap CI", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(sc.RES / fname, dpi=150)
    plt.close(fig)


def write_3v6(S) -> None:
    """3-PLD vs 6-PLD at each SNR level (overall), with 95 % CIs: KIRA-S3 vs S6 on both sweeps, KIRA-3 vs 6 on the slab sweep."""
    L = ["# 3-PLD vs 6-PLD at each SNR level (overall; 95 % bootstrap CIs)", "",
         "† spatial KIRA-3/6 outside their training range (SNR 3-30).", f"Signal-model σ̂ median floor: {sc.MED_FLOOR or 'off'}.", ""]
    for prefix, pairs, title in (("test_snr_signal", [("KIRA-S3", "KIRA-S6")], "test_snr_signal — 100,000 single voxels"),
                                 ("test_snr_slab", [("KIRA-S3", "KIRA-S6"), ("KIRA-3", "KIRA-6")],
                                  "test_snr_slab — 30 phantom patches, identical voxels")):
        keys = [f"{prefix}/{l}" for l in sc.LEVEL_NAMES]
        if not all(k in S.strata for k in keys):
            continue
        L += [f"## {title}", ""]
        for a, b in pairs:
            if f"{keys[0]}|{a}" not in S.s or f"{keys[0]}|{b}" not in S.s:
                continue
            for tgt in ("cbf", "att"):
                d = 2 if tgt == "cbf" else 3
                L += [f"### {a} vs {b} — {tgt.upper()} ({UNIT[tgt]})", "",
                      f"| SNR | {a} MAE | {b} MAE | {a} RMSE | {b} RMSE | {a} CCC | {b} CCC |", "|---|---|---|---|---|---|---|"]
                for l, k in zip(sc.LEVEL_NAMES, keys):
                    ra, rb = S.ci(k, a, "all", tgt), S.ci(k, b, "all", tgt)
                    mk = "†" if a in SPATIAL and l in ("40", "50", "noise-free") else ""
                    L.append(f"| {l}{mk} | {fmt(ra['mae'], d)} | {fmt(rb['mae'], d)} | {fmt(ra['rmse'], d)} | {fmt(rb['rmse'], d)} | "
                             f"{fmt(ra['ccc'], 3)} | {fmt(rb['ccc'], 3)} |")
                L.append("")
    (sc.RES / "snr_3v6_comparison.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    S = Stats()
    rows, hist = training_summary()
    fig_learning(hist)
    L = ["# Signal (voxel-wise) experiment — results", "",
         "Plain single-T1 Buxton, fixed constants, M0 = 1. KIRA-S = KIRA without spatial layers (M3 -> residual MLP trunk);",
         "MLP = 4x128 ReLU baseline; NLLS = Levenberg-Marquardt, 5 starts. Spatial KIRA-3/6 = final slab checkpoints.",
         "95 % bootstrap CIs (2,000 resamples) over blocks of 1,000 i.i.d. signals (test_signal) or over patches (test_voxels).",
         f"Signal-model σ̂ floors: 1e-4 ||y||; median floor {sc.MED_FLOOR or 'off'} (x the signal's median σ̂ over PLDs).",
         "", "## Training", "", *rows, "",
         "Learning curves: `signal_learning_curves.png`. Invariance tests (permutation, joint scale, K = 3/6 masking): "
         "`invariance_tests.json`.", ""]
    if "test_signal" in S.strata:
        L += ["## test_signal — 500,000 signals (N = 4, SNR log-uniform 2-60)", ""]
        for st in S.strata["test_signal"]:
            L += block_table(S, "test_signal", st, STRATUM_TITLE.get(st, f"SNR {st[4:]}"))
    if "test_voxels" in S.strata:
        L += ["## test_voxels — every brain voxel of test_main (300 patches)", "",
              "'Overall' uses the slab metric mask (GM or WM fraction >= 0.5), comparable with `results/main_table.md`.",
              "Signal models see one voxel at a time (dM/M0 = ybar / voxel M0); voxels are two-compartment GM/WM mixtures",
              "while the signal models were trained on single-compartment signals. Spatial KIRA-3/6 see the whole patch.", ""]
        for st in S.strata["test_voxels"]:
            L += block_table(S, "test_voxels", st, STRATUM_TITLE.get(st, f"SNR {st[4:]}"))
    (sc.RES / "signal_table.md").write_text("\n".join(L), encoding="utf-8")
    W = ["# SNR sweep", "",
         "Point estimates; 95 % CIs in `snr_sweep_ci.csv`. Levels: noise-free, 10, 20, 30, 40, 50 (N = 4).",
         "† spatial KIRA-3/6 at SNR 40, 50 and noise-free: outside their training range (SNR 3-30).",
         "Signal models (KIRA-S, MLP) were trained on SNR 2-60 (90 %), 60-200 (5 %) and noise-free (5 %), so every level is inside",
         "their training range. Noise-free inputs use the σ̂ floor 1e-4 ||y||.",
         "test_snr_signal: 100,000 fixed truths; test_snr_slab: 30 phantom patches (same phantoms at every level), "
         "all methods on identical voxels.", ""]
    csv_rows = [["set", "stratum", "target", "method", "level", "metric", "value", "ci_lo", "ci_hi", "n"]]
    sweep_tables(S, "test_snr_signal", "test_snr_signal (single voxels)", W, csv_rows)
    sweep_tables(S, "test_snr_slab", "test_snr_slab (phantom patches, voxel by voxel)", W, csv_rows)
    (sc.RES / "snr_sweep_table.md").write_text("\n".join(W), encoding="utf-8")
    with open(sc.RES / "snr_sweep_ci.csv", "w", newline="") as f:
        csv.writer(f).writerows(csv_rows)
    write_3v6(S)
    fig_sweep(S, "test_snr_signal", "snr_sweep_signal.png", "SNR sweep — test_snr_signal (100,000 voxels)")
    fig_sweep(S, "test_snr_slab", "snr_sweep_slab.png", "SNR sweep — test_snr_slab (30 patches, identical voxels)")
    print("signal tables and figures written")


if __name__ == "__main__":
    main()
