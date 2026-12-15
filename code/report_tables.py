"""Tables, equivalence tests and figures from evaluate.py output (brief v2, 10b-10g).

Writes results/main_table.md/.csv, results/eval/*.md, results/eval/*.png, results/eval/summary.json.
"""
import envguard  # noqa: F401  (must be first)

import csv
import json

import matplotlib
import numpy as np
import torch

import diskguard
import metrics as MX
import physics as ph

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import os
from pathlib import Path
RES = Path(os.environ.get("KIRA_RES_OUT", envguard.KIRA_ROOT / "results"))
EV = RES / "eval"
ORDER = ["KIRA-3", "KIRA-3-D", "KIRA-6", "KIRA-6-2D", "NLLS-3", "NLLS-6", "Kim-3", "Kim-6", "Luciw-3", "Luciw-6", "QTMnet-3", "QTMnet-6"]
MARGINS = {"cbf": 2.0, "att": 0.05}        # pre-registered; never change
PAIRS = [("KIRA-3", "KIRA-6"), ("KIRA-3-D", "KIRA-6"), ("KIRA-3", "NLLS-3"), ("KIRA-6", "NLLS-6"), ("KIRA-3", "NLLS-6"), ("KIRA-6-2D", "KIRA-6")]
TGT = {"cbf": 0, "att": 1}
UNIT = {"cbf": "mL/100 g/min", "att": "s"}


def load(set_name: str) -> dict:
    z = np.load(EV / f"{set_name}_stats.npz", allow_pickle=False)
    names = [str(n) for n in z["names"]]
    return dict(names=[n for n in ORDER if n in names] + [n for n in names if n not in ORDER], strata=[str(s) for s in z["strata"]], snr=z["snr"],
                stats={n: z[f"stats_{n}"] for n in names}, z=z)


def n_plds(name: str) -> int:
    return 3 if name.endswith("-3") or name.startswith("KIRA-3") else 6


def fmt(t, d=3) -> str:
    v, lo, hi = t
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(v) else "n/a"


def table(D: dict, stratum: str, idx: np.ndarray, sel=None) -> dict:
    si = D["strata"].index(stratum)
    out = {}
    for n in D["names"]:
        out[n] = {t: MX.pooled_ci(D["stats"][n][ti, :, si], idx, sel) for t, ti in TGT.items()}
    return out


def md_block(res: dict, title: str) -> list[str]:
    lines = [f"### {title}", ""]
    for t in ("cbf", "att"):
        d = 2 if t == "cbf" else 3
        lines += [f"**{t.upper()}** ({UNIT[t]})", "", "| Method | PLDs | MAE | RMSE | Lin's CCC | voxels |", "|---|---|---|---|---|---|"]
        for n, r in res.items():
            lines.append(f"| {n} | {n_plds(n)} | {fmt(r[t]['mae'], d)} | {fmt(r[t]['rmse'], d)} | {fmt(r[t]['ccc'], 3)} | {r[t]['n_voxels']:,} |")
        lines.append("")
    return lines


def write_main(D: dict, idx: np.ndarray, summary: dict) -> None:
    res = table(D, "all", idx)
    summary["overall"] = res
    lines = ["# Main comparison table — test_main (300 paired patches)", "",
             "Pooled over brain voxels with GM or WM fraction >= 0.5. 95 % bootstrap CIs over patches (2,000 resamples).", ""]
    lines += md_block(res, "Overall")
    for st, title in (("bandA", "ATT band A (< 1.525 s)"), ("bandB", "ATT band B (1.525-2.525 s)"),
                      ("bandC", "ATT band C (> 2.525 s)"), ("gm", "Grey matter"), ("wm", "White matter")):
        r = table(D, st, idx)
        summary[st] = r
        lines += md_block(r, title)
    (RES / "main_table.md").write_text("\n".join(lines), encoding="utf-8")
    with open(RES / "main_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "target", "method", "plds", "metric", "value", "ci_lo", "ci_hi"])
        for st in ("all", "bandA", "bandB", "bandC", "gm", "wm"):
            for n, r in summary["overall" if st == "all" else st].items():
                for t in ("cbf", "att"):
                    for mt in ("mae", "rmse", "ccc", "bias"):
                        w.writerow([st, t, n, n_plds(n), mt, *r[t][mt]])


def write_strata(D: dict, idx: np.ndarray, summary: dict) -> None:
    lines = ["# Stratified results — test_main", ""]
    snrs = sorted(set(D["snr"].round(1)))
    summary["snr"] = {}
    for s in snrs:
        sel = np.isclose(D["snr"], s)
        r = table(D, "all", idx, sel)
        summary["snr"][str(s)] = r
        lines += md_block(r, f"SNR {s:g} ({int(sel.sum())} patches)")
    for st, title in (("edge", "Edge"), ("interior", "Interior"), ("outer", "Outer slices"),
                      ("les_stenosis", "Lesion: stenosis"), ("les_infarct", "Lesion: infarct"),
                      ("les_hyper", "Lesion: hyperperfusion"), ("les_independent", "Lesion: independent voxels"),
                      ("les_none", "No lesion"), ("reg3_0", "PLD3 regime 0 (ATT <= 1.525 s)"),
                      ("reg3_1", "PLD3 regime 1")):
        r = table(D, st, idx)
        summary[st] = r
        lines += md_block(r, title)
    (EV / "stratified_tables.md").write_text("\n".join(lines), encoding="utf-8")


def write_pairs(D: dict, idx: np.ndarray, summary: dict) -> None:
    lines = ["# Paired differences (A - B) on the same test_main patches, 95 % bootstrap CIs", ""]
    summary["pairs"] = {}
    for st in ("all", "bandA", "bandB", "bandC", "gm", "wm"):
        si = D["strata"].index(st)
        lines += [f"## Stratum: {st}", "", "| A - B | target | dMAE | dRMSE | dCCC |", "|---|---|---|---|---|"]
        for a, b in PAIRS:
            if a in D["stats"] and b in D["stats"]:
                for t, ti in TGT.items():
                    r = MX.paired_diff_ci(D["stats"][a][ti, :, si], D["stats"][b][ti, :, si], idx)
                    summary["pairs"][f"{st}|{a}-{b}|{t}"] = r
                    lines.append(f"| {a} - {b} | {t} | {fmt(r['mae'])} | {fmt(r['rmse'])} | {fmt(r['ccc'])} |")
        lines.append("")
    (EV / "paired_differences.md").write_text("\n".join(lines), encoding="utf-8")


def per_patch_mae(D: dict, name: str, t: str, stratum: str) -> np.ndarray:
    s = D["stats"][name][TGT[t], :, D["strata"].index(stratum)]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s[:, 0] > 0, s[:, 2] / s[:, 0], np.nan)


def write_tost(D: dict, summary: dict) -> None:
    lines = ["# Pre-registered equivalence test: KIRA-3 vs KIRA-6", "",
             "Paired TOST on per-patch GM MAE over the 300 test_main patches.",
             "- Margins (fixed in advance): ±2 mL/100 g/min (CBF), ±0.05 s (ATT).",
             "- α = 0.05; the 90 % CI of the mean difference (KIRA-3 − KIRA-6) must lie inside the margins.",
             "- Band rows use GM voxels within that ATT band; patches without such voxels are dropped.", "",
             "| Target | Voxels | Claim status | n | mean diff | 90 % CI | p (TOST) | verdict |", "|---|---|---|---|---|---|---|---|"]
    summary["tost"] = {}
    if not ("KIRA-3" in D["stats"] and "KIRA-6" in D["stats"]):
        lines.append("KIRA-3 or KIRA-6 missing")
    else:
        rows = [("cbf", "gm", "all GM", "claimed"), ("cbf", "gm_A", "GM band A", "claimed"),
                ("cbf", "gm_B", "GM band B", "claimed"), ("cbf", "gm_C", "GM band C", "claimed"),
                ("att", "gm_B", "GM band B", "claimed"), ("att", "gm_C", "GM band C", "claimed"),
                ("att", "gm_A", "GM band A", "expected to fail: not identifiable with PLD3"),
                ("att", "gm", "all GM", "not claimed (includes band A)")]
        for t, st, lab, claim in rows:
            r = MX.tost_paired(per_patch_mae(D, "KIRA-3", t, st), per_patch_mae(D, "KIRA-6", t, st), MARGINS[t])
            summary["tost"][f"{t}|{st}"] = dict(r, claim=claim)
            if "ci90" in r:
                d = 3 if t == "att" else 2
                lines.append(f"| {t.upper()} | {lab} | {claim} | {r['n']} | {r['mean_diff']:.{d}f} | "
                             f"[{r['ci90'][0]:.{d}f}, {r['ci90'][1]:.{d}f}] | {r['p_tost']:.3g} | **{r['verdict']}** |")
            else:
                lines.append(f"| {t.upper()} | {lab} | {claim} | {r['n']} | - | - | - | {r['verdict']} |")
        if "KIRA-3-D" in D["stats"]:
            lines += ["", "Secondary (not pre-registered): KIRA-3-D vs KIRA-6, same procedure.", "",
                      "| Target | Voxels | n | mean diff | 90 % CI | verdict |", "|---|---|---|---|---|---|"]
            for t, st, lab, _ in rows:
                r = MX.tost_paired(per_patch_mae(D, "KIRA-3-D", t, st), per_patch_mae(D, "KIRA-6", t, st), MARGINS[t])
                summary["tost"][f"D|{t}|{st}"] = r
                if "ci90" in r:
                    lines.append(f"| {t.upper()} | {lab} | {r['n']} | {r['mean_diff']:.3f} | [{r['ci90'][0]:.3f}, {r['ci90'][1]:.3f}] | {r['verdict']} |")
    (EV / "equivalence.md").write_text("\n".join(lines), encoding="utf-8")


def auc_from_hist(h: np.ndarray) -> float:
    neg, pos = np.asarray(h[0]), np.asarray(h[1])
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    # P(score_pos > score_neg) + 0.5 P(tie), bins as ties
    cneg = np.cumsum(neg) - neg
    return float(((pos * (cneg + 0.5 * neg)).sum()) / (pos.sum() * neg.sum()))


def write_secondary(set_name: str, summary: dict) -> None:
    ex = json.loads((EV / f"{set_name}_extras.json").read_text())
    lines = [f"# Secondary metrics — {set_name}", ""]
    lines += ["## Calibrated 90 % intervals (conformal on calib)", "",
              "| Model | stratum | ATT coverage | ATT mean width (s) | CBF coverage | CBF mean width |", "|---|---|---|---|---|---|"]
    summary["coverage"] = {}
    for n, c in ex["coverage"].items():
        for st, row in c.items():
            nv, ia, ic, wa, wc = row
            if nv > 0:
                summary["coverage"][f"{n}|{st}"] = dict(att=ia / nv, cbf=ic / nv, w_att=wa / nv, w_cbf=wc / nv)
                lines.append(f"| {n} | {st} | {ia / nv:.3f} | {wa / nv:.3f} | {ic / nv:.3f} | {wc / nv:.2f} |")
    lines += ["", "## Identifiability flag: AUC for detecting |ATT error| > 0.2 s", ""]
    summary["flag_auc"] = {}
    for n, h in ex["flag_hist"].items():
        a = auc_from_hist(np.array(h))
        summary["flag_auc"][n] = a
        lines.append(f"- {n}: AUC {a:.3f} (positives {int(np.sum(h[1])):,}, negatives {int(np.sum(h[0])):,})")
    lines += ["", "## Unseen-PLD reconstruction (M6) RMSE vs distance to the nearest acquired PLD (% of M0)", "",
              "| Model | distance bin (s) | RMSE (% M0) | n PLD-patches |", "|---|---|---|---|"]
    bins = ex["recon_bins"]
    for n, r in ex["recon"].items():
        for k, (s2, cnt, _) in enumerate(r):
            if cnt > 0:
                lines.append(f"| {n} | {bins[k]:.2f}-{bins[k + 1]:.2f} | {np.sqrt(s2 / cnt):.4f} | {int(cnt)} |")
    lines += ["", "## Lesion contrast recovery (lesions >= 3 voxels; median [IQR] over patches)", "",
              "| Method | infarct CBF | hyperperfusion CBF | stenosis CBF | stenosis ATT delay |", "|---|---|---|---|---|"]
    summary["lesion_cr"] = {}
    for n in ORDER:
        if n not in ex["lesion_cr"]:
            continue
        cells = []
        for k in ("infarct", "hyper", "stenosis_cbf", "stenosis_att"):
            v = np.array(ex["lesion_cr"][n][k], float)
            v = v[np.isfinite(v)]
            if v.size:
                q = np.percentile(v, [25, 50, 75])
                cells.append(f"{q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}] (n={v.size})")
                summary["lesion_cr"][f"{n}|{k}"] = q.tolist()
            else:
                cells.append("n/a")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    if ex.get("costs"):
        lines += ["", "## Cost (one 24 x 64 x 64 patch)", "",
                  "| Method | params | MACs/voxel | GPU s/patch | CPU s/patch | peak VRAM (GB) |", "|---|---|---|---|---|---|"]
        for n in ORDER:
            c = ex["costs"].get(n)
            if c:
                lines.append(f"| {n} | {c.get('params', 0):,} | {c.get('macs_per_voxel', float('nan')):,.0f} | "
                             f"{c['gpu_s_per_patch']:.3f} | {c.get('cpu_s_per_patch', float('nan')):.2f} | {c['peak_vram_gb']:.2f} |")
        summary["costs"] = ex["costs"]
    (EV / f"secondary_{set_name}.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- figures
def savefig(fig, name: str) -> None:
    diskguard.check("figure")
    fig.savefig(EV / name, dpi=120)
    plt.close(fig)


def fig_scatter(D: dict) -> None:
    z = D["z"]
    names = [n for n in ("KIRA-3", "KIRA-6", "NLLS-3", "NLLS-6") if f"sc_cbf_{n}" in z.files]
    if not names:
        return
    fig, ax = plt.subplots(2, len(names), figsize=(4.2 * len(names), 8.2), squeeze=False)
    si = D["strata"].index("all")
    for j, n in enumerate(names):
        h = z[f"sc_cbf_{n}"]
        ax[0, j].imshow(np.log1p(h.T), origin="lower", extent=(0, 150, 0, 150), cmap="viridis", aspect="auto")
        ax[0, j].plot([0, 150], [0, 150], "w--", lw=1)
        c = MX.from_suff(D["stats"][n][0, :, si].sum(0))["ccc"]
        ax[0, j].set_title(f"{n} CBF  CCC={c:.3f}")
        ax[0, j].set_xlabel("true")
        ax[0, j].set_ylabel("predicted")
        ha = z[f"sc_att_{n}"]
        rgb = np.zeros((140, 140, 3))
        for k, col in enumerate(((1, 0.3, 0.3), (0.3, 1, 0.3), (0.3, 0.5, 1))):
            v = np.log1p(ha[k].T)
            v = v / max(v.max(), 1e-9)
            rgb += v[..., None] * np.array(col)
        ax[1, j].imshow(np.clip(rgb, 0, 1), origin="lower", extent=(0.3, 3.8, 0.3, 3.8), aspect="auto")
        ax[1, j].plot([0.3, 3.8], [0.3, 3.8], "w--", lw=1)
        c = MX.from_suff(D["stats"][n][1, :, si].sum(0))["ccc"]
        ax[1, j].set_title(f"{n} ATT  CCC={c:.3f}\n(red A, green B, blue C)")
        ax[1, j].set_xlabel("true (s)")
    fig.tight_layout()
    savefig(fig, "scatter_pred_vs_true.png")


def fig_snr(summary: dict) -> None:
    snrs = sorted(summary["snr"], key=float)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for n in ORDER:
        if n not in summary["overall"]:
            continue
        for i, t in enumerate(("cbf", "att")):
            for j, mt in enumerate(("mae", "rmse")):
                y = [summary["snr"][s][n][t][mt] for s in snrs]
                v = [a[0] for a in y]
                e = [[a[0] - a[1] for a in y], [a[2] - a[0] for a in y]]
                ax[i, j].errorbar([float(s) for s in snrs], v, yerr=e, marker="o", ms=3, capsize=2, label=n)
                ax[i, j].set_xscale("log")
                ax[i, j].set_title(f"{t.upper()} {mt.upper()} vs SNR")
                ax[i, j].set_xlabel("SNR")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "mae_rmse_vs_snr.png")


def fig_bands(summary: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    names = [n for n in ORDER if n in summary["overall"]]
    wdt = 0.8 / max(len(names), 1)
    for i, t in enumerate(("cbf", "att")):
        for j, n in enumerate(names):
            v = [summary[f"band{b}"][n][t]["mae"] for b in "ABC"]
            ax[i].bar(np.arange(3) + j * wdt, [a[0] for a in v], wdt,
                      yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], capsize=2, label=n)
        ax[i].set_xticks(np.arange(3) + 0.4 - wdt / 2)
        ax[i].set_xticklabels(["A (<1.525 s)", "B (1.525-2.525 s)", "C (>2.525 s)"])
        ax[i].set_title(f"{t.upper()} MAE by ATT band ({UNIT[t]})")
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    savefig(fig, "mae_by_band.png")


def fig_bland_altman(D: dict) -> None:
    z = D["z"]
    if z["ba_sums"][0, 0] == 0:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (key, ext, lab) in enumerate((("ba_cbf", (0, 150, -40, 40), "CBF"), ("ba_att", (0.3, 3.8, -1.5, 1.5), "ATT"))):
        h = z[key]
        ax[i].imshow(np.log1p(h.T), origin="lower", extent=ext, aspect="auto", cmap="viridis")
        n, s1, s2 = z["ba_sums"][1 if lab == "CBF" else 0]
        m = s1 / n
        sd = np.sqrt(max(s2 / n - m * m, 0))
        for v, ls in ((m, "-"), (m + 1.96 * sd, "--"), (m - 1.96 * sd, "--")):
            ax[i].axhline(v, color="w", ls=ls, lw=1)
        ax[i].set_title(f"Bland-Altman {lab}: KIRA-3 - KIRA-6 (mean {m:.3f}, LoA ±{1.96 * sd:.3f})")
        ax[i].set_xlabel("mean of the two")
        ax[i].set_ylabel("difference")
    fig.tight_layout()
    savefig(fig, "bland_altman_kira3_vs_kira6.png")


def fig_maps() -> None:
    p = EV / "test_main_maps.npz"
    if not p.exists():
        return
    z = np.load(p)
    n = len({k.split("_")[0] for k in z.files})
    meths = [m for m in ("KIRA-3", "KIRA-6", "NLLS-3", "NLLS-6") if f"0_{m}_cbf" in z.files]
    for t, vmax, emax in (("cbf", 100, 30), ("att", 3.8, 1.0)):
        cols = 1 + 2 * len(meths) + (1 if t == "att" else 0)
        fig, ax = plt.subplots(n, cols, figsize=(2.1 * cols, 2.2 * n), squeeze=False)
        for i in range(n):
            br = z[f"{i}_brain"]
            tr = z[f"{i}_truth_{t}"] * br
            ax[i, 0].imshow(tr, vmin=0, vmax=vmax, cmap="viridis")
            ax[i, 0].set_title(f"truth (SNR {float(z[f'{i}_snr']):g})", fontsize=7)
            for j, m in enumerate(meths):
                pr = z[f"{i}_{m}_{t}"] * br
                ax[i, 1 + j].imshow(pr, vmin=0, vmax=vmax, cmap="viridis")
                ax[i, 1 + j].set_title(m, fontsize=7)
                ax[i, 1 + len(meths) + j].imshow(pr - tr, vmin=-emax, vmax=emax, cmap="RdBu_r")
                ax[i, 1 + len(meths) + j].set_title(f"{m} error", fontsize=7)
            if t == "att" and f"{i}_KIRA-3_flag" in z.files:
                ax[i, -1].imshow(z[f"{i}_KIRA-3_flag"] * br, vmin=0, vmax=1, cmap="gray")
                ax[i, -1].set_title("KIRA-3 flag", fontsize=7)
            for a in ax[i]:
                a.axis("off")
        fig.tight_layout()
        savefig(fig, f"maps_{t}.png")


def fig_training() -> None:
    import glob
    runs = {}
    for d in sorted(glob.glob(str(envguard.KIRA_ROOT / "checkpoints" / "*"))):
        name = d.split("\\")[-1].split("/")[-1]
        if name.endswith(("_smoke", "_overfit")):
            continue
        cks = sorted(glob.glob(d + "/epoch_*[0-9].pt"))
        if cks:
            st = torch.load(cks[-1], map_location="cpu", weights_only=False)["state"]
            runs[name] = st["history"]
    if not runs:
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for n, h in runs.items():
        x = [r["patches"] for r in h]
        ax[0].plot(x, [r.get("train_loss", np.nan) for r in h], label=n)
        ax[1].plot(x, [r.get("val_mae_cbf", np.nan) for r in h], label=n)
        ax[2].plot(x, [r.get("val_mae_att", np.nan) for r in h], label=n)
    for a, t in zip(ax, ("train loss", "val CBF MAE", "val ATT MAE (s)")):
        a.set_title(t)
        a.set_xlabel("fresh patches")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "training_curves.png")


def write_shift(summary: dict) -> None:
    if not (EV / "test_shift_stats.npz").exists():
        return
    D = load("test_shift")
    idx = MX.boot_idx(len(D["snr"]))
    lines = ["# test_shift (dispersion θ up to 0.5 s, aBV up to 3 %, SNR 2-30)", ""]
    summary["shift"] = {}
    for st, title in (("all", "Overall"), ("bandA", "Band A"), ("bandB", "Band B"), ("bandC", "Band C")):
        r = table(D, st, idx)
        summary["shift"][st] = r
        lines += md_block(r, title)
    (EV / "test_shift_tables.md").write_text("\n".join(lines), encoding="utf-8")


def write_ablations(summary: dict) -> None:
    if not (EV / "ablations_test_main_stats.npz").exists():
        return
    D = load("ablations_test_main")
    if "ABL-full" not in D["stats"]:
        return
    idx = MX.boot_idx(len(D["snr"]))
    lines = ["# Ablations (KIRA-3; Phase-B data only; same schedule) on test_main", "",
             "Change = ablation − full-model re-run (ABL-full), pooled over metric voxels; 95 % paired bootstrap CIs.",
             "Positive dMAE/dRMSE or negative dCCC means the ablation is worse.", ""]
    summary["ablations"] = {}
    for st in ("all", "bandA", "bandB", "bandC"):
        si = D["strata"].index(st)
        lines += [f"## {st}", "", "| Ablation | target | dMAE | dRMSE | dCCC |", "|---|---|---|---|---|"]
        for n in D["names"]:
            if n == "ABL-full":
                continue
            for t, ti in TGT.items():
                r = MX.paired_diff_ci(D["stats"][n][ti, :, si], D["stats"]["ABL-full"][ti, :, si], idx)
                summary["ablations"][f"{st}|{n}|{t}"] = r
                lines.append(f"| {n} | {t} | {fmt(r['mae'])} | {fmt(r['rmse'])} | {fmt(r['ccc'])} |")
        lines.append("")
    lines += md_block(table(D, "all", idx), "Absolute metrics (all metric voxels)")
    (EV / "ablations.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    EV.mkdir(parents=True, exist_ok=True)
    D = load("test_main")
    idx = MX.boot_idx(len(D["snr"]))
    summary: dict = {}
    write_main(D, idx, summary)
    write_strata(D, idx, summary)
    write_pairs(D, idx, summary)
    write_tost(D, summary)
    write_secondary("test_main", summary)
    write_shift(summary)
    write_ablations(summary)
    fig_scatter(D)
    fig_snr(summary)
    fig_bands(summary)
    fig_bland_altman(D)
    fig_maps()
    fig_training()
    (EV / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("tables and figures written")


if __name__ == "__main__":
    main()
