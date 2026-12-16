"""Bench-H report (README sections "Metrics and CIs", "Decision rule"). Reads results/bench_h/eval/*.npz, timing.json,
dnnh/train.json -> results/bench_h/tables.md, results/BENCH_H_SUMMARY.json, results/bench_h/snr_rmse.png.
All comparisons on the fixed voxel subset; full-set numbers (every base voxel) as a supplement for LK2D (saved statistics),
DNN-H and NLLS-3 (saved statistics). Bayes: posterior mean for RMSE / CCC / bias, posterior median for MAE.
Usage: python code/bench_h/report.py"""
import bh_common as H  # noqa: I001

import json

import numpy as np

import metrics as MX

M = ("lk2d", "dnnh", "nlls3", "bayes")
NAME = dict(lk2d="LK2D", dnnh="DNN-H", nlls3="NLLS-3", bayes="Bayes")
SETS = ["main"] + [f"slab{lv}" for lv in H.LEVELS]
SET_NAME = dict(main="test_main", **{f"slab{lv}": f"SNR {lv}" for lv in H.LEVELS})
TGT = ("CBF", "ATT")
MET = ("rmse", "mae", "ccc", "bias")
COL = dict(lk2d="#257de0", dnnh="#f47230", nlls3="#00b894", bayes="#f2a600")
MK = dict(lk2d="o", dnnh="s", nlls3="^", bayes="D")


def load():
    z = {m: np.load(H.EVAL / f"{m}.npz") for m in M}
    return z


def per_patch(z, m, s, ti, metric):
    """[P, 9] per-patch statistics of method m on set s, target ti, stratum all; Bayes MAE from the posterior median."""
    key = f"{s}_sub_med" if (m == "bayes" and metric == "mae") else f"{s}_sub"
    return z[m][key][ti, :, 0]


def summarise(z):
    out = {}
    for s in SETS:
        P = z["lk2d"][f"{s}_sub"].shape[1]
        idx = MX.boot_idx(P)
        out[s] = {}
        for m in M:
            out[s][m] = {}
            for ti, tg in enumerate(TGT):
                r = MX.pooled_ci(per_patch(z, m, s, ti, "rmse"), idx)
                rm = MX.pooled_ci(per_patch(z, m, s, ti, "mae"), idx)
                out[s][m][tg] = dict(rmse=r["rmse"], mae=rm["mae"], ccc=r["ccc"], bias=r["bias"])
        out[s]["paired"] = {}
        for R in ("dnnh", "nlls3", "bayes"):
            out[s]["paired"][R] = {}
            for ti, tg in enumerate(TGT):
                for met in ("rmse", "mae"):
                    d = MX.paired_diff_ci(per_patch(z, "lk2d", s, ti, met), per_patch(z, R, s, ti, met), idx)[met]
                    rv = out[s][R][tg][met][0]
                    out[s]["paired"][R][f"{tg} {met.upper()}"] = dict(diff=d, R=rv, verdict=verdict(d, rv))
                dc = MX.paired_diff_ci(per_patch(z, "lk2d", s, ti, "rmse"), per_patch(z, R, s, ti, "rmse"), idx)["ccc"]
                out[s]["paired"][R][f"{tg} CCC (not ruled)"] = dict(diff=dc)
    return out


def verdict(d, rv):
    _, lo, hi = d
    small = (-0.05 * rv < lo) and (hi < 0.05 * rv)
    if hi < 0:
        return "LK2D better" + (" (< 5 %)" if small else "")
    if lo > 0:
        return "LK2D worse" + (" (< 5 %)" if small else "")
    return "equivalent" if small else "inconclusive"


def full_set():
    """Supplement: every base voxel (no Bayes). LK2D / NLLS-3: saved statistics; DNN-H: this scoring."""
    zl = np.load(H.ROOT / "results" / "lite2d_3" / "eval" / "test_main_stats.npz")["stats_LK2D"][:, :, 0]
    zls = np.load(H.ROOT / "results" / "lite2d_3" / "eval" / "test_snr_slab_stats.npz")
    zn = np.load(H.ROOT / "results" / "eval" / "test_main_stats.npz")["stats_NLLS-3"][:, :, 0]
    zns = np.load(H.EVAL / "nlls3_slab_saved.npz")
    zd = np.load(H.EVAL / "dnnh.npz")
    src = dict(main=dict(lk2d=zl, nlls3=zn, dnnh=zd["main_full"]))
    for lv in H.LEVELS:
        src[f"slab{lv}"] = dict(lk2d=zls[f"{lv}|LK2D"][:, :, 0], nlls3=zns[f"{lv}|NLLS-3"][:, :, 0], dnnh=zd[f"slab{lv}_full"])
    out = {}
    for s, d in src.items():
        idx = MX.boot_idx(d["lk2d"].shape[1])
        out[s] = {m: {tg: {k: v for k, v in MX.pooled_ci(a[ti], idx).items() if k in MET} for ti, tg in enumerate(TGT)}
                  for m, a in d.items()}
        out[s]["n_voxels"] = float(d["lk2d"][0, :, 0].sum())
    return out


def f(t, d=2):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def tables(S, FS, tim, tr):
    L = ["# Bench-H tables (README: subset, decision rule)", "",
         "All on the fixed voxel subset (test_main 300,000 voxels = 1,000 per patch; 100,000 per test_snr_slab level), 95 % patch-",
         "bootstrap CIs. Bayes: posterior mean (RMSE, CCC, bias), posterior median (MAE). CBF in ml/100 g/min, ATT in s.", "",
         "## 1. test_main overall", "",
         "| Method | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE | ATT MAE | ATT CCC | ATT bias | Params | s / volume | s / 1M brain voxels |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in M:
        c, a = S["main"][m]["CBF"], S["main"][m]["ATT"]
        t = tim[m]
        L.append(f"| {NAME[m]} | {f(c['rmse'])} | {f(c['mae'])} | {f(c['ccc'], 4)} | {f(c['bias'])} | {f(a['rmse'], 3)} | {f(a['mae'], 3)} | "
                 f"{f(a['ccc'], 4)} | {f(a['bias'], 3)} | {t['params']:,} | {t['s_per_volume']:.3f} | {t['s_per_1M_brain_voxels']:.2f} |")
    L += ["", f"DNN-H training: {tr['train_seconds'] / 60:.1f} min (ATT net {tr['att_net']['epochs']} epochs, best {tr['att_net']['best_epoch']}; "
          f"CBF net {tr['cbf_net']['epochs']} epochs, best {tr['cbf_net']['best_epoch']}), GTX 1650; data generation separate "
          "(results/bench_h/dnnh/data_info.json). Timing: results/bench_h/timing.json (README \"Timing\").", "",
          "## 2. SNR table (test_snr_slab, subset)", "",
          "| SNR | Method | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE | ATT MAE | ATT CCC | ATT bias |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lv in H.LEVELS:
        for m in M:
            c, a = S[f"slab{lv}"][m]["CBF"], S[f"slab{lv}"][m]["ATT"]
            L.append(f"| {lv} | {NAME[m]} | {c['rmse'][0]:.3f} | {c['mae'][0]:.3f} | {c['ccc'][0]:.4f} | {c['bias'][0]:+.3f} | "
                     f"{a['rmse'][0]:.4f} | {a['mae'][0]:.4f} | {a['ccc'][0]:.4f} | {a['bias'][0]:+.4f} |")
    L += ["", "CIs for every entry: results/BENCH_H_SUMMARY.json (\"subset\").", "",
          "## 3. Paired differences LK2D − R (95 % CI) and verdicts (README decision rule)", ""]
    for R in ("dnnh", "nlls3", "bayes"):
        L += [f"### LK2D − {NAME[R]}", "", "| Set | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |", "|---|---|---|---|---|"]
        for s in SETS:
            row = []
            for k in ("CBF RMSE", "CBF MAE", "ATT RMSE", "ATT MAE"):
                q = S[s]["paired"][R][k]
                dd = 3 if k.startswith("ATT") else 2
                row.append(f"{q['diff'][0]:+.{dd}f} [{q['diff'][1]:+.{dd}f}, {q['diff'][2]:+.{dd}f}] **{q['verdict']}**")
            L.append(f"| {SET_NAME[s]} | " + " | ".join(row) + " |")
        L.append("")
    L += ["## Supplement: full set (every base voxel; no Bayes). LK2D and NLLS-3 = saved statistics", "",
          "| Set | Method | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |", "|---|---|---|---|---|---|"]
    for s in SETS:
        for m in ("lk2d", "dnnh", "nlls3"):
            c, a = FS[s][m]["CBF"], FS[s][m]["ATT"]
            L.append(f"| {SET_NAME[s]} | {NAME[m]} | {f(c['rmse'])} | {f(c['mae'])} | {f(a['rmse'], 3)} | {f(a['mae'], 3)} |")
    (H.OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return L


def figure(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lv = ["10", "20", "30", "40", "50"]
    xs = [float(v) for v in lv]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="white")
    for j, (tg, unit) in enumerate((("CBF", "ml/100 g/min"), ("ATT", "s"))):
        for m in M:
            y = [S[f"slab{v}"][m][tg]["rmse"] for v in lv]
            ax[j].errorbar(xs, [q[0] for q in y], yerr=[[q[0] - q[1] for q in y], [q[2] - q[0] for q in y]], color=COL[m], marker=MK[m],
                           ms=7, lw=2, capsize=3, label=NAME[m] + (" (posterior mean)" if m == "bayes" else ""))
        ax[j].set_title(f"{tg} RMSE vs SNR (test_snr_slab, 100k voxels / level, 95 % CI)", fontsize=10)
        ax[j].set_xlabel("SNR")
        ax[j].set_ylabel(f"{tg} RMSE ({unit})")
        ax[j].set_xticks(xs)
        ax[j].grid(alpha=0.25)
        ax[j].spines[["top", "right"]].set_visible(False)
        ax[j].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p = H.OUT / "snr_rmse.png"
    fig.savefig(p, dpi=150, facecolor="white")
    plt.close(fig)
    return p


def main():
    z = load()
    for m in M:                                               # same voxels: counts must agree
        for s in SETS:
            assert np.array_equal(z[m][f"{s}_sub"][:, :, 0, 0], z["lk2d"][f"{s}_sub"][:, :, 0, 0]), (m, s)
    S = summarise(z)
    FS = full_set()
    tim = json.loads((H.OUT / "timing.json").read_text())
    tr = json.loads((H.OUT / "dnnh" / "train.json").read_text())
    tables(S, FS, tim, tr)
    p = figure(S)
    rep = {m: json.loads((H.EVAL / f"{m}.json").read_text()).get("reproduction_check", {}).get("max_rel_diff") for m in ("lk2d", "nlls3")}
    js = dict(subset=S, full_set=FS, timing=tim, dnnh_train={k: v for k, v in tr.items() if k != "history"}, reproduction_max_rel_diff=rep,
              figure=str(p.relative_to(H.ROOT)), readme="results/bench_h/README.md")
    (H.ROOT / "results" / "BENCH_H_SUMMARY.json").write_text(json.dumps(js, indent=1))
    print((H.OUT / "tables.md").read_text(encoding="utf-8").encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
