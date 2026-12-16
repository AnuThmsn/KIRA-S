"""LK2D-NB simulation report (results/lite2d_nb_3/README.md: decision rule, comparators).
Reads results/lite2d_nb_3/eval/ (LK2D-NB, once), results/lite2d_3/eval/ (lite2d_3, saved), results/bench_h/eval/ (DNN-H, NLLS-3,
Bayes and lite2d_3 on the Bench-H voxel subset). Writes results/lite2d_nb_3/tables.md, snr_rmse.png, results/LITE2D_NB_SUMMARY.json.
Usage: python code/lite2d_nb_report.py"""
import envguard  # noqa: F401  (must be first)

import json

import numpy as np

import metrics as MX

ROOT = envguard.KIRA_ROOT
OUT = ROOT / "results" / "lite2d_nb_3"
LEVELS = ["noise-free", "10", "20", "30", "40", "50"]
TG = ("CBF", "ATT")
STR = ("all", "gm", "wm", "bandA", "bandB", "bandC")
SUBM = ("lk2d_nb", "lk2d", "dnnh", "nlls3", "bayes")
NAME = dict(lk2d_nb="LK2D-NB", lk2d="lite2d_3", dnnh="DNN-H", nlls3="NLLS-3", bayes="Bayes")
COL = dict(lk2d_nb="#ee7fac", lk2d="#257de0", dnnh="#f47230", nlls3="#00b894", bayes="#f2a600")
MK = dict(lk2d_nb="P", lk2d="o", dnnh="s", nlls3="^", bayes="D")


def f(t, d=2):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def fd(t, d=2):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def metrics4(pp, idx, pp_mae=None):
    r = MX.pooled_ci(pp, idx)
    rm = MX.pooled_ci(pp if pp_mae is None else pp_mae, idx)
    return dict(rmse=r["rmse"], mae=rm["mae"], ccc=r["ccc"], bias=r["bias"])


def main():
    zn = np.load(OUT / "eval" / "test_main_stats.npz")
    zl = np.load(ROOT / "results" / "lite2d_3" / "eval" / "test_main_stats.npz")
    strata = [str(s) for s in zn["strata"]]
    assert strata == [str(s) for s in zl["strata"]]
    A, B = zn["stats_LK2D-NB"], zl["stats_LK2D"]                                   # [2, 300, 22, 9]
    idx = MX.boot_idx(A.shape[1])
    res = dict(test_main={}, decision={}, slab_full={}, subset={}, calibration={}, timing={})
    # test_main full set, strata
    for s in STR:
        si = strata.index(s)
        res["test_main"][s] = {}
        for ti, tg in enumerate(TG):
            a, b = A[ti, :, si], B[ti, :, si]
            res["test_main"][s][tg] = dict(nb=metrics4(a, idx), lite=metrics4(b, idx), diff=MX.paired_diff_ci(a, b, idx))
    # decision rule
    d_c = res["test_main"]["all"]["CBF"]["diff"]["rmse"]
    d_a = res["test_main"]["all"]["ATT"]["diff"]["rmse"]
    lc, la = res["test_main"]["all"]["CBF"]["lite"]["rmse"][0], res["test_main"]["all"]["ATT"]["lite"]["rmse"][0]
    ok_c, ok_a = d_c[2] <= 0.05 * lc, d_a[2] <= 0.10 * la
    res["decision"] = dict(cbf_rmse_diff=d_c, cbf_limit=0.05 * lc, cbf_ok=bool(ok_c), att_rmse_diff=d_a, att_limit=0.10 * la, att_ok=bool(ok_a),
                           usable_without_sigma=bool(ok_c and ok_a),
                           cbf_upper_pct=100 * d_c[2] / lc, att_upper_pct=100 * d_a[2] / la)
    # slab full set (all), NB vs lite2d_3
    zs_n = np.load(OUT / "eval" / "test_snr_slab_stats.npz")
    zs_l = np.load(ROOT / "results" / "lite2d_3" / "eval" / "test_snr_slab_stats.npz")
    for lv in LEVELS:
        a, b = zs_n[f"{lv}|LK2D-NB"], zs_l[f"{lv}|LK2D"]
        ix = MX.boot_idx(a.shape[1])
        res["slab_full"][lv] = {tg: dict(nb=metrics4(a[ti, :, 0], ix), lite=metrics4(b[ti, :, 0], ix), diff=MX.paired_diff_ci(a[ti, :, 0], b[ti, :, 0], ix))
                                for ti, tg in enumerate(TG)}
    # Bench-H subset: five methods
    zsub = {m: np.load(ROOT / "results" / "bench_h" / "eval" / f"{m}.npz") for m in ("lk2d", "dnnh", "nlls3", "bayes")}
    zsub["lk2d_nb"] = np.load(OUT / "eval" / "benchh_subset.npz")
    for s in ["main"] + [f"slab{lv}" for lv in LEVELS]:
        ref = zsub["lk2d"][f"{s}_sub"]
        for m in SUBM:
            assert np.array_equal(zsub[m][f"{s}_sub"][:, :, 0, 0], ref[:, :, 0, 0]), (m, s)
        ix = MX.boot_idx(ref.shape[1])
        res["subset"][s] = {}
        for m in SUBM:
            res["subset"][s][m] = {}
            for ti, tg in enumerate(TG):
                pm = zsub[m][f"{s}_sub_med"][ti, :, 0] if m == "bayes" else None
                res["subset"][s][m][tg] = metrics4(zsub[m][f"{s}_sub"][ti, :, 0], ix, pm)
        res["subset"][s]["paired_nb"] = {}
        for R in ("lk2d", "dnnh", "nlls3", "bayes"):
            res["subset"][s]["paired_nb"][R] = {}
            for ti, tg in enumerate(TG):
                a = zsub["lk2d_nb"][f"{s}_sub"][ti, :, 0]
                b = zsub[R][f"{s}_sub"][ti, :, 0]
                bm = zsub[R][f"{s}_sub_med"][ti, :, 0] if R == "bayes" else b
                res["subset"][s]["paired_nb"][R][tg] = dict(rmse=MX.paired_diff_ci(a, b, ix)["rmse"], mae=MX.paired_diff_ci(a, bm, ix)["mae"])
    en = json.loads((OUT / "eval" / "eval.json").read_text())
    el = json.loads((ROOT / "results" / "lite2d_3" / "eval" / "eval.json").read_text())
    res["calibration"] = {"LK2D-NB": en["calibration"]["LK2D-NB"], "lite2d_3": el["calibration"]["LK2D"]}
    res["timing"] = {"LK2D-NB": en["timing"], "lite2d_3": el["timing"]["LK2D"]}
    (ROOT / "results" / "LITE2D_NB_SUMMARY.json").write_text(json.dumps(res, indent=1))
    tables(res)
    figure(res)


def tables(res):
    d = res["decision"]
    L = ["# lite2d_nb_3 (LK2D-NB) tables", "",
         "## Decision (README rule): paired LK2D-NB − lite2d_3 on test_main overall (all base voxels, 300 patches)", "",
         f"- CBF RMSE difference {fd(d['cbf_rmse_diff'])} ml/100 g/min; upper CI = {d['cbf_upper_pct']:+.1f} % of lite2d_3 (limit +5 %): "
         f"**{'met' if d['cbf_ok'] else 'NOT met'}**",
         f"- ATT RMSE difference {fd(d['att_rmse_diff'], 3)} s; upper CI = {d['att_upper_pct']:+.1f} % of lite2d_3 (limit +10 %): "
         f"**{'met' if d['att_ok'] else 'NOT met'}**",
         f"- **Verdict: LK2D-NB is {'USABLE' if d['usable_without_sigma'] else 'NOT usable'} without σ̂** (README rule).", "",
         "## test_main by stratum (full set; 95 % patch-bootstrap CIs; paired difference LK2D-NB − lite2d_3)", "",
         "| Stratum | Target | Model | RMSE | MAE | CCC | bias |", "|---|---|---|---|---|---|---|"]
    for s, r in res["test_main"].items():
        for tg in TG:
            dd = 2 if tg == "CBF" else 3
            q = r[tg]
            L.append(f"| {s} | {tg} | LK2D-NB | {f(q['nb']['rmse'], dd)} | {f(q['nb']['mae'], dd)} | {f(q['nb']['ccc'], 4)} | {f(q['nb']['bias'], dd)} |")
            L.append(f"| {s} | {tg} | lite2d_3 | {f(q['lite']['rmse'], dd)} | {f(q['lite']['mae'], dd)} | {f(q['lite']['ccc'], 4)} | {f(q['lite']['bias'], dd)} |")
            L.append(f"| {s} | {tg} | **NB − lite** | {fd(q['diff']['rmse'], dd)} | {fd(q['diff']['mae'], dd)} | {fd(q['diff']['ccc'], 4)} | |")
    L += ["", "## test_main on the Bench-H voxel subset (300,000 voxels; Bayes MAE = posterior median)", "",
          "| Model | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE | ATT MAE | ATT CCC | ATT bias |", "|---|---|---|---|---|---|---|---|---|"]
    for m in SUBM:
        c, a = res["subset"]["main"][m]["CBF"], res["subset"]["main"][m]["ATT"]
        L.append(f"| {NAME[m]} | {f(c['rmse'])} | {f(c['mae'])} | {f(c['ccc'], 4)} | {f(c['bias'])} | {f(a['rmse'], 3)} | {f(a['mae'], 3)} | {f(a['ccc'], 4)} | {f(a['bias'], 3)} |")
    L += ["", "## SNR (a): test_snr_slab on the Bench-H subset (100,000 voxels per level), RMSE / MAE / bias with 95 % CIs", "",
          "| SNR | Model | CBF RMSE | CBF MAE | CBF bias | ATT RMSE | ATT MAE | ATT bias |", "|---|---|---|---|---|---|---|---|"]
    for lv in LEVELS:
        for m in SUBM:
            c, a = res["subset"][f"slab{lv}"][m]["CBF"], res["subset"][f"slab{lv}"][m]["ATT"]
            L.append(f"| {lv} | {NAME[m]} | {f(c['rmse'])} | {f(c['mae'])} | {f(c['bias'])} | {f(a['rmse'], 3)} | {f(a['mae'], 3)} | {f(a['bias'], 3)} |")
    L += ["", "## Paired LK2D-NB − R on the subset (RMSE; descriptive, no verdicts)", "",
          "| Set | vs lite2d_3 CBF | vs lite2d_3 ATT | vs DNN-H CBF | vs DNN-H ATT | vs NLLS-3 CBF | vs NLLS-3 ATT | vs Bayes CBF | vs Bayes ATT |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in ["main"] + [f"slab{lv}" for lv in LEVELS]:
        p = res["subset"][s]["paired_nb"]
        L.append(f"| {'test_main' if s == 'main' else 'SNR ' + s[4:]} | " + " | ".join(
            fd(p[R][tg]["rmse"], 2 if tg == "CBF" else 3) for R in ("lk2d", "dnnh", "nlls3", "bayes") for tg in TG) + " |")
    L += ["", "## test_snr_slab full set (all base voxels): LK2D-NB vs lite2d_3, paired", "",
          "| SNR | CBF RMSE NB | lite2d_3 | NB − lite | ATT RMSE NB | lite2d_3 | NB − lite |", "|---|---|---|---|---|---|---|"]
    for lv, r in res["slab_full"].items():
        L.append(f"| {lv} | {f(r['CBF']['nb']['rmse'])} | {f(r['CBF']['lite']['rmse'])} | {fd(r['CBF']['diff']['rmse'])} | "
                 f"{f(r['ATT']['nb']['rmse'], 3)} | {f(r['ATT']['lite']['rmse'], 3)} | {fd(r['ATT']['diff']['rmse'], 3)} |")
    L += ["", "## Calibration (test_main, all base voxels): z = (truth − mean) / SD; ideal SD(z) 1, 90 % coverage 0.90", "",
          "| Model | CBF mean z | CBF SD z | CBF cover90 | ATT mean z | ATT SD z | ATT cover90 |", "|---|---|---|---|---|---|---|"]
    for nm, c in res["calibration"].items():
        L.append(f"| {nm} | {c['CBF']['mean_z']:+.3f} | {c['CBF']['sd_z']:.3f} | {c['CBF']['cover90']:.3f} | {c['ATT']['mean_z']:+.3f} | {c['ATT']['sd_z']:.3f} | {c['ATT']['cover90']:.3f} |")
    L += ["", "## Inference time (eval_lite2d.py method: 20 test_main volumes 24 × 64 × 64, AMP fp16, GTX 1650)", "",
          "| Model | params | s / volume | s / 1M voxels | peak VRAM (GB) |", "|---|---|---|---|---|"]
    for nm, t in res["timing"].items():
        L.append(f"| {nm} | {t['params']:,} | {t['s_per_volume']:.3f} | {t['s_per_1M_voxels']:.2f} | {t['peak_vram_gb']:.2f} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lv = ["10", "20", "30", "40", "50"]
    xs = [float(v) for v in lv]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="white")
    for j, (tg, unit) in enumerate((("CBF", "ml/100 g/min"), ("ATT", "s"))):
        for m in SUBM:
            y = [res["subset"][f"slab{v}"][m][tg]["rmse"] for v in lv]
            ax[j].errorbar(xs, [q[0] for q in y], yerr=[[q[0] - q[1] for q in y], [q[2] - q[0] for q in y]], color=COL[m], marker=MK[m],
                           ms=7, lw=2.4 if m == "lk2d_nb" else 1.8, capsize=3, label=NAME[m] + (" (posterior mean)" if m == "bayes" else ""))
        ax[j].set_title(f"{tg} RMSE vs SNR (test_snr_slab, Bench-H subset, 95 % CI)", fontsize=10)
        ax[j].set_xlabel("SNR")
        ax[j].set_ylabel(f"{tg} RMSE ({unit})")
        ax[j].set_xticks(xs)
        ax[j].grid(alpha=0.25)
        ax[j].spines[["top", "right"]].set_visible(False)
        ax[j].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "snr_rmse.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
