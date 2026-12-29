"""kim-explore (EXPLORATORY, post-hoc): EXPLORE_TABLES.md + RMSE-vs-SNR figures (PREREG_EXPLORE.md 4.3-4.5).
Statistics: final_analyze.met / boot / verdict (imported unchanged): paired patch bootstrap, 2,000 resamples (MX.boot_idx seed 0),
learned families as 3-seed means inside each resample; verdict better / worse / equivalent (+/-5 % of B's RMSE) / inconclusive.
No Holm correction, no confirmatory claim. Frozen P3 runs are read from results/kim_compare/final/<run>/ (read-only).
Output: results/kim_explore/EXPLORE_TABLES.md, explore_analysis.json, figures/rmse_vs_snr_<setting>.png
Usage: python code/kim_explore/kx_analyze.py [ALL] [P3]   (settings whose results exist)"""
import kx_common as KX  # noqa: I001  (envguard first)

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import final_analyze as FA  # noqa: E402
import metrics as MX  # noqa: E402

KC = KX.WT / "results" / "kim_compare" / "final"
FIN = KX.RES / "final"
LEVELS = ["noise_free", "10", "20", "30", "40", "50"]
TG = ("cbf", "att")
UNIT = dict(cbf="mL/100 g/min", att="s")
OFFICIAL = ["pta", "ptb", "ptc", "pta_cal", "ptb_cal", "ptc_cal"]
OFF_LABEL = {v: "Published H-CNN " + v.replace("_cal", "").upper().replace("PT", "PT-") + ("-cal" if "cal" in v else "")
             for v in OFFICIAL}


def path_of(run, setting, name):
    if run in KX.FROZEN and not name.endswith("_sub"):
        return KC / run / f"{name}.npz"
    return FIN / setting / run / f"{name}.npz"


def stats(run, setting, name):
    p = path_of(run, setting, name)
    if not p.exists():
        return None
    z = np.load(p)
    if "stats" in z.files:
        return dict(s=z["stats"], strata=[str(s) for s in z["strata"]], snr=z["snr"])
    return dict(s=z["sub"], strata=["all", "gm", "wm"], snr=None, med=z["sub_med"] if "sub_med" in z.files else None)


def models(setting):
    """label -> list of runs (families: 3 seeds; singles: 1)."""
    m = {k: v for k, v in KX.RUNS[setting].items()}
    m["NLLS-" + ("ALL" if setting == "ALL" else "3")] = [f"nlls_{setting}"]
    for v in OFFICIAL:
        m[OFF_LABEL[v]] = [f"official_{v}_{setting}"]
    m["Bayes"] = [f"bayes_{setting}"]
    return m


def avail(setting, runs, name):
    xs = [stats(r, setting, name) for r in runs]
    return xs if all(x is not None for x in xs) else None


def summ(xs, ti, si, sel=None):
    vals = []
    for x in xs:
        a = x["s"][ti, :, si]
        if sel is not None:
            a = a[sel]
        mm = FA.met(a.sum(0))
        vals.append({k: float(mm[k]) for k in ("rmse", "mae", "ccc", "bias", "slope")})
    out = {}
    for k in vals[0]:
        v = np.array([d[k] for d in vals])
        out[k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
    return out


def fmt(v, nd=3, sd=True):
    if v is None:
        return "—"
    m, s = v
    return f"{m:.{nd}f}" + (f" ± {s:.{nd}f}" if sd and s > 0 else "")


def table_overall(setting, name, L, res):
    M = models(setting)
    L.append(f"| Model | n runs | CBF RMSE | CBF MAE | CBF CCC | CBF bias | CBF slope | ATT RMSE | ATT MAE | ATT CCC | ATT bias | ATT slope |")
    L.append("|---|---|" + "---|" * 10)
    for lab, runs in M.items():
        if lab == "Bayes":
            continue
        xs = avail(setting, runs, name)
        if xs is None:
            continue
        r = [summ(xs, t, xs[0]["strata"].index("all")) for t in (0, 1)]
        res.setdefault(setting, {}).setdefault(name, {})[lab] = r
        cells = [fmt(r[t][k], 2 if t == 0 else 4) for t in (0, 1) for k in ("rmse", "mae", "ccc", "bias", "slope")]
        L.append(f"| {lab} | {len(runs)} | " + " | ".join(cells) + " |")


def table_subset(setting, name, L, res):
    """Bayes and every model on the fixed voxel subset (stratum all / gm / wm), RMSE."""
    M = models(setting)
    L.append("| Model | CBF RMSE (all) | CBF RMSE (GM) | CBF RMSE (WM) | ATT RMSE (all) | ATT RMSE (GM) | ATT RMSE (WM) |")
    L.append("|---|---|---|---|---|---|---|")
    for lab, runs in M.items():
        xs = avail(setting, runs, name)
        if xs is None:
            continue
        cells = [fmt(summ(xs, t, si)["rmse"], 2 if t == 0 else 4) for t in (0, 1) for si in range(3)]
        L.append(f"| {lab}{' (posterior mean)' if lab == 'Bayes' else ''} | " + " | ".join(cells) + " |")


def table_snr(setting, L, res):
    M = models(setting)
    hdr = ["final_main SNR 3", "5", "10", "15", "20", "30", "final_snr noise-free", "10", "20", "30", "40", "50"]
    for t in (0, 1):
        L.append(f"\n**{TG[t].upper()} RMSE ({UNIT[TG[t]]})**\n")
        L.append("| Model | " + " | ".join(hdr) + " |")
        L.append("|---|" + "---|" * len(hdr))
        for lab, runs in M.items():
            if lab == "Bayes":
                continue
            xs = avail(setting, runs, "final_main")
            if xs is None:
                continue
            cells = []
            for lv in (3, 5, 10, 15, 20, 30):
                cells.append(fmt(summ(xs, t, 0, sel=xs[0]["snr"] == lv)["rmse"], 2 if t == 0 else 4, sd=False))
                res.setdefault(setting, {}).setdefault("snr_main", {}).setdefault(lab, {}).setdefault(TG[t], {})[lv] = \
                    summ(xs, t, 0, sel=xs[0]["snr"] == lv)["rmse"]
            for lv in LEVELS:
                ys = avail(setting, runs, f"final_snr_{lv}")
                v = summ(ys, t, 0)["rmse"] if ys else None
                cells.append(fmt(v, 2 if t == 0 else 4, sd=False))
                if v:
                    res[setting].setdefault("snr_slab", {}).setdefault(lab, {}).setdefault(TG[t], {})[lv] = v
            L.append(f"| {lab} | " + " | ".join(cells) + " |")


STRATA = [("gm", "GM"), ("wm", "WM"), ("edge", "edge"), ("interior", "interior"), ("bandA", "ATT band A"),
          ("bandB", "ATT band B"), ("bandC", "ATT band C"), ("les_none", "lesion-free"), ("les_stenosis", "stenosis"),
          ("les_infarct", "infarct"), ("les_hyper", "hyperperfusion")]


def table_strata(setting, L):
    M = models(setting)
    for t in (0, 1):
        L.append(f"\n**{TG[t].upper()} RMSE ({UNIT[TG[t]]}), final_main**\n")
        L.append("| Model | " + " | ".join(n for _, n in STRATA) + " |")
        L.append("|---|" + "---|" * len(STRATA))
        for lab, runs in M.items():
            if lab == "Bayes":
                continue
            xs = avail(setting, runs, "final_main")
            if xs is None:
                continue
            cells = [fmt(summ(xs, t, xs[0]["strata"].index(s))["rmse"], 2 if t == 0 else 4, sd=False) for s, _ in STRATA]
            L.append(f"| {lab} | " + " | ".join(cells) + " |")


def comparisons(setting):
    fam = ["KIRA-NB-min", "H-CNN", "DNN-H"]
    nl = "NLLS-" + ("ALL" if setting == "ALL" else "3")
    pairs = [("KIRA-NB-min", "H-CNN"), ("KIRA-NB-min", "DNN-H"), ("H-CNN", "DNN-H")]
    pairs += [(f, nl) for f in fam]
    pairs += [(f, OFF_LABEL[v]) for f in fam for v in OFFICIAL]
    sub_pairs = [(f, "Bayes") for f in fam]
    return pairs, sub_pairs


def run_pairs(setting, res):
    M = models(setting)
    pairs, sub_pairs = comparisons(setting)
    out = []
    for name, plist in (("final_main", pairs), ("final_main_sub", sub_pairs)):
        for a, b in plist:
            A, Bs = avail(setting, M[a], name), avail(setting, M[b], name)
            if A is None or Bs is None:
                continue
            for ti in (0, 1):
                r = FA.boot([x["s"] for x in A], [x["s"] for x in Bs], ti, 0)
                r.update(A=a, B=b, target=TG[ti], set=name, verdict=FA.verdict(r["diff"], r["b"][0]))
                out.append(r)
    res.setdefault(setting, {})["verdicts"] = out
    return out


def across(res):
    out = []
    for lab in ["KIRA-NB-min", "H-CNN", "DNN-H"] + [OFF_LABEL[v] for v in OFFICIAL] + ["NLLS"]:
        ra = (models("ALL").get(lab) or (["nlls_ALL"] if lab == "NLLS" else None))
        rp = (models("P3").get(lab) or (["nlls_P3"] if lab == "NLLS" else None))
        A, P = avail("ALL", ra, "final_main"), avail("P3", rp, "final_main")
        if A is None or P is None:
            continue
        for ti in (0, 1):
            r = FA.boot([x["s"] for x in P], [x["s"] for x in A], ti, 0)
            r.update(model=lab, target=TG[ti], note="diff = P3 - ALL RMSE (positive = accuracy lost with 3 PLDs)")
            out.append(r)
    res["across"] = out
    return out


def figure(setting, res):
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sm = res.get(setting, {}).get("snr_main", {})
    ss = res.get(setting, {}).get("snr_slab", {})
    if not sm:
        return None
    # published-weights rows (PT-*) are in the tables only: their RMSE (up to ~76) would squash the learned-model curves
    labs = [lab for lab in sm if "PT-" not in lab]
    colors = ["#1f5fbf", "#d0611a", "#2a9d4b", "#7a4bb5", "#a33b3b", "#3a8fa3", "#8a7a1f"]
    marks = ["o", "s", "^", "D", "v", "P", "X"]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    for c, (row, data, xs, xl) in enumerate([(0, sm, [3, 5, 10, 15, 20, 30], "final_main SNR"),
                                             (1, ss, ["10", "20", "30", "40", "50", "noise_free"], "final_snr level")]):
        for t, tg in enumerate(TG):
            a = ax[row, t]
            for i, lab in enumerate(labs):
                d = data.get(lab, {}).get(tg)
                if not d:
                    continue
                xv = [float(x) if x != "noise_free" else 80.0 for x in xs if x in d]
                yv = [d[x][0] for x in xs if x in d]
                a.plot(xv, yv, color=colors[i % 7], marker=marks[i % 7], lw=2, ms=6, label=lab)
            a.set_xscale("log")
            a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            a.set_xticks([float(x) if x != "noise_free" else 80.0 for x in xs])
            a.set_xticklabels([str(x) if x != "noise_free" else "∞" for x in xs])
            a.set_xlabel(xl)
            a.set_ylabel(f"{tg.upper()} RMSE ({UNIT[tg]})")
            a.grid(alpha=0.25, lw=0.6)
            a.spines[["top", "right"]].set_visible(False)
    ax[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"EXPLORATORY (post-hoc) — setting {setting}: RMSE vs SNR (learned models: 3-seed means; published weights in tables only)", fontsize=10)
    fig.tight_layout()
    p = KX.RES / "figures" / f"rmse_vs_snr_{setting}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def main(settings):
    res = {}
    L = ["# EXPLORE_TABLES (EXPLORATORY, post-hoc)", "",
         "Decided after the final kim-compare results were known (PREREG_EXPLORE.md). Nothing here changes a pre-registered "
         "verdict. KIRA rows are KIRA-NB-min only. Learned families: 3-seed mean ± SD across seeds. Settings: ALL = 1.525 / "
         "2.025 / 2.525 / 3.025 s; P3 = 1.525 / 2.025 / 3.025 s; same patches in both. DNN-H = " + KX.DNNH_CITE + ".",
         "Published H-CNN = Kim et al.'s released 6-PLD + timing network fed our signals (PT-A zero slots, PT-B interpolated "
         "slots, PT-C = PT-A + constant timing channel; -cal = linear recalibration on validation, given extra help).", ""]
    for S in settings:
        L += [f"\n## Setting {S}\n", f"### A. Overall, final_main (stratum all)\n"]
        table_overall(S, "final_main", L, res)
        L += ["\nDevelopment (test_main), same columns:\n"]
        table_overall(S, "dev_test_main", L, res)
        L += ["\nFixed voxel subset (PREREG 4.4; the only voxels on which Bayes is compared), final_main:\n"]
        table_subset(S, "final_main_sub", L, res)
        L += [f"\n### B. Per SNR and noise-free\n"]
        table_snr(S, L, res)
        L += [f"\n### C. Strata (final_main)\n"]
        table_strata(S, L)
        L += [f"\n### D. Shift / OOD (final_shift, final_ood; learned models and NLLS)\n"]
        for nm in ("final_shift", "final_ood"):
            L += [f"\n{nm}:\n"]
            table_overall(S, nm, L, res)
        L += [f"\n### E. Verdicts (final_main RMSE; Bayes rows on the voxel subset; exploratory, unadjusted)\n",
              "| A | B | Target | A RMSE | B RMSE | Δ (A − B) [95 % CI] | Verdict | Set |", "|---|---|---|---|---|---|---|---|"]
        for r in run_pairs(S, res):
            nd = 3 if r["target"] == "cbf" else 4
            L.append(f"| {r['A']} | {r['B']} | {r['target'].upper()} | {r['a'][0]:.{nd}f} | {r['b'][0]:.{nd}f} | "
                     f"{r['diff'][0]:+.{nd}f} [{r['diff'][1]:+.{nd}f}, {r['diff'][2]:+.{nd}f}] | {r['verdict']} | {r['set']} |")
        figure(S, res)
        L += [f"\nFigure: figures/rmse_vs_snr_{S}.png\n"]
    if "ALL" in settings and "P3" in settings:
        L += ["\n## F. ALL → P3 loss per model (final_main; Δ = P3 − ALL RMSE, positive = worse with 3 PLDs)\n",
              "| Model | Target | ALL RMSE | P3 RMSE | Δ [95 % CI] |", "|---|---|---|---|---|"]
        for r in across(res):
            nd = 3 if r["target"] == "cbf" else 4
            L.append(f"| {r['model']} | {r['target'].upper()} | {r['b'][0]:.{nd}f} | {r['a'][0]:.{nd}f} | "
                     f"{r['diff'][0]:+.{nd}f} [{r['diff'][1]:+.{nd}f}, {r['diff'][2]:+.{nd}f}] |")
    (KX.RES / "EXPLORE_TABLES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (KX.RES / "explore_analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:] or ["ALL"])
