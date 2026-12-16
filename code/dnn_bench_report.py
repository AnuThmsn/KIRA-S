"""DNN benchmark report: results/dnn_bench/tables.md, results/DNN_BENCH_SUMMARY.md and .json (results/dnn_bench/README.md).
Comparators (user, 2026-12-16): Bayes-3, NLLS-3 and the DNNs (Kim-3, Luciw-3, QTMnet-3, MLP-3) only.
Reads results/dnn_bench/eval/<run>/ (eval_dnn_bench.py; a *_lrhalf rerun replaces its run when present), the saved LK2D
statistics results/lite2d_3/eval/{test_main_stats.npz, test_snr_slab_stats.npz, eval.json}, NLLS-3's saved test_main
statistics results/eval/test_main_stats.npz and the train.py logs (training minutes). LK2D is not re-tested.
Usage: python code/dnn_bench_report.py   (console output ASCII only)"""
import envguard  # noqa: F401  (must be first)

import sys

ROOT = envguard.KIRA_ROOT
for p in (ROOT / "code" / "signal", ROOT / "experiments" / "e7code", ROOT / "experiments" / "litecode", ROOT / "experiments" / "kscode"):
    sys.path.insert(0, str(p))

import json  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

import config  # noqa: E402
import metrics as MX  # noqa: E402
import model as M  # noqa: E402

RES = ROOT / "results"
OUT = RES / "dnn_bench"
EV = OUT / "eval"
STRATA = (("all", "Overall"), ("gm", "Grey matter"), ("wm", "White matter"), ("bandA", "ATT band A (< 1.525 s)"),
          ("bandB", "ATT band B (1.525–2.525 s)"), ("bandC", "ATT band C (> 2.525 s)"))
COMPS = (("bayes3", "Bayes-3"), ("nlls3", "NLLS-3"), ("kim3_bench", "Kim-3"), ("luciw3_bench", "Luciw-3"),
         ("qtmnet3_bench", "QTMnet-3"), ("mlp3", "MLP-3"))
LABEL = {"LK2D": "LK2D (lite2d_3)", "Bayes-3": "Bayes-3 (posterior mean)", "NLLS-3": "NLLS-3", "Kim-3": "Kim-3 (H-CNN)",
         "Luciw-3": "Luciw-3 (U-Net, MC 50)", "QTMnet-3": "QTMnet-3 (U-Net + CBAM)", "MLP-3": "MLP-3 (voxel-wise)"}
MARGIN = 0.05
LEVELS = ["noise-free", "10", "20", "30", "40", "50"]


def load(p):
    z = np.load(p)
    return {str(n): z[f"stats_{n}"] for n in z["names"]}, [str(s) for s in z["strata"]]


def fmt(t, d):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def train_minutes(log):
    p = ROOT / "logs" / log
    if not p.exists():
        return None
    ts = [float(dict(re.findall(r"(\w+)=([^\s]+)", ln))["time_s"]) for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines()
          if " EPOCH " in ln]
    return dict(epochs=len(ts), total_min=sum(ts) / 60, min_per_epoch=sum(ts) / 60 / max(len(ts), 1)) if ts else None


def run_of(run):
    r2 = run + "_lrhalf"
    return r2 if (EV / r2 / "eval.json").exists() else run


def verdict(dd, ref_rmse):
    lo, hi = dd["rmse"][1], dd["rmse"][2]
    m = MARGIN * ref_rmse
    eq = (-m <= lo) and (hi <= m)
    if hi < 0:
        v = "LK2D better"
    elif lo > 0:
        v = "LK2D worse"
    elif eq:
        v = "equivalent"
    else:
        v = "inconclusive"
    if eq and v != "equivalent":
        v += " (within ±5 %)"
    return v, m, eq


def pick(stats, strata, key):
    return stats[:, :, strata.index(key)]


def main():
    lk_ev = json.loads((RES / "lite2d_3" / "eval" / "eval.json").read_text())
    S, st = load(RES / "lite2d_3" / "eval" / "test_main_stats.npz")
    F, stF = load(RES / "eval" / "test_main_stats.npz")
    A = {"LK2D": (S["LK2D"], st), "NLLS-3": (F["NLLS-3"], stF)}
    dev = {}
    for run, nm in COMPS:
        r = run_of(run)
        dev[nm] = dict(run=r, eval=json.loads((EV / r / "eval.json").read_text()))
        if nm != "NLLS-3":
            z, s3 = load(EV / r / "test_main_stats.npz")
            A[nm] = (z[nm], s3)
    names = ["LK2D"] + [nm for _, nm in COMPS]
    par = {"LK2D": lk_ev["timing"]["LK2D"]["params"]}
    tr = {"LK2D": train_minutes("lite2d_3.log")}
    inf = {"LK2D": (lk_ev["timing"]["LK2D"]["s_per_volume"], "")}
    for nm in names[1:]:
        e = dev[nm]["eval"]
        par[nm] = e.get("params", 0)
        t = e["timing"]
        inf[nm] = (t["s_per_volume"], "†" if nm == "NLLS-3" else "") if "s_per_volume" in t else (t["s_per_volume_brain_voxels"], "†")
        if nm in ("Kim-3", "Luciw-3", "QTMnet-3"):
            tr[nm] = train_minutes(f"{dev[nm]['run']}.log")
    P = S["LK2D"].shape[1]
    idx = MX.boot_idx(P)
    summ = dict(strata={}, paired={}, verdict={}, params=par, training=tr, inference_s_per_volume={k: v[0] for k, v in inf.items()},
                runs={k: v["run"] for k, v in dev.items()}, evals={k: v["eval"] for k, v in dev.items()}, margin=MARGIN)
    L = ["# DNN benchmark: KIRA-Lite-2D (lite2d_3) against Bayes, NLLS and published DNNs on test_main (PLD3)", "",
         f"test_main, {P} patches; pooled over brain voxels with GM or WM fraction ≥ 0.5 (evaluate.strata); 95 % bootstrap CIs over",
         "patches (2,000 resamples, metrics.boot_idx seed 0). Spatial DNNs trained on LK2D's data / budget (results/dnn_bench/README.md);",
         "Bayes-3, MLP-3: voxel-wise, dM/M0 = ybar / voxel M0. Training min = sum of train.py epoch times (MLP-3: signal model, not",
         "comparable, —). Inference s / volume: 24 × 64 × 64 test volume, GPU; † = brain voxels only (Bayes-3: base voxels; NLLS-3:",
         "Levenberg–Marquardt). Luciw-3: mean of 50 MC-dropout passes.", ""]

    def tline(nm, key):
        a, sl = A[nm]
        x = pick(a, sl, key)
        p_ = par.get(nm, 0)
        ps = f"{p_:,}" if p_ else "—"
        t = tr.get(nm)
        ts = f"{t['total_min']:.0f} ({t['epochs']} ep)" if t else "—"
        iv = inf.get(nm)
        ivs = f"{iv[0]:.3f}{iv[1]}" if iv else "—"
        rc, ra = MX.pooled_ci(x[0], idx), MX.pooled_ci(x[1], idx)
        return (f"| {LABEL[nm]} | {fmt(rc['mae'], 2)} | {fmt(rc['rmse'], 2)} | {fmt(rc['ccc'], 3)} | {fmt(ra['mae'], 3)} | {fmt(ra['rmse'], 3)} | "
                f"{fmt(ra['ccc'], 3)} | {ps} | {ts} | {ivs} |"), dict(CBF=rc, ATT=ra)

    head = ["| Method | CBF MAE | CBF RMSE | CBF CCC | ATT MAE (s) | ATT RMSE (s) | ATT CCC | params | training min | inference s / vol |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    tables = {}
    for key, title in STRATA:
        T = [f"## {title}", ""] + head
        summ["strata"][key] = {}
        for nm in names:
            ln, rec = tline(nm, key)
            T.append(ln)
            summ["strata"][key][nm] = rec
        T.append("")
        tables[key] = T
        L += T
    P_ = ["## Paired differences LK2D − comparator (same patches; negative ΔMAE / ΔRMSE or positive ΔCCC = LK2D better)", "",
          "| Comparator | Stratum | Target | ΔMAE | ΔRMSE | ΔCCC | verdict (overall only) |", "|---|---|---|---|---|---|---|"]
    V = ["## Verdicts (rule in results/dnn_bench/README.md; test_main overall; margin = 5 % of the comparator's RMSE)", "",
         "| Comparator | CBF ΔRMSE [95 % CI] | ±5 % margin | CBF verdict | ATT ΔRMSE (s) [95 % CI] | ±5 % margin | ATT verdict |",
         "|---|---|---|---|---|---|---|"]
    for nm in names[1:]:
        summ["paired"][nm], summ["verdict"][nm] = {}, {}
        vr = {}
        for key, title in STRATA:
            summ["paired"][nm][key] = {}
            for t, ti, d in (("CBF", 0, 2), ("ATT (s)", 1, 3)):
                dd = MX.paired_diff_ci(pick(*A["LK2D"], key)[ti], pick(*A[nm], key)[ti], idx)
                tg = t.split()[0]
                summ["paired"][nm][key][tg] = dd
                vs = ""
                if key == "all":
                    ref = MX.pooled_ci(pick(*A[nm], key)[ti], idx)["rmse"][0]
                    v, m, eq = verdict(dd, ref)
                    vr[tg] = (dd, m, v)
                    summ["verdict"][nm][tg] = dict(diff_rmse=dd["rmse"], margin=m, comparator_rmse=ref, equivalent=eq, verdict=v)
                    vs = v
                P_.append(f"| {nm} | {title} | {t} | {fmt(dd['mae'], d + 1)} | {fmt(dd['rmse'], d + 1)} | {fmt(dd['ccc'], 4)} | {vs} |")
        V.append(f"| {nm} | {fmt(vr['CBF'][0]['rmse'], 3)} | ±{vr['CBF'][1]:.3f} | **{vr['CBF'][2]}** | {fmt(vr['ATT'][0]['rmse'], 4)} | "
                 f"±{vr['ATT'][1]:.4f} | **{vr['ATT'][2]}** |")
    P_.append("")
    V.append("")
    L += P_ + V
    zl = np.load(RES / "lite2d_3" / "eval" / "test_snr_slab_stats.npz")
    zd = {nm: np.load(EV / dev[nm]["run"] / "test_snr_slab_stats.npz") for nm in names[1:]}
    summ["test_snr_slab"] = {}
    SN = []
    for tg, ti, d in (("CBF", 0, 2), ("ATT (s)", 1, 3)):
        SN += [f"## test_snr_slab: {tg} RMSE against SNR (30 patches per level; GM or WM ≥ 0.5; 95 % CIs)", "",
               "| Level | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for lv in LEVELS:
            cells = []
            for nm in names:
                a = zl[f"{lv}|{nm}"] if nm == "LK2D" else zd[nm][f"{lv}|{nm}"]
                r = MX.pooled_ci(a[ti, :, 0], MX.boot_idx(a.shape[1]))
                summ["test_snr_slab"].setdefault(lv, {}).setdefault(nm, {})[tg.split()[0]] = r["rmse"]
                cells.append(fmt(r["rmse"], d))
            SN.append(f"| {lv} | " + " | ".join(cells) + " |")
        SN.append("")
    L += SN
    (OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (RES / "DNN_BENCH_SUMMARY.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    Sm = ["# Benchmark summary: KIRA-Lite-2D vs Bayes, NLLS and published DNNs (PLD3, test_main)", "",
          "Rule, fairness settings and adaptations: results/dnn_bench/README.md (written before any result). All tables: results/dnn_bench/tables.md.",
          "Machine-readable: results/DNN_BENCH_SUMMARY.json. LK2D not re-tested (saved statistics). Runs: "
          + "; ".join(f"{k}: {v['run']}" for k, v in dev.items()) + ".", ""]
    Sm += ["## test_main overall", ""] + tables["all"][2:] + V
    Sm += ["## Strata (CBF RMSE / ATT RMSE, point estimates; CIs in tables.md)", "",
           "| Method | " + " | ".join(t for _, t in STRATA[1:]) + " |", "|---|" + "---|" * (len(STRATA) - 1)]
    for nm in names:
        cells = [f"{summ['strata'][k][nm]['CBF']['rmse'][0]:.2f} / {summ['strata'][k][nm]['ATT']['rmse'][0]:.3f}" for k, _ in STRATA[1:]]
        Sm.append(f"| {LABEL[nm]} | " + " | ".join(cells) + " |")
    Sm.append("")
    Sm += SN
    (RES / "DNN_BENCH_SUMMARY.md").write_text("\n".join(Sm) + "\n", encoding="utf-8")
    for nm in names[1:]:
        v = summ["verdict"][nm]
        print(nm, "CBF", [round(x, 3) for x in v["CBF"]["diff_rmse"]], v["CBF"]["verdict"].encode("ascii", "replace").decode(),
              "| ATT", [round(x, 4) for x in v["ATT"]["diff_rmse"]], v["ATT"]["verdict"].encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
