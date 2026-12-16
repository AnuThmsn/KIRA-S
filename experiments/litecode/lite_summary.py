"""KIRA-Lite summary tables (step 5) from the single test evaluations (lite_eval.py: results.json + test_preds.npz).
--interim: seed 1 only (E120_lite, E121_lite_distill) -> experiments/KIRA_LITE_INTERIM.md
default:   3 seeds of both -> experiments/KIRA_LITE_SUMMARY.md (+ KIRA_LITE_SUMMARY.json)
Comparators on the identical signals: Bayes (E06 posterior mean for RMSE, median for MAE), old KIRA-S3, E78 (the run
with the same seed; 3-seed mean ± SD), MLP-3 (checkpoint mlp3, sigma_hat floor 0.1 x median as E06; re-predicted here,
deterministic). Paired 95 % block-bootstrap CIs (2,000 resamples, blocks of 1,000): seed-mean difference vs the E78
seed-mean and vs old KIRA-S3 (e8lib.seed_paired). test_voxels from results.json (per-seed paired CIs; not re-predicted).
Usage: python experiments/litecode/lite_summary.py [--interim]"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e8code"))
import e8lib as E8  # noqa: I001  (envguard first via sig_common)

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import e7lib as E  # noqa: E402
import sig_common as sc  # noqa: E402
import sig_model as SM  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
EXP = E.EXP
RUNS = {"L0": ["E120_lite", "E120_lite_s2", "E120_lite_s3"], "L1": ["E121_lite_distill", "E121_lite_distill_s2", "E121_lite_distill_s3"]}
E78 = ["E78_combined", "E78_s2", "E78_s3"]
SETS = ["test_signal", "snr10", "snr20", "snr30", "snr40", "snr50", "noise_free"]
SIZE = {"KIRA-S3 (old)": 79_887, "E78": 82_613}


def load_preds(exp):
    with np.load(EXP / exp / "test_preds.npz") as z:
        return {k: z[k].astype(np.float64) for k in z.files}


@torch.no_grad()
def mlp3_preds():
    net = SM.MLP(3).cuda().eval()
    common.load_weights(net, sc.CKPT / "mlp3" / "best.pt")
    w = torch.tensor(sc.plds_of(3), device="cuda")
    sets = E.load_e06_sets()
    tsn = sc.load_signal_set("test_snr_signal")
    sel = torch.nonzero(tsn["level"].round().long() == 0)[:50_000, 0]
    sets["noise_free"] = {x: tsn[x][sel] for x in ("ybar6", "sig6", "cbf", "att")}
    del tsn
    out = {}
    for sn, d in sets.items():
        cb, at = [], []
        for i in range(0, d["cbf"].numel(), 50_000):
            y, s = sc.inputs(d["ybar6"][i:i + 50_000], d["sig6"][i:i + 50_000], 3, med_frac=0.1)
            o = net(y, s, w)
            cb.append(o["cbf"].float())
            at.append(o["att"].float())
        out[sn] = dict(CBF=torch.cat(cb).double().cpu().numpy(), ATT=torch.cat(at).double().cpu().numpy())
    return out


def strata_of(P, sn):
    t = P[f"{sn}__truth__CBF"]
    out = {"all": np.ones(t.size, bool)}
    if sn == "test_signal":
        snr = P["test_signal__truth__snr"]
        for nm, lo, hi in E.SNR_BINS:
            out[nm] = (snr >= lo) & (snr < hi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", action="store_true")
    a = ap.parse_args()
    ns = 1 if a.interim else 3
    runs = {k: v[:ns] for k, v in RUNS.items()}
    res = {k: [json.loads((EXP / e / "results.json").read_text()) for e in v] for k, v in runs.items()}
    P = {k: [load_preds(e) for e in v] for k, v in runs.items()}
    P0 = P["L0"][0]
    e06 = {sn: E.e06_preds(sn, 3) for sn in SETS if sn != "noise_free"}
    mlp = mlp3_preds()
    # ---------------- per-SNR table
    rows, out = [], dict(per_stratum={}, overall={}, size={}, calib={})
    for sn in SETS:
        for st, m in strata_of(P0, sn).items():
            key = f"{sn}/{st}"
            r = {}
            for tg in ("CBF", "ATT"):
                t = P0[f"{sn}__truth__{tg}"][m]
                b = e06.get(sn)
                bay = None
                if b is not None:
                    bm, bd = (b["mc"], b["dc"]) if tg == "CBF" else (b["ma"], b["da"])
                    bay = dict(RMSE=E.metrics(t, bm[m])["RMSE"], MAE=E.metrics(t, bd[m])["MAE"])
                old = E.metrics(t, P0[f"{sn}__old__{tg}"][m])
                ent = dict(bayes=bay, old=old, mlp3=E.metrics(t, mlp[sn][tg][m]))
                e78 = [E.metrics(t, p[f"{sn}__ref__{tg}"][m]) for p in P["L0"]]
                ent["E78"] = {x: [float(np.mean([e[x] for e in e78])), float(np.std([e[x] for e in e78], ddof=1)) if ns > 1 else float("nan")] for x in e78[0]}
                for L in ("L0", "L1"):
                    ms = [E.metrics(t, p[f"{sn}__run__{tg}"][m]) for p in P[L]]
                    ent[L] = {x: [float(np.mean([e[x] for e in ms])), float(np.std([e[x] for e in ms], ddof=1)) if ns > 1 else float("nan")] for x in ms[0]}
                    if bay:
                        g_old = dict(RMSE=old["RMSE"] - bay["RMSE"], MAE=old["MAE"] - bay["MAE"])
                        g = dict(RMSE=ent[L]["RMSE"][0] - bay["RMSE"], MAE=ent[L]["MAE"][0] - bay["MAE"])
                        ent[L]["gap"] = g
                        ent[L]["closure_vs_old"] = {x: E.closure(g_old[x], g[x]) for x in g}
                if bay:
                    g = dict(RMSE=ent["E78"]["RMSE"][0] - bay["RMSE"], MAE=ent["E78"]["MAE"][0] - bay["MAE"])
                    ent["E78"]["gap"] = g
                    ent["E78"]["closure_vs_old"] = {x: E.closure(old[x] - bay[x], g[x]) for x in g}
                r[tg] = ent
            out["per_stratum"][key] = r
    # ---------------- overall paired (seed-mean) CIs on test_signal and the levels
    for sn in SETS:
        for st, m in strata_of(P0, sn).items():
            if sn != "test_signal" and st != "all":
                continue
            key = f"{sn}/{st}"
            out["overall"][key] = {}
            for tg in ("CBF", "ATT"):
                t = P0[f"{sn}__truth__{tg}"][m]
                e78 = [p[f"{sn}__ref__{tg}"][m] for p in P["L0"]]
                old = [P0[f"{sn}__old__{tg}"][m]] * ns
                for L in ("L0", "L1"):
                    c = [p[f"{sn}__run__{tg}"][m] for p in P[L]]
                    out["overall"][key][f"{L}_{tg}"] = dict(vs_E78=E8.seed_paired(t, c, e78, seed=11), vs_old=E8.seed_paired(t, c, old, seed=12))
                if True:
                    c0, c1 = [p[f"{sn}__run__{tg}"][m] for p in P["L0"]], [p[f"{sn}__run__{tg}"][m] for p in P["L1"]]
                    out["overall"][key][f"L1_vs_L0_{tg}"] = E8.seed_paired(t, c1, c0, seed=13)
    # ---------------- size / speed / calibration
    for L in ("L0", "L1"):
        rr = res[L]
        out["size"][L] = dict(param_report=rr[0]["param_report"], params=rr[0]["params"],
                              train_min=[r["train_time_s"] / 60 for r in rr], epochs=[r["epochs"][0] for r in rr],
                              infer_s_per_1M=[r["infer_s_per_1M"] for r in rr])
        cal = {}
        for sn, rs in rr[0]["calib"].items():
            for st in rs:
                cal[f"{sn}/{st}"] = {x: float(np.mean([r["calib"][sn][st][x] for r in rr])) for x in ("sdz_CBF", "sdz_ATT", "cov90_CBF", "cov90_ATT")}
        out["calib"][L] = cal
        out["size"][L]["voxels"] = [dict(CBF=r["sets"]["test_voxels"]["all"]["CBF"]["run"]["RMSE"], ATT=r["sets"]["test_voxels"]["all"]["ATT"]["run"]["RMSE"],
                                         CBF_vs_E78=r["sets"]["test_voxels"]["all"]["CBF"]["vs_ref"]["RMSE"], CBF_vs_old=r["sets"]["test_voxels"]["all"]["CBF"]["vs_old"]["RMSE"],
                                         ATT_vs_old=r["sets"]["test_voxels"]["all"]["ATT"]["vs_old"]["RMSE"]) for r in rr]
    e78r = [json.loads((EXP / e / "results.json").read_text()) for e in E78[:ns]]
    out["size"]["E78"] = dict(params=82_613, train_min=[r["train_time_s"] / 60 for r in e78r], epochs=[r["epochs"][0] for r in e78r],
                              infer_s_per_1M=[r["infer_s_per_1M"] for r in e78r],
                              voxels=[dict(CBF=r["sets"]["test_voxels"]["all"]["CBF"]["run"]["RMSE"], ATT=r["sets"]["test_voxels"]["all"]["ATT"]["run"]["RMSE"]) for r in e78r])
    name = "KIRA_LITE_INTERIM" if a.interim else "KIRA_LITE_SUMMARY"
    (EXP / f"{name}.json").write_text(json.dumps(out, indent=1))
    (EXP / f"{name}.md").write_text(report(out, ns, a.interim), encoding="utf-8")
    print(report(out, ns, a.interim))


def pm(x, nd):
    return f"{x[0]:.{nd}f}" + ("" if np.isnan(x[1]) else f" ± {x[1]:.{nd}f}")


def ci(d, nd):
    return f"{d[0]:+.{nd}f} [{d[1]:+.{nd}f}, {d[2]:+.{nd}f}]"


def report(o, ns, interim):
    sd = "" if ns == 1 else " (3-seed mean ± SD)"
    L = [f"# KIRA-Lite — {'interim (seed 1 only)' if interim else 'summary (3 seeds)'}: KIRA signal benchmark, PLD3", "",
         "Test protocol = E78's (e7_eval): test_signal = the E06 subset (first 100,000, SNR log-U 2-60), test_snr_signal levels "
         "10-50 (50,000 each; E06 subsets), noise-free (first 50,000), test_voxels. Each model tested once. L0 = E120 (no "
         "distillation), L1 = E121 (Bayes distillation). E78 = the E78 runs with the same seeds. Bayes = E06 (RMSE vs posterior "
         "mean, MAE vs posterior median). Closure = (gap_old − gap) / gap_old vs old KIRA-S3.", ""]
    # table 1
    L += [f"## 1. Per SNR level{sd}", ""]
    for tg, nd in (("CBF", 3), ("ATT", 4)):
        L += [f"### {tg}", "", "| Set / stratum | Model | RMSE | MAE | CCC | bias | gap RMSE | gap MAE | closure RMSE / MAE vs old |",
              "|---|---|---|---|---|---|---|---|---|"]
        for key, r in o["per_stratum"].items():
            e = r[tg]
            if e["bayes"]:
                L.append(f"| {key} | Bayes | {e['bayes']['RMSE']:.{nd}f} | {e['bayes']['MAE']:.{nd}f} | – | – | 0 | 0 | – |")
            for nm, lab in (("old", "old KIRA-S3"), ("mlp3", "MLP-3")):
                m = e[nm]
                g = "– | –" if not e["bayes"] else f"{m['RMSE'] - e['bayes']['RMSE']:+.{nd}f} | {m['MAE'] - e['bayes']['MAE']:+.{nd}f}"
                L.append(f"| {key} | {lab} | {m['RMSE']:.{nd}f} | {m['MAE']:.{nd}f} | {m['CCC']:.4f} | {m['Bias']:+.{nd}f} | {g} | – |")
            for nm, lab in (("E78", "E78"), ("L0", "KIRA-Lite L0"), ("L1", "KIRA-Lite L1")):
                m = e[nm]
                g = "– | – | –"
                if "gap" in m:
                    c = m["closure_vs_old"]
                    g = f"{m['gap']['RMSE']:+.{nd}f} | {m['gap']['MAE']:+.{nd}f} | {100 * c['RMSE']:+.0f} % / {100 * c['MAE']:+.0f} %"
                L.append(f"| {key} | {lab} | {pm(m['RMSE'], nd)} | {pm(m['MAE'], nd)} | {m['CCC'][0]:.4f} | {m['Bias'][0]:+.{nd}f} | {g} |")
        L.append("")
    # table 2
    L += ["## 2. Overall: paired differences (this − comparator; seed-mean difference, 95 % block-bootstrap CI over signals)", "",
          "| Set / stratum | Model | CBF RMSE vs E78 | CBF RMSE vs old | CBF MAE vs E78 | CBF MAE vs old | ATT RMSE vs E78 | ATT RMSE vs old | ATT MAE vs E78 | ATT MAE vs old |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in o["overall"].items():
        for Lm in ("L0", "L1"):
            cells = []
            for tg, nd in (("CBF", 3), ("ATT", 4)):
                for x in ("RMSE", "MAE"):
                    for vs in ("vs_E78", "vs_old"):
                        cells.append(ci(r[f"{Lm}_{tg}"][vs][x]["diff"], nd))
            L.append(f"| {key} | {Lm} | " + " | ".join(cells) + " |")
    L += ["", "L1 − L0 (distillation effect):", "", "| Set / stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |", "|---|---|---|---|---|"]
    for key, r in o["overall"].items():
        L.append(f"| {key} | " + " | ".join(ci(r[f"L1_vs_L0_{tg}"][x]["diff"], 3 if tg == "CBF" else 4) for tg in ("CBF", "ATT") for x in ("RMSE", "MAE")) + " |")
    # voxels
    L += ["", "test_voxels (per seed, CBF / ATT RMSE; paired CIs from each run's results.json):", ""]
    for Lm in ("L0", "L1"):
        for i, v in enumerate(o["size"][Lm]["voxels"]):
            L.append(f"- {Lm} seed {i + 1}: CBF {v['CBF'][0]:.3f} (vs E78 {ci(v['CBF_vs_E78'], 3)}, vs old {ci(v['CBF_vs_old'], 3)}), "
                     f"ATT {v['ATT'][0]:.4f} (vs old {ci(v['ATT_vs_old'], 4)})")
    L.append("- E78: " + ", ".join(f"CBF {v['CBF'][0]:.3f} / ATT {v['ATT'][0]:.4f}" for v in o["size"]["E78"]["voxels"]))
    # table 3
    L += ["", "## 3. Size and speed", "", "| Model | Params | Training (min) | Epochs run (best) | Inference s / 1M signals |", "|---|---|---|---|---|"]
    for Lm in ("L0", "L1", "E78"):
        s = o["size"][Lm]
        L.append(f"| {Lm} | {s['params']:,} | {', '.join(f'{x:.1f}' for x in s['train_min'])} | {', '.join(f'{e[0]} ({e[1]})' for e in s['epochs'])} | "
                 f"{', '.join(f'{x:.2f}' for x in s['infer_s_per_1M'])} |")
    L.append(f"| KIRA-S3 (old) | {SIZE['KIRA-S3 (old)']:,} | – | – | – |")
    pr = o["size"]["L0"]["param_report"]
    L += ["", "KIRA-Lite per module: " + ", ".join(f"{k} {v:,}" for k, v in pr.items()) + ".", ""]
    # table 4
    L += [f"## 4. Calibration (SD of standardised errors; 1 = calibrated) and 90 % coverage from the raw variances{' (seed mean)' if ns > 1 else ''}", "",
          "| Set / stratum | L0 SD z CBF | L0 SD z ATT | L0 cov90 CBF | L0 cov90 ATT | L1 SD z CBF | L1 SD z ATT | L1 cov90 CBF | L1 cov90 ATT |",
          "|---|---|---|---|---|---|---|---|---|"]
    for key in o["calib"]["L0"]:
        a, b = o["calib"]["L0"][key], o["calib"]["L1"][key]
        L.append(f"| {key} | {a['sdz_CBF']:.3f} | {a['sdz_ATT']:.3f} | {a['cov90_CBF']:.3f} | {a['cov90_ATT']:.3f} | "
                 f"{b['sdz_CBF']:.3f} | {b['sdz_ATT']:.3f} | {b['cov90_CBF']:.3f} | {b['cov90_ATT']:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
