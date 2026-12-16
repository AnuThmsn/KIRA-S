"""KIRA-Lite L2 summary (docs/KIRA-Lite_L2_Prompt.md) -> experiments/KIRA_LITE_L2_SUMMARY.md / .json, same format as
KIRA_LITE_SUMMARY.md: per-SNR tables (Bayes, old KIRA-S3, E78, L0, L1, each L2 run) with bias per bin, noise-free and
test_voxels, paired CIs against L0 and against E78 (seed-matched; seed-mean difference when a run has several seeds),
calibration (SD z, 90 % coverage), parameters, training and inference time. All numbers from each run's single test
evaluation (results.json + test_preds.npz).
Usage: python experiments/litecode/lite2_summary.py L0=E120_lite,E120_lite_s2,E120_lite_s3 L1=E121_lite_distill,... E123=E123_point_loss ...
(the first argument is the L0 reference for the 'vs L0' CIs; seeds must be in the same order 4321, 1234, 5678 for every run)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e8code"))
import e8lib as E8  # noqa: I001  (envguard first via sig_common)

import json  # noqa: E402

import numpy as np  # noqa: E402

import e7lib as E  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
EXP = E.EXP
SETS = ["test_signal", "snr10", "snr20", "snr30", "snr40", "snr50", "noise_free"]


def load_preds(exp):
    with np.load(EXP / exp / "test_preds.npz") as z:
        return {k: z[k].astype(np.float64) for k in z.files}


def strata_of(P, sn):
    out = {"all": np.ones(P[f"{sn}__truth__CBF"].size, bool)}
    if sn == "test_signal":
        snr = P["test_signal__truth__snr"]
        for nm, lo, hi in E.SNR_BINS:
            out[nm] = (snr >= lo) & (snr < hi)
    return out


def ms(ms_list):
    return {x: [float(np.mean([e[x] for e in ms_list])), float(np.std([e[x] for e in ms_list], ddof=1)) if len(ms_list) > 1 else float("nan")]
            for x in ms_list[0]}


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    runs = {k: v.split(",") for k, v in runs.items()}
    labels = list(runs)
    ref0 = labels[0]
    res = {k: [json.loads((EXP / e / "results.json").read_text()) for e in v] for k, v in runs.items()}
    P = {k: [load_preds(e) for e in v] for k, v in runs.items()}
    P0 = P[ref0][0]
    e06 = {sn: E.e06_preds(sn, 3) for sn in SETS if sn != "noise_free"}
    out = dict(runs=runs, per_stratum={}, paired={}, size={}, calib={})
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
                    bay = dict(RMSE=E.metrics(t, bm[m])["RMSE"], MAE=E.metrics(t, bd[m])["MAE"], Bias=float((bm[m] - t).mean()))
                ent = dict(bayes=bay, old=E.metrics(t, P0[f"{sn}__old__{tg}"][m]))
                nmax = max(len(v) for v in P.values())
                src = max(P.values(), key=len)
                ent["E78"] = ms([E.metrics(t, p[f"{sn}__ref__{tg}"][m]) for p in src[:nmax]])
                for L in labels:
                    ent[L] = ms([E.metrics(t, p[f"{sn}__run__{tg}"][m]) for p in P[L]])
                    if bay:
                        go = ent["old"]["RMSE"] - bay["RMSE"]
                        ent[L]["closure_vs_old_RMSE"] = E.closure(go, ent[L]["RMSE"][0] - bay["RMSE"])
                r[tg] = ent
            out["per_stratum"][key] = r
            if sn == "test_signal" or st == "all":
                out["paired"][key] = {}
                for tg in ("CBF", "ATT"):
                    t = P0[f"{sn}__truth__{tg}"][m]
                    for L in labels[1:]:
                        n = len(P[L])
                        c = [p[f"{sn}__run__{tg}"][m] for p in P[L]]
                        l0 = [p[f"{sn}__run__{tg}"][m] for p in P[ref0][:n]]
                        e78 = [p[f"{sn}__ref__{tg}"][m] for p in P[L]]
                        out["paired"][key][f"{L}_{tg}"] = dict(vs_L0=E8.seed_paired(t, c, l0, seed=31), vs_E78=E8.seed_paired(t, c, e78, seed=32))
                    c0 = [p[f"{sn}__run__{tg}"][m] for p in P[ref0]]
                    out["paired"][key][f"{ref0}_{tg}"] = dict(vs_E78=E8.seed_paired(t, c0, [p[f"{sn}__ref__{tg}"][m] for p in P[ref0]], seed=32))
    for L in labels:
        rr = res[L]
        out["size"][L] = dict(exps=runs[L], params=rr[0]["params"], train_min=[r["train_time_s"] / 60 for r in rr], epochs=[r["epochs"][0] for r in rr],
                              infer_s_per_1M=[r["infer_s_per_1M"] for r in rr],
                              voxels=[dict(CBF=r["sets"]["test_voxels"]["all"]["CBF"]["run"]["RMSE"], CBF_bias=r["sets"]["test_voxels"]["all"]["CBF"]["run"]["Bias"][0],
                                           ATT=r["sets"]["test_voxels"]["all"]["ATT"]["run"]["RMSE"], CBF_vs_E78=r["sets"]["test_voxels"]["all"]["CBF"]["vs_ref"]["RMSE"],
                                           CBF_vs_old=r["sets"]["test_voxels"]["all"]["CBF"]["vs_old"]["RMSE"], ATT_vs_old=r["sets"]["test_voxels"]["all"]["ATT"]["vs_old"]["RMSE"]) for r in rr],
                              targets=[r["targets"] for r in rr])
        cal = {}
        for sn, rs in rr[0]["calib"].items():
            for st in rs:
                cal[f"{sn}/{st}"] = {x: float(np.mean([r["calib"][sn][st][x] for r in rr])) for x in ("sdz_CBF", "sdz_ATT", "cov90_CBF", "cov90_ATT")}
        out["calib"][L] = cal
    (EXP / "KIRA_LITE_L2_SUMMARY.json").write_text(json.dumps(out, indent=1))
    md = report(out, labels)
    (EXP / "KIRA_LITE_L2_SUMMARY.md").write_text(md, encoding="utf-8")
    print(md)


def pm(x, nd):
    return f"{x[0]:.{nd}f}" + ("" if np.isnan(x[1]) else f" ± {x[1]:.{nd}f}")


def ci(d, nd):
    return f"{d[0]:+.{nd}f} [{d[1]:+.{nd}f}, {d[2]:+.{nd}f}]"


def report(o, labels):
    ref0 = labels[0]
    L = ["# KIRA-Lite L2 — summary: KIRA signal benchmark, PLD3", "",
         "Test protocol = E78's (e7_eval): test_signal = the E06 subset (first 100,000, SNR log-U 2-60), test_snr_signal levels 10-50 "
         "(50,000 each), noise-free (first 50,000), test_voxels. Each model tested once. Runs (seeds in the order 4321, 1234, 5678): "
         + "; ".join(f"{k} = {', '.join(v)}" for k, v in o["runs"].items()) + ". E78 = the E78 runs with the same seeds. Values with "
         "± are seed means ± SD. Bayes = E06 (RMSE vs posterior mean, MAE vs posterior median). Closure vs old KIRA-S3 on RMSE.", ""]
    for tg, nd in (("CBF", 3), ("ATT", 4)):
        L += [f"## 1{'a' if tg == 'CBF' else 'b'}. {tg} per SNR level: RMSE (bias)", "",
              "| Set / stratum | Bayes | old KIRA-S3 | E78 | " + " | ".join(labels) + " |", "|---|---|---|---|" + "---|" * len(labels)]
        for key, r in o["per_stratum"].items():
            e = r[tg]
            b = f"{e['bayes']['RMSE']:.{nd}f} ({e['bayes']['Bias']:+.{nd}f})" if e["bayes"] else "–"
            cells = [b, f"{e['old']['RMSE']:.{nd}f} ({e['old']['Bias']:+.{nd}f})", f"{pm(e['E78']['RMSE'], nd)} ({e['E78']['Bias'][0]:+.{nd}f})"]
            cells += [f"{pm(e[x]['RMSE'], nd)} ({e[x]['Bias'][0]:+.{nd}f})" for x in labels]
            L.append(f"| {key} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["CBF MAE / CCC and closure vs old KIRA-S3 (RMSE):", "", "| Set / stratum | " + " | ".join(f"{x} MAE | {x} CCC | {x} closure" for x in labels) + " |",
          "|---|" + "---|---|---|" * len(labels)]
    for key, r in o["per_stratum"].items():
        e = r["CBF"]
        L.append(f"| {key} | " + " | ".join(f"{pm(e[x]['MAE'], 3)} | {e[x]['CCC'][0]:.4f} | " + (f"{100 * e[x]['closure_vs_old_RMSE']:+.0f} %" if "closure_vs_old_RMSE" in e[x] else "–")
                                            for x in labels) + " |")
    L += ["", f"## 2. Paired differences (this − comparator; seed-mean difference, 95 % block-bootstrap CI over signals)", "",
          f"| Set / stratum | Run | CBF RMSE vs {ref0} | CBF RMSE vs E78 | CBF MAE vs {ref0} | ATT RMSE vs {ref0} | ATT RMSE vs E78 |", "|---|---|---|---|---|---|---|"]
    for key, r in o["paired"].items():
        for x in labels[1:]:
            c, a = r[f"{x}_CBF"], r[f"{x}_ATT"]
            L.append(f"| {key} | {x} | {ci(c['vs_L0']['RMSE']['diff'], 3)} | {ci(c['vs_E78']['RMSE']['diff'], 3)} | {ci(c['vs_L0']['MAE']['diff'], 3)} | "
                     f"{ci(a['vs_L0']['RMSE']['diff'], 4)} | {ci(a['vs_E78']['RMSE']['diff'], 4)} |")
        L.append(f"| {key} | {ref0} | – | {ci(r[f'{ref0}_CBF']['vs_E78']['RMSE']['diff'], 3)} | – | – | {ci(r[f'{ref0}_ATT']['vs_E78']['RMSE']['diff'], 4)} |")
    L += ["", "## 3. test_voxels (per seed; paired CIs from each run's results.json)", ""]
    for x in labels:
        for i, v in enumerate(o["size"][x]["voxels"]):
            L.append(f"- {x} seed {i + 1}: CBF RMSE {v['CBF'][0]:.3f} (bias {v['CBF_bias']:+.3f}; vs E78 {ci(v['CBF_vs_E78'], 3)}, vs old {ci(v['CBF_vs_old'], 3)}), "
                     f"ATT {v['ATT'][0]:.4f} (vs old {ci(v['ATT_vs_old'], 4)})")
    L += ["", "## 4. Size, speed and targets", "", "| Run | Params | Training (min) | Epochs run (best) | Inference s / 1M | CBF ≤ 5.05 | ATT not worse than old | ≤ 25k |",
          "|---|---|---|---|---|---|---|---|"]
    for x in labels:
        s = o["size"][x]
        tg = s["targets"]
        L.append(f"| {x} | {s['params']:,} | {', '.join(f'{v:.1f}' for v in s['train_min'])} | {', '.join(f'{e[0]} ({e[1]})' for e in s['epochs'])} | "
                 f"{', '.join(f'{v:.2f}' for v in s['infer_s_per_1M'])} | {', '.join('yes' if t['cbf_met'] else 'no' for t in tg)} | "
                 f"{', '.join('yes' if t['att_not_worse_than_old'] else 'no' for t in tg)} | {'yes' if tg[0]['params_met'] else 'no'} |")
    L += ["", "E78: 82,613 params; old KIRA-S3: 79,887.", "", "## 5. Calibration (SD of standardised errors; 1 = calibrated) and 90 % coverage (seed mean)", "",
          "| Set / stratum | " + " | ".join(f"{x} SD z CBF | {x} SD z ATT | {x} cov90 CBF | {x} cov90 ATT" for x in labels) + " |", "|---|" + "---|---|---|---|" * len(labels)]
    for key in o["calib"][ref0]:
        L.append(f"| {key} | " + " | ".join(f"{o['calib'][x][key]['sdz_CBF']:.3f} | {o['calib'][x][key]['sdz_ATT']:.3f} | {o['calib'][x][key]['cov90_CBF']:.3f} | "
                                            f"{o['calib'][x][key]['cov90_ATT']:.3f}" for x in labels) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
