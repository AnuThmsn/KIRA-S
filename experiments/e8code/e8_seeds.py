"""Multi-seed paired comparison on KIRA val (lite/loss job): candidate seed groups vs the reference seed group, seeds
paired by position (seed 4321, 1234, 5678). Only these results count as conclusions (brief).
Per stratum (all, SNR bins, ATT bands, CBF ranges) and metric (RMSE, MAE, bias, CCC; CBF and ATT): 3-seed mean ± SD of
each group, the mean paired difference with (a) a 95 % block-bootstrap CI over signals (same resampled blocks for all
models) and (b) a t interval over the seed pairs; gap to the Bayes optimum (first 30,000 val signals) and closure vs the
reference; calibration (SD of the standardised errors per SNR bin). Decision: best = lowest 3-seed mean val CBF RMSE among
candidates whose ATT RMSE and MAE are not worse than the reference beyond the bootstrap CI half-width.
Usage: python experiments/e8code/e8_seeds.py --ref E78_combined,E78_s2,E78_s3 --cand A,A_s2,A_s3 [--cand ...] --out NAME"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e8lib as L8  # noqa: E402,I001

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

import sig_common as sc  # noqa: E402

E = L8.E
sys.stdout.reconfigure(encoding="utf-8")
TGT = ("CBF", "ATT")
METS = ("RMSE", "MAE", "Bias", "CCC")


def group_stats(names, val, T, st, nb, bay):
    P = [L8.full_preds(n, "val", val) for n in names]
    cal = [L8.calib(T["CBF"], T["ATT"], p, {s: st[s] for s in ["all"] + [b[0] for b in E.SNR_BINS]}) for p in P]
    gap = {}
    for s in ["all"] + [b[0] for b in E.SNR_BINS]:
        m = st[s][:nb]
        gap[s] = {}
        for t, key in (("CBF", "cbf"), ("ATT", "att")):
            for mm, bi in (("RMSE", 0), ("MAE", 1)):
                gb = E.metrics(T[t][:nb][m], bay[t][bi][m])[mm]
                gap[s][f"{t}_{mm}"] = [E.metrics(T[t][:nb][m], p[key][:nb][m])[mm] - gb for p in P]
    return P, cal, gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = a.ref.split(",")
    val = sc.load_signal_set("val")
    tc, ta, snr = (val[x].double().cpu().numpy() for x in ("cbf", "att", "snr"))
    st = E.strata(tc, ta, snr)
    T = dict(CBF=tc, ATT=ta)
    k = E.load_cfg(E.EXP / ref[0])["k"]
    with np.load(E.DIAG / f"bayes_val_pld{k}.npz") as z:
        nb = int(z["n"])
        bay = dict(CBF=(z["mc"].astype(np.float64), z["dc"].astype(np.float64)), ATT=(z["ma"].astype(np.float64), z["da"].astype(np.float64)))
    PR, cal_r, gap_r = group_stats(ref, val, T, st, nb, bay)
    res = dict(ref=ref, k=k, strata=list(st), cands={}, ref_calib=cal_r, ref_gap=gap_r)
    for cs in a.cand:
        cn = cs.split(",")
        PC, cal_c, gap_c = group_stats(cn, val, T, st, nb, bay)
        r = dict(names=cn, cmp={}, calib=cal_c, gap=gap_c, closure={})
        for i, s in enumerate(st):
            m = st[s]
            r["cmp"][s] = {}
            for j, (t, key) in enumerate((("CBF", "cbf"), ("ATT", "att"))):
                sp = L8.seed_paired(T[t][m], [p[key][m] for p in PC], [p[key][m] for p in PR], seed=100 * i + j)
                r["cmp"][s][t] = {mm: sp[mm] for mm in METS}
        for s in gap_c:
            r["closure"][s] = {x: E.closure(float(np.mean(gap_r[s][x])), float(np.mean(gap_c[s][x]))) for x in gap_c[s]}
        att_ok = all(r["cmp"]["all"]["ATT"][mm]["diff"][0] <= (r["cmp"]["all"]["ATT"][mm]["diff"][2] - r["cmp"]["all"]["ATT"][mm]["diff"][1]) / 2
                     for mm in ("RMSE", "MAE"))
        r["att_ok"] = bool(att_ok)
        r["cbf_rmse_mean"] = r["cmp"]["all"]["CBF"]["RMSE"]["cand"][0]
        res["cands"][cs] = r
        print(f"{cs}: CBF RMSE {r['cbf_rmse_mean']:.4f} (ref {r['cmp']['all']['CBF']['RMSE']['ref'][0]:.4f}), "
              f"diff {r['cmp']['all']['CBF']['RMSE']['diff']}, ATT ok {att_ok}", flush=True)
    ok = {c: r for c, r in res["cands"].items() if r["att_ok"]}
    res["best"] = min(ok, key=lambda c: ok[c]["cbf_rmse_mean"]) if ok else None
    (E.EXP / f"{a.out}.json").write_text(json.dumps(res, indent=1))
    (E.EXP / f"{a.out}.md").write_text(report(res), encoding="utf-8")
    print(report(res))


def f(x, nd):
    return f"{x:+.{nd}f}"


def report(res):
    ref = res["ref"]
    L = [f"# Multi-seed paired comparison on KIRA val (200,000 signals, PLD{res['k']}) vs {', '.join(ref)}", "",
         "Seeds paired by position. Diff = candidate − reference, mean over seed pairs; [bootstrap 95 % CI over signals] "
         "{t interval over seeds}. Gap to Bayes on the first 30,000 val signals (3-seed means); closure vs the reference. "
         "Calibration = SD of the standardised error (1 = calibrated). Decision: lowest 3-seed mean val CBF RMSE with ATT RMSE "
         "and MAE not worse than the reference beyond the bootstrap CI half-width.", ""]
    L += ["| Candidate | CBF RMSE (mean ± SD) | Δ CBF RMSE | Δ CBF MAE | Δ ATT RMSE | Δ ATT MAE | closure CBF RMSE / MAE | ATT ok |",
          "|---|---|---|---|---|---|---|---|"]
    r0 = next(iter(res["cands"].values()))["cmp"]["all"]
    L.append(f"| reference | {r0['CBF']['RMSE']['ref'][0]:.4f} ± {r0['CBF']['RMSE']['ref'][1]:.4f} | | | | | | |")
    for cs, r in res["cands"].items():
        c = r["cmp"]["all"]
        cells = []
        for t, mm, nd in (("CBF", "RMSE", 3), ("CBF", "MAE", 3), ("ATT", "RMSE", 4), ("ATT", "MAE", 4)):
            x = c[t][mm]
            cells.append(f"{f(x['diff'][0], nd)} [{f(x['diff'][1], nd)}, {f(x['diff'][2], nd)}] {{{f(x['diff_t'][0], nd)}, {f(x['diff_t'][1], nd)}}}")
        cl = r["closure"]["all"]
        L.append(f"| {cs} | {c['CBF']['RMSE']['cand'][0]:.4f} ± {c['CBF']['RMSE']['cand'][1]:.4f} | " + " | ".join(cells) +
                 f" | {100 * cl['CBF_RMSE']:+.0f} % / {100 * cl['CBF_MAE']:+.0f} % | {'yes' if r['att_ok'] else 'no'} |")
    L += ["", f"**Best (decision rule): {res['best']}**", ""]
    for cs, r in res["cands"].items():
        L += [f"## {cs}", "", "| Stratum | CBF RMSE | CBF MAE | CBF bias | CBF CCC | ATT RMSE | ATT MAE | ATT bias | ATT CCC |", "|---|---|---|---|---|---|---|---|---|"]
        for s, cc in r["cmp"].items():
            cells = []
            for t in TGT:
                for mm in METS:
                    x = cc[t][mm]
                    nd = 3 if t == "CBF" and mm in ("RMSE", "MAE", "Bias") else 4
                    cells.append(f"{x['cand'][0]:.{nd}f} ({f(x['diff'][0], nd)} [{f(x['diff'][1], nd)}, {f(x['diff'][2], nd)}])")
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L += ["", "Per-seed Δ (all): " + "; ".join(f"{t} {mm} " + ", ".join(f(v, 4) for v in r["cmp"]["all"][t][mm]["per_seed"])
                                                 for t in TGT for mm in ("RMSE", "MAE")), "",
              "| SNR bin | gap CBF RMSE (ref → cand) | closure | gap CBF MAE | closure | gap ATT RMSE | closure | calib SD z CBF (ref → cand) | calib SD z ATT |",
              "|---|---|---|---|---|---|---|---|---|"]
        for s in r["gap"]:
            gr, gc, cl = res["ref_gap"][s], r["gap"][s], r["closure"][s]
            cr = [np.mean([c[s][t] for c in res["ref_calib"]]) for t in TGT]
            cc_ = [np.mean([c[s][t] for c in r["calib"]]) for t in TGT]
            L.append(f"| {s} | {np.mean(gr['CBF_RMSE']):+.3f} → {np.mean(gc['CBF_RMSE']):+.3f} | {100 * cl['CBF_RMSE']:+.0f} % | "
                     f"{np.mean(gr['CBF_MAE']):+.3f} → {np.mean(gc['CBF_MAE']):+.3f} | {100 * cl['CBF_MAE']:+.0f} % | "
                     f"{np.mean(gr['ATT_RMSE']):+.4f} → {np.mean(gc['ATT_RMSE']):+.4f} | {100 * cl['ATT_RMSE']:+.0f} % | "
                     f"{cr[0]:.3f} → {cc_[0]:.3f} | {cr[1]:.3f} → {cc_[1]:.3f} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
