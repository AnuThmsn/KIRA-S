"""Stage-B validation screen (CBF-gap job): candidates vs the reference on the whole KIRA val set (200,000 signals,
N = 4, SNR log-U 2-60), paired 95 % block-bootstrap CIs, plus the gap to the Bayes optimum on the first 30,000 val
signals (E70_diag/bayes_val_pld{k}.npz) and its closure vs the reference.

Keep rule (pre-registered before any Stage-B result; the brief's Stage-1 rule on KIRA's strata):
  keep if (a) at least one of CBF/ATT MAE/RMSE in {all, snr2-5, snr5-10} drops by more than its CI half-width, and
          (b) no CBF/ATT MAE/RMSE in {all, snr2-5, snr5-10, snr10-20, snr20-40, snr40-60} is worse by > 2 %.
Usage: python experiments/e7code/e7_screen.py REF CAND [CAND ...] [--out STAGE_B_val_screen]
Val predictions are cached as <exp>/val_preds.npz (inputs as the test evaluation: eval_med_floor, sigma_pool)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7lib as E  # noqa: E402,I001

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

import sig_common as sc  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DROP = ["all", "snr2-5", "snr5-10"]
WORSE = ["all", "snr2-5", "snr5-10", "snr10-20", "snr20-40", "snr40-60"]
MET = [("CBF", "MAE"), ("CBF", "RMSE"), ("ATT", "MAE"), ("ATT", "RMSE")]


def val_preds(d: Path, val) -> dict:
    p = d / "val_preds.npz"
    if p.exists():
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    if not E.finished(d):
        raise SystemExit(f"{d.name}: not finished")
    f, _, _ = E.predictor(d)
    c, a = f(val)
    np.savez(p, cbf=c, att=a)
    return dict(cbf=c, att=a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cands", nargs="+")
    ap.add_argument("--out", default="STAGE_B_val_screen")
    a = ap.parse_args()
    val = sc.load_signal_set("val")
    tc, ta, snr = (val[x].double().cpu().numpy() for x in ("cbf", "att", "snr"))
    st = E.strata(tc, ta, snr)
    T = dict(CBF=tc, ATT=ta)
    rd = (E.EXP / a.ref).resolve()
    k = E.load_cfg(rd)["k"]
    with np.load(E.DIAG / f"bayes_val_pld{k}.npz") as z:
        nb = int(z["n"])
        bay = dict(CBF=(z["mc"].astype(np.float64), z["dc"].astype(np.float64)), ATT=(z["ma"].astype(np.float64), z["da"].astype(np.float64)))
    pr = val_preds(rd, val)
    R = dict(CBF=pr["cbf"], ATT=pr["att"])
    res = dict(ref=a.ref, k=k, rule=dict(drop=DROP, worse=WORSE, worse_rel=0.02), ref_values={}, ref_gap={}, cands={})
    for sn in WORSE:
        m = st[sn]
        res["ref_values"][sn] = {f"{t}_{mm}": E.metrics(T[t][m], R[t][m])[mm] for t, mm in MET}
    for sn in WORSE:
        m = st[sn][:nb]
        res["ref_gap"][sn] = {f"{t}_{mm}": E.metrics(T[t][:nb][m], R[t][:nb][m])[mm] - E.metrics(T[t][:nb][m], bay[t][0 if mm == "RMSE" else 1][m])[mm]
                              for t, mm in MET}
    for cn in a.cands:
        cd = (E.EXP / cn).resolve()
        pc = val_preds(cd, val)
        C = dict(CBF=pc["cbf"], ATT=pc["att"])
        r = dict(diff={}, gap={}, closure={})
        drop, worse = [], []
        for sn in WORSE:
            m = st[sn]
            r["diff"][sn] = {}
            for t, mm in MET:
                dci = E.paired(T[t][m], C[t][m], R[t][m], seed=10 * WORSE.index(sn) + MET.index((t, mm)))[mm]
                r["diff"][sn][f"{t}_{mm}"] = dci
                hw = (dci[2] - dci[1]) / 2
                if sn in DROP and -dci[0] > hw:
                    drop.append(f"{t} {mm} {sn}")
                if dci[0] / res["ref_values"][sn][f"{t}_{mm}"] > 0.02:
                    worse.append(f"{t} {mm} {sn} ({100 * dci[0] / res['ref_values'][sn][f'{t}_{mm}']:+.1f} %)")
            mb = st[sn][:nb]
            r["gap"][sn] = {f"{t}_{mm}": E.metrics(T[t][:nb][mb], C[t][:nb][mb])[mm] - E.metrics(T[t][:nb][mb], bay[t][0 if mm == "RMSE" else 1][mb])[mm]
                            for t, mm in MET}
            r["closure"][sn] = {x: E.closure(res["ref_gap"][sn][x], r["gap"][sn][x]) for x in r["gap"][sn]}
        r.update(drops=drop, worse=worse, keep=bool(drop) and not worse)
        res["cands"][cn] = r
        print(f"{cn}: keep={r['keep']} drops={drop} worse={worse}", flush=True)
    (E.EXP / f"{a.out}.json").write_text(json.dumps(res, indent=1))
    (E.EXP / f"{a.out}.md").write_text(report(res), encoding="utf-8")
    print(report(res))


def report(res):
    L = [f"# Stage-B validation screen vs {res['ref']} (KIRA val, 200,000 signals, PLD{res['k']}; paired 95 % block-bootstrap CIs)", "",
         "Keep rule (pre-registered): at least one CBF/ATT MAE/RMSE in {all, SNR 2–5, 5–10} drops by more than its CI half-width, "
         "and no CBF/ATT MAE/RMSE in {all and the five SNR bins} is worse by > 2 %. Gap to Bayes on the first 30,000 val signals "
         "(RMSE vs posterior mean, MAE vs posterior median); closure = (gap_ref − gap) / gap_ref.", "",
         "Reference values (all / 2–5 / 5–10): " + "; ".join(f"{x} " + " / ".join(f"{res['ref_values'][s][x]:.4f}" for s in DROP)
                                                       for x in ("CBF_RMSE", "CBF_MAE", "ATT_RMSE", "ATT_MAE")), ""]
    L += ["| Candidate | Keep | CBF RMSE all | CBF MAE all | CBF RMSE 2–5 | CBF MAE 2–5 | CBF RMSE 5–10 | ATT RMSE all | ATT MAE all | closure CBF RMSE / MAE (all) | closure ATT RMSE / MAE (all) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cn, r in res["cands"].items():
        dd = r["diff"]
        c = r["closure"]["all"]
        L.append(f"| {cn} | {'**yes**' if r['keep'] else 'no'} | {E.fmt_ci(dd['all']['CBF_RMSE'], 3, True)} | {E.fmt_ci(dd['all']['CBF_MAE'], 3, True)} | "
                 f"{E.fmt_ci(dd['snr2-5']['CBF_RMSE'], 3, True)} | {E.fmt_ci(dd['snr2-5']['CBF_MAE'], 3, True)} | {E.fmt_ci(dd['snr5-10']['CBF_RMSE'], 3, True)} | "
                 f"{E.fmt_ci(dd['all']['ATT_RMSE'], 4, True)} | {E.fmt_ci(dd['all']['ATT_MAE'], 4, True)} | "
                 f"{100 * c['CBF_RMSE']:+.0f} % / {100 * c['CBF_MAE']:+.0f} % | {100 * c['ATT_RMSE']:+.0f} % / {100 * c['ATT_MAE']:+.0f} % |")
    L += ["", "## Reasons", ""]
    for cn, r in res["cands"].items():
        L.append(f"- {cn}: drops {r['drops'] or 'none'}; worse > 2 %: {r['worse'] or 'none'}")
    L += ["", "## All strata (difference vs reference; gap to Bayes in brackets)", ""]
    for cn, r in res["cands"].items():
        L += [f"### {cn}", "", "| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |", "|---|---|---|---|---|"]
        for sn in WORSE:
            L.append(f"| {sn} | " + " | ".join(f"{E.fmt_ci(r['diff'][sn][x], 4, True)} ({r['gap'][sn][x]:+.4f})"
                                               for x in ("CBF_RMSE", "CBF_MAE", "ATT_RMSE", "ATT_MAE")) + " |")
        L.append("")
    L += ["Reference gap to Bayes (val 30k): " + "; ".join(f"{sn} CBF RMSE {res['ref_gap'][sn]['CBF_RMSE']:+.3f}, MAE {res['ref_gap'][sn]['CBF_MAE']:+.3f}"
                                                         for sn in WORSE), ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
