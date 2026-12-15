"""KIRA-6 vs KIRA-3 (and NLLS-6 / NLLS-3) on unseen sets: MAE, RMSE, Lin's CCC for CBF and ATT.

Reads results/eval/<set>_stats.npz from evaluate.py; writes results/unseen_comparison.md and .json.
Usage: python compare_unseen.py test_unseen test_shift
"""
import envguard  # noqa: F401  (must be first)

import json
import sys

import numpy as np

import metrics as MX
import report_tables as RT

DESC = {"test_unseen": "fresh held-out brains (seed 9005), same distribution as test_main, SNR cycled {3,5,10,15,20,30}",
        "test_shift": "distribution-shifted brains (seed 9003): bolus dispersion θ up to 0.5 s, macrovascular aBV up to 3 %, "
                      "SNR 2-30; the models were trained without these effects"}
STRATA = (("all", "Overall"), ("gm", "Grey matter"), ("wm", "White matter"), ("bandA", "ATT band A (< 1.525 s)"),
          ("bandB", "ATT band B (1.525-2.525 s)"), ("bandC", "ATT band C (> 2.525 s)"))
KEEP = ["KIRA-6", "KIRA-6-2D", "KIRA-3", "NLLS-6", "NLLS-3"]


def main() -> None:
    lines = ["# KIRA-6 vs KIRA-3 on unseen data", "",
             "None of these patches were used for training, early stopping, model selection or calibration. "
             "Metrics pooled over brain voxels with GM or WM fraction >= 0.5; 95 % bootstrap CIs over patches (2,000 resamples). "
             "Paired differences are KIRA-3 minus KIRA-6 on the same patches (positive dMAE/dRMSE or negative dCCC = KIRA-3 worse).", ""]
    out = {}
    for s in sys.argv[1:] or ["test_unseen", "test_shift"]:
        if not (RT.EV / f"{s}_stats.npz").exists():
            lines += [f"## {s}: not evaluated", ""]
            continue
        D = RT.load(s)
        D["names"] = [n for n in KEEP if n in D["stats"]]
        idx = MX.boot_idx(len(D["snr"]))
        lines += [f"## {s} — {len(D['snr'])} patches", "", DESC.get(s, ""), ""]
        out[s] = {}
        for st, title in STRATA:
            if st not in D["strata"]:
                continue
            res = RT.table(D, st, idx)
            out[s][st] = res
            lines += RT.md_block(res, title)
            si = D["strata"].index(st)
            for a, key in (("KIRA-3", "diff"), ("KIRA-6-2D", "diff2d")):   # paired differences against KIRA-6
                if a in D["stats"] and "KIRA-6" in D["stats"]:
                    lines += [f"| {a} − KIRA-6 | dMAE | dRMSE | dCCC |", "|---|---|---|---|"]
                    for t, ti in RT.TGT.items():
                        r = MX.paired_diff_ci(D["stats"][a][ti, :, si], D["stats"]["KIRA-6"][ti, :, si], idx)
                        out[s][f"{st}|{key}|{t}"] = r
                        lines.append(f"| {t.upper()} | {RT.fmt(r['mae'])} | {RT.fmt(r['rmse'])} | {RT.fmt(r['ccc'])} |")
                    lines.append("")
    (RT.RES / "unseen_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    (RT.RES / "unseen_comparison.json").write_text(json.dumps(out, indent=1, default=float))
    print("written", RT.RES / "unseen_comparison.md")


if __name__ == "__main__":
    main()
