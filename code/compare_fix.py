"""kira3_fix (re-synthesis restricted to acquired PLDs + dense PLDs >= first acquired PLD) vs kira3_final, on the same
patches: metrics with 95 % bootstrap CIs and paired differences (fix - final). Reads results/eval/<set>_stats.npz (final)
and results/kira3_fix/eval/<set>_stats.npz (fix; "KIRA-3" there is kira3_fix). Writes results/kira3_fix/fix_vs_final.md.
Usage: python compare_fix.py test_main test_unseen"""
import envguard  # noqa: F401  (must be first)

import sys

import numpy as np

import metrics as MX

RES = envguard.KIRA_ROOT / "results"
STRATA = (("all", "Overall"), ("gm", "Grey matter"), ("wm", "White matter"), ("bandA", "ATT band A (< 1.525 s)"),
          ("bandB", "ATT band B (1.525-2.525 s)"), ("bandC", "ATT band C (> 2.525 s)"))


def load(p):
    z = np.load(p)
    return {str(n): z[f"stats_{n}"] for n in z["names"]}, [str(s) for s in z["strata"]]


def fmt(t, d):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def main() -> None:
    L = ["# kira3_fix vs kira3_final (same patches)", "",
         "kira3_fix: identical kira3_final schedule and seeds; re-synthesis loss only at the acquired PLDs plus dense PLDs",
         ">= 1.525 s (9 PLDs instead of 12). 95 % bootstrap CIs over patches; paired differences = fix - final",
         "(negative dMAE/dRMSE or positive dCCC = fix better).", ""]
    for s in sys.argv[1:] or ["test_main", "test_unseen"]:
        pf, pn = RES / "eval" / f"{s}_stats.npz", RES / "kira3_fix" / "eval" / f"{s}_stats.npz"
        if not (pf.exists() and pn.exists()):
            L += [f"## {s}: missing", ""]
            continue
        fin, st = load(pf)
        fix, st2 = load(pn)
        assert st == st2
        a, b = fix["KIRA-3"], fin["KIRA-3"]
        idx = MX.boot_idx(a.shape[1])
        L += [f"## {s} — {a.shape[1]} patches", ""]
        for key, title in STRATA:
            si = st.index(key)
            L += [f"### {title}", "", "| Target | kira3_fix MAE | kira3_final MAE | fix RMSE | final RMSE | fix CCC | final CCC | "
                  "dMAE | dRMSE | dCCC |", "|---|---|---|---|---|---|---|---|---|---|"]
            for t, ti, d in (("CBF", 0, 2), ("ATT (s)", 1, 3)):
                ra, rb = MX.pooled_ci(a[ti, :, si], idx), MX.pooled_ci(b[ti, :, si], idx)
                dd = MX.paired_diff_ci(a[ti, :, si], b[ti, :, si], idx)
                L.append(f"| {t} | {fmt(ra['mae'], d)} | {fmt(rb['mae'], d)} | {fmt(ra['rmse'], d)} | {fmt(rb['rmse'], d)} | "
                         f"{fmt(ra['ccc'], 3)} | {fmt(rb['ccc'], 3)} | {fmt(dd['mae'], d + 1)} | {fmt(dd['rmse'], d + 1)} | "
                         f"{fmt(dd['ccc'], 4)} |")
            L.append("")
    out = RES / "kira3_fix"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fix_vs_final.md").write_text("\n".join(L), encoding="utf-8")
    print("written", out / "fix_vs_final.md")


if __name__ == "__main__":
    main()
