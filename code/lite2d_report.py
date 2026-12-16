"""KIRA-Lite-2D report: results/lite2d_3/tables.md and results/LITE2D_SUMMARY.md / .json (docs/KIRA-Lite-2D_Prompt.md section 7).
Reads results/lite2d_3/eval/{test_main_stats.npz, test_snr_slab_stats.npz, eval.json} (eval_lite2d.py), the saved
comparators results/eval/test_main_stats.npz (kira3_final 'KIRA-3', kira6_final 'KIRA-6', 'KIRA-6-2D', 'NLLS-3'),
results/lite2d_3/bench/*.json (bench_lite2d.py) and logs/lite2d_3.log, logs/kira3_fix.log (epoch times).
Usage: python code/lite2d_report.py"""
import envguard  # noqa: F401  (must be first)

import json
import re

import numpy as np

import config
import metrics as MX
import model as M
import model_lite2d as LK

ROOT = envguard.KIRA_ROOT
RES = ROOT / "results"
OUT = RES / "lite2d_3"
STRATA = (("all", "Overall"), ("gm", "Grey matter"), ("wm", "White matter"), ("bandA", "ATT band A (< 1.525 s)"),
          ("bandB", "ATT band B (1.525–2.525 s)"), ("bandC", "ATT band C (> 2.525 s)"))
MARGIN = dict(cbf_rmse=0.22, att_rmse=0.007, params=40_000, epoch_ratio=0.60)
K3_EPOCH_MIN = 22.6


def load(p):
    z = np.load(p)
    return {str(n): z[f"stats_{n}"] for n in z["names"]}, [str(s) for s in z["strata"]]


def fmt(t, d):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def epoch_times(log):
    """EPOCH lines of a train.py log -> list of (epoch, time_s, train_time_s, val_loss)."""
    out = []
    p = ROOT / "logs" / log
    if not p.exists():
        return out
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if " EPOCH " in ln:
            g = dict(re.findall(r"(\w+)=([^\s]+)", ln))
            out.append((int(g["epoch"]), float(g["time_s"]), float(g.get("train_time_s", g["time_s"])), float(g.get("val_loss", "nan"))))
    return out


def main():
    ev = json.loads((OUT / "eval" / "eval.json").read_text())
    S, st = load(OUT / "eval" / "test_main_stats.npz")
    F, st2 = load(RES / "eval" / "test_main_stats.npz")
    assert st == st2
    rows = {"LK2D (lite2d_3)": S["LK2D"], "kira3_fix": S["kira3_fix"], "kira3_final": F["KIRA-3"], "NLLS-3": F["NLLS-3"],
            "KIRA-S3 (signal)": S["KIRA-S3"]}
    for fam in ("E78", "L0"):
        for i in (1, 2, 3):
            rows[f"{fam} s{i} (signal)"] = S[f"{fam}_s{i}"]
    rows["KIRA-6 (6 PLDs, kira6_final)"] = F["KIRA-6"]
    rows["KIRA-6-2D (6 PLDs)"] = F["KIRA-6-2D"]
    P = S["LK2D"].shape[1]
    idx = MX.boot_idx(P)
    summ = dict(strata={}, paired_vs_kira3_fix={}, params={}, timing=ev["timing"], calibration=ev["calibration"],
                kira3_fix_check=ev["kira3_fix_check"])
    L = ["# KIRA-Lite-2D (lite2d_3): test_main tables", "",
         f"test_main, {P} patches; pooled over brain voxels with GM or WM fraction ≥ 0.5 (evaluate.strata); 95 % bootstrap CIs",
         "over patches (2,000 resamples, metrics.boot_idx seed 0). Signal models: every brain voxel, dM/M0 = ybar / voxel M0,",
         "same strata. E78 / L0: three seeds each (mean of the three in the last rows).", ""]
    for key, title in STRATA:
        si = st.index(key)
        L += [f"## {title}", "", "| Method | CBF MAE | CBF RMSE | CBF CCC | ATT MAE (s) | ATT RMSE (s) | ATT CCC | voxels |",
              "|---|---|---|---|---|---|---|---|"]
        summ["strata"][key] = {}
        for nm, a in rows.items():
            rc, ra = MX.pooled_ci(a[0, :, si], idx), MX.pooled_ci(a[1, :, si], idx)
            summ["strata"][key][nm] = dict(CBF=rc, ATT=ra)
            L.append(f"| {nm} | {fmt(rc['mae'], 2)} | {fmt(rc['rmse'], 2)} | {fmt(rc['ccc'], 3)} | {fmt(ra['mae'], 3)} | "
                     f"{fmt(ra['rmse'], 3)} | {fmt(ra['ccc'], 3)} | {rc['n_voxels']:,} |")
        for fam in ("E78", "L0"):
            v = [summ["strata"][key][f"{fam} s{i} (signal)"] for i in (1, 2, 3)]
            mc = {m: (np.mean([x["CBF"][m][0] for x in v]), np.std([x["CBF"][m][0] for x in v], ddof=1)) for m in ("mae", "rmse", "ccc")}
            ma = {m: (np.mean([x["ATT"][m][0] for x in v]), np.std([x["ATT"][m][0] for x in v], ddof=1)) for m in ("mae", "rmse", "ccc")}
            summ["strata"][key][f"{fam} 3-seed mean (signal)"] = dict(CBF=mc, ATT=ma)
            L.append(f"| {fam} 3-seed mean ± SD (signal) | {mc['mae'][0]:.2f} ± {mc['mae'][1]:.2f} | {mc['rmse'][0]:.2f} ± {mc['rmse'][1]:.2f} | "
                     f"{mc['ccc'][0]:.3f} | {ma['mae'][0]:.3f} ± {ma['mae'][1]:.3f} | {ma['rmse'][0]:.3f} ± {ma['rmse'][1]:.3f} | {ma['ccc'][0]:.3f} | |")
        L.append("")
    L += ["## Paired differences LK2D − kira3_fix (same patches; negative ΔMAE / ΔRMSE or positive ΔCCC = LK2D better)", "",
          "| Stratum | Target | ΔMAE | ΔRMSE | ΔCCC |", "|---|---|---|---|---|"]
    for key, title in STRATA:
        si = st.index(key)
        summ["paired_vs_kira3_fix"][key] = {}
        for t, ti, d in (("CBF", 0, 2), ("ATT (s)", 1, 3)):
            dd = MX.paired_diff_ci(S["LK2D"][ti, :, si], S["kira3_fix"][ti, :, si], idx)
            summ["paired_vs_kira3_fix"][key][t.split()[0]] = dd
            L.append(f"| {title} | {t} | {fmt(dd['mae'], d + 1)} | {fmt(dd['rmse'], d + 1)} | {fmt(dd['ccc'], 4)} |")
    L.append("")
    # test_snr_slab
    z = np.load(OUT / "eval" / "test_snr_slab_stats.npz")
    lv = sorted({k.split("|")[0] for k in z.files}, key=lambda s: (s != "noise-free", float(s) if s[0].isdigit() else 0))
    L += ["## test_snr_slab (30 patches per level; all = GM or WM ≥ 0.5)", "",
          "| Level | LK2D CBF RMSE | kira3_fix CBF RMSE | ΔRMSE CBF | LK2D ATT RMSE | kira3_fix ATT RMSE | ΔRMSE ATT |", "|---|---|---|---|---|---|---|"]
    summ["test_snr_slab"] = {}
    for lvl in lv:
        a, b = z[f"{lvl}|LK2D"], z[f"{lvl}|kira3_fix"]
        ix = MX.boot_idx(a.shape[1])
        r = {}
        for tg, ti in (("CBF", 0), ("ATT", 1)):
            r[tg] = dict(LK2D=MX.pooled_ci(a[ti, :, 0], ix), kira3_fix=MX.pooled_ci(b[ti, :, 0], ix), diff=MX.paired_diff_ci(a[ti, :, 0], b[ti, :, 0], ix))
        summ["test_snr_slab"][lvl] = r
        L.append(f"| {lvl} | {fmt(r['CBF']['LK2D']['rmse'], 2)} | {fmt(r['CBF']['kira3_fix']['rmse'], 2)} | {fmt(r['CBF']['diff']['rmse'], 3)} | "
                 f"{fmt(r['ATT']['LK2D']['rmse'], 3)} | {fmt(r['ATT']['kira3_fix']['rmse'], 3)} | {fmt(r['ATT']['diff']['rmse'], 4)} |")
    L.append("")
    # parameters
    lk = LK.param_report(LK.KiraLite2D(config.load(str(ROOT / "configs" / "lite2d_3.yaml"))))
    k3 = M.param_report(M.KiraNet(config.load(str(ROOT / "configs" / "kira3_fix.yaml"))))
    k62 = M.param_report(M.KiraNet(config.load(str(ROOT / "configs" / "kira6_2d.yaml"))))
    summ["params"] = dict(LK2D=lk, kira3_fix=k3, kira6_2d=k62)
    L += ["## Parameters per block", "", "| Block | LK2D | kira3_fix | kira6_2d |", "|---|---|---|---|"]
    for b in ("M1", "FiLM", "M3", "M4", "M5", "M6", "total"):
        L.append(f"| {b} | {lk[b]:,} | {k3[b]:,} | {k62[b]:,} |")
    L.append("")
    # training time
    e_lk, e_k3 = epoch_times("lite2d_3.log"), epoch_times("kira3_fix.log")
    m_lk = float(np.mean([e[1] for e in e_lk])) / 60 if e_lk else float("nan")
    m_k3 = float(np.mean([e[1] for e in e_k3])) / 60 if e_k3 else float("nan")
    best = min(e_lk, key=lambda e: e[3])[0] if e_lk else None
    summ["training"] = dict(lite2d_3=dict(epochs=len(e_lk), best_epoch_by_val_loss=best, min_per_epoch=m_lk, wall_min=sum(e[1] for e in e_lk) / 60,
                                          epoch_times_s=[e[1] for e in e_lk]),
                            kira3_fix=dict(epochs=len(e_k3), min_per_epoch_logged=m_k3, reference_min_per_epoch=K3_EPOCH_MIN))
    # pass / fail
    pa = summ["paired_vs_kira3_fix"]["all"]
    c1 = pa["CBF"]["rmse"][2] <= MARGIN["cbf_rmse"]
    c2 = pa["ATT"]["rmse"][2] <= MARGIN["att_rmse"]
    c3 = lk["total"] <= MARGIN["params"]
    c4 = m_lk <= MARGIN["epoch_ratio"] * K3_EPOCH_MIN
    summ["decision"] = dict(cbf_rmse_upper_ci=pa["CBF"]["rmse"][2], cbf_ok=bool(c1), att_rmse_upper_ci=pa["ATT"]["rmse"][2], att_ok=bool(c2),
                            params=lk["total"], params_ok=bool(c3), min_per_epoch=m_lk, epoch_ratio=m_lk / K3_EPOCH_MIN, epoch_ok=bool(c4),
                            passes=bool(c1 and c2 and c3 and c4), margins=MARGIN)
    d = summ["decision"]
    L += ["## Decision (rule in README.md, written before training)", "",
          f"1. CBF RMSE paired upper CI {d['cbf_rmse_upper_ci']:+.3f} ≤ +0.22: **{c1}**",
          f"2. ATT RMSE paired upper CI {d['att_rmse_upper_ci']:+.4f} ≤ +0.007: **{c2}**",
          f"3. inference parameters {lk['total']:,} ≤ 40,000: **{c3}**",
          f"4. training min / epoch {m_lk:.2f} = {d['epoch_ratio']:.0%} of kira3_fix's 22.6 (≤ 60 %): **{c4}**",
          "", f"**LK2D {'PASSES' if d['passes'] else 'FAILS'}.**", ""]
    (OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (RES / "LITE2D_SUMMARY.json").write_text(json.dumps(summ, indent=1, default=float))
    print("\n".join(L[-8:]))


if __name__ == "__main__":
    main()
