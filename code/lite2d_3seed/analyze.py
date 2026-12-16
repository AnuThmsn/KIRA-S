"""3-seed analysis of lite2d_3 (results/lite2d_3seed/README.md). Reads the three runs' test evaluations
(results/{lite2d_3, lite2d_3_s2, lite2d_3_s3}/eval), the Bench-H subset stats (lite2d_3: results/bench_h/eval/lk2d.npz;
seeds 2 / 3: results/lite2d_3seed/bench_h/; DNN-H / NLLS-3 / Bayes: results/bench_h/eval, not recomputed) and the real-data
seed maps (results/realdata/seg2/<sub>/lk2d{,_s2,_s3}_*.nii.gz).
Statistics: per-seed pooled metrics (metrics.from_suff), mean ± SD over seeds; paired seed-mean − reference with one patch
bootstrap (metrics.boot_idx(P, 2000, seed 0)) shared by every model (e8lib.seed_paired style; reference has one run).
Output: results/LITE2D_3SEED_SUMMARY.md / .json, results/lite2d_3seed/tables.md.
Usage: python code/lite2d_3seed/analyze.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench_h"))
import bh_common as H  # noqa: E402,I001

import json  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

import metrics as MX  # noqa: E402

ROOT = H.ROOT
RUNS = ("lite2d_3", "lite2d_3_s2", "lite2d_3_s3")
SEEDS = (1234, 4321, 5678)
TG = ("CBF", "ATT")
MET = ("rmse", "mae", "ccc", "bias")
LEVELS = H.LEVELS
MARGIN = dict(cbf_rmse=0.22, att_rmse=0.007, params=40_000, epoch_ratio=0.60)
K3_EPOCH_MIN = 22.6
OUTD = ROOT / "results" / "lite2d_3seed"


def met_of(pp):
    """pp [..., P, 9] -> metrics dict of pooled stats over P."""
    return MX.from_suff(pp.sum(-2))


def seed_paired(cands, ref, idx, ref_med=None):
    """cands: list of [P, 9] (one per seed); ref [P, 9]. -> metric -> dict(cand=[mean, sd], per_seed, ref, diff=[pt, lo, hi])."""
    out = {}
    pts = [met_of(c) for c in cands]
    pr = met_of(ref)
    bc = [MX.from_suff(c[idx].sum(1)) for c in cands]
    br = MX.from_suff(ref[idx].sum(1))
    if ref_med is not None:
        prm, brm = met_of(ref_med), MX.from_suff(ref_med[idx].sum(1))
    for k in MET:
        v = np.array([p[k] for p in pts], dtype=float)
        r_pt, r_b = (prm[k], brm[k]) if (ref_med is not None and k == "mae") else (pr[k], br[k])
        if k == "bias":
            v, r_pt = np.abs(v), abs(r_pt)
            d_b = np.mean([np.abs(b[k]) for b in bc], 0) - np.abs(r_b)
        else:
            d_b = np.mean([b[k] for b in bc], 0) - r_b
        d_b = d_b[np.isfinite(d_b)]
        out[k] = dict(cand=[float(v.mean()), float(v.std(ddof=1))], per_seed=v.tolist(), ref=float(r_pt),
                      diff=[float(v.mean() - r_pt), *np.percentile(d_b, [2.5, 97.5]).tolist()])
    return out


def verdict(d, rv, higher_better=False):
    pt, lo, hi = d
    if higher_better:
        pt, lo, hi = -pt, -hi, -lo
    small = (-0.05 * rv < lo) and (hi < 0.05 * rv)
    if hi < 0:
        return "LK2D better" + (" (< 5 %)" if small else "")
    if lo > 0:
        return "LK2D worse" + (" (< 5 %)" if small else "")
    return "equivalent" if small else "inconclusive"


def epoch_minutes(run):
    ts = [float(m.group(1)) for m in re.finditer(r"EPOCH epoch=\d+ .*? time_s=([0-9.]+)", (ROOT / "logs" / f"{run}.log").read_text())]
    return float(np.mean(ts)) / 60.0, len(ts)


def test_main():
    zs = [np.load(ROOT / "results" / r / "eval" / "test_main_stats.npz") for r in RUNS]
    strata = [str(s) for s in zs[0]["strata"]]
    k3 = zs[0]["stats_kira3_fix"]
    for z in zs[1:]:                                    # kira3_fix recomputed in every eval: pooled metrics must agree (fp16 GPU noise only)
        a, b = MX.from_suff(z["stats_kira3_fix"].sum(1)), MX.from_suff(k3.sum(1))
        for k in ("rmse", "mae"):
            ok = np.isfinite(b[k])
            assert np.all(np.abs(a[k][ok] / b[k][ok] - 1) < 1e-4), "kira3_fix differs between evaluations"
    P = k3.shape[1]
    idx = MX.boot_idx(P)
    out = {}
    for si, s in enumerate(strata):
        out[s] = {}
        for ti, tg in enumerate(TG):
            cands = [z["stats_LK2D"][ti, :, si] for z in zs]
            ref = k3[ti, :, si]
            if ref[:, 0].sum() == 0:
                continue
            out[s][tg] = seed_paired(cands, ref, idx)
    return out


def snr_slab():
    zs = [np.load(ROOT / "results" / r / "eval" / "test_snr_slab_stats.npz") for r in RUNS]
    out = {}
    for lv in LEVELS:
        k3 = zs[0][f"{lv}|kira3_fix"]
        idx = MX.boot_idx(k3.shape[1])
        out[lv] = {tg: seed_paired([z[f"{lv}|LK2D"][ti, :, 0] for z in zs], k3[ti, :, 0], idx) for ti, tg in enumerate(TG)}
    return out


def bench_h():
    lk = [np.load(H.EVAL / "lk2d.npz")] + [np.load(OUTD / "bench_h" / f"{r}.npz") for r in RUNS[1:]]
    refs = {m: np.load(H.EVAL / f"{m}.npz") for m in ("dnnh", "nlls3", "bayes")}
    out = {}
    for s in ["main"] + [f"slab{lv}" for lv in LEVELS]:
        P = lk[0][f"{s}_sub"].shape[1]
        idx = MX.boot_idx(P)
        out[s] = {}
        for R, z in refs.items():
            out[s][R] = {}
            for ti, tg in enumerate(TG):
                med = z[f"{s}_sub_med"][ti, :, 0] if R == "bayes" else None
                sp = seed_paired([a[f"{s}_sub"][ti, :, 0] for a in lk], z[f"{s}_sub"][ti, :, 0], idx, ref_med=med)
                for k in ("rmse", "mae"):
                    sp[k]["verdict"] = verdict(sp[k]["diff"], sp[k]["ref"])
                sp["ccc"]["verdict_not_ruled"] = verdict(sp["ccc"]["diff"], sp["ccc"]["ref"], higher_better=True)
                out[s][R][tg] = sp
    return out


def calib_timing():
    ev = [json.loads((ROOT / "results" / r / "eval" / "eval.json").read_text()) for r in RUNS]
    cal = {}
    for tg in TG:
        for k in ("mean_z", "sd_z", "cover90"):
            v = np.array([e["calibration"]["LK2D"][tg][k] for e in ev])
            cal[f"{tg} {k}"] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), per_seed=v.tolist(), kira3_fix=ev[0]["calibration"]["kira3_fix"][tg][k])
    tim = {}
    for k in ("s_per_volume", "s_per_1M_voxels", "peak_vram_gb"):
        v = np.array([e["timing"]["LK2D"][k] for e in ev])
        tim[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), per_seed=v.tolist(), kira3_fix=ev[0]["timing"]["kira3_fix"][k])
    ep = {r: epoch_minutes(r) for r in RUNS}
    return cal, tim, ep, ev[0]["timing"]["LK2D"]["params"]


def realdata():
    sys.path.insert(0, str(ROOT / "code" / "realdata" / "seg2"))
    import s2common as S
    import analysis as A
    R = S.R
    out = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        sig = json.loads((R.OUT / sid / "run.json").read_text())["sigma"]
        s25 = sig[str(R.HELD_OUT)]
        pv = S.load_pv(S.OUT2 / sid / "pv.nii.gz")
        br = sub["brain"]
        g, w = br & (pv[0] > 0.7), br & (pv[1] > 0.7)
        per, C, Aa = {}, [], []
        for tag in ("lk2d", "lk2d_s2", "lk2d_s3"):
            c, a = A.ld(S.OUT2 / sid / f"{tag}_cbf.nii.gz"), A.ld(S.OUT2 / sid / f"{tag}_att.nii.gz")
            C.append(c[br])
            Aa.append(a[br])
            t = A.tissue(c, a, g, w, br)
            per[tag] = dict(GM_cbf=t["GM"]["cbf_mean"], WM_cbf=t["WM"]["cbf_mean"], GM_att=t["GM"]["att_mean"], WM_att=t["WM"]["att_mean"],
                            ratio=t["gm_wm_cbf_ratio"], heldout_brain=A.heldout(c, a, sub, br, s25)["rmse_over_sigma"])
        sd = {k: float(np.std([per[t][k] for t in per], ddof=1)) for k in per["lk2d"]}
        mean = {k: float(np.mean([per[t][k] for t in per])) for k in per["lk2d"]}
        vC, vA = np.std(np.stack(C), 0, ddof=1), np.std(np.stack(Aa), 0, ddof=1)
        out[sid] = dict(per_seed=per, mean=mean, sd=sd, voxel_sd_median=dict(CBF=float(np.median(vC)), ATT=float(np.median(vA))),
                        voxel_sd_p90=dict(CBF=float(np.percentile(vC, 90)), ATT=float(np.percentile(vA, 90))))
    return out


def f(t, d=2):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def ms(x, d=2):
    return f"{x[0]:.{d}f} ± {x[1]:.{d}f}"


def main():
    tm, sl, bh = test_main(), snr_slab(), bench_h()
    cal, tim, ep, params = calib_timing()
    rd = realdata()
    pa = tm["all"]
    c1 = pa["CBF"]["rmse"]["diff"][2] <= MARGIN["cbf_rmse"]
    c2 = pa["ATT"]["rmse"]["diff"][2] <= MARGIN["att_rmse"]
    m_ep = float(np.mean([ep[r][0] for r in RUNS]))
    dec = dict(cbf_rmse_upper_ci=pa["CBF"]["rmse"]["diff"][2], cbf_ok=bool(c1), att_rmse_upper_ci=pa["ATT"]["rmse"]["diff"][2], att_ok=bool(c2),
               params=params, params_ok=params <= MARGIN["params"], min_per_epoch_mean=m_ep, epoch_ok=m_ep <= MARGIN["epoch_ratio"] * K3_EPOCH_MIN,
               passes_on_3seed_mean=bool(c1 and c2), margins=MARGIN)
    summ = dict(runs=RUNS, seeds=SEEDS, decision=dec, test_main=tm, snr_slab=sl, bench_h=bh, calibration=cal, timing=tim,
                epoch_minutes={r: dict(mean=v[0], epochs=v[1]) for r, v in ep.items()}, realdata=rd)
    (ROOT / "results" / "LITE2D_3SEED_SUMMARY.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    write_md(summ)


def write_md(S):
    d = S["decision"]
    L = ["# KIRA-Lite-2D (lite2d_3), 3 seeds: summary", "",
         "Runs lite2d_3 (seed 1234), lite2d_3_s2 (4321), lite2d_3_s3 (5678); identical apart from the seed (results/lite2d_3seed/README.md, rules "
         "written before training). Each tested once with code/eval_lite2d.py. LK2D = mean ± SD over the 3 seeds; paired differences = 3-seed mean − "
         "reference with a shared patch bootstrap (2,000 resamples, 95 % CI).", "",
         "## 1. Pass rule on the 3-seed mean (lite2d_3's original rule; test_main, all base voxels)", "",
         f"1. CBF RMSE (3-seed mean − kira3_fix) upper CI {d['cbf_rmse_upper_ci']:+.3f} ≤ +0.22: **{d['cbf_ok']}**",
         f"2. ATT RMSE upper CI {d['att_rmse_upper_ci']:+.4f} ≤ +0.007: **{d['att_ok']}**",
         f"3. parameters {d['params']:,} ≤ 40,000: {d['params_ok']}",
         f"4. training {d['min_per_epoch_mean']:.2f} min / epoch (mean of 3 runs; seeds 2 / 3 partly ran beside Part 1 CPU work) = "
         f"{d['min_per_epoch_mean'] / K3_EPOCH_MIN:.0%} of kira3_fix's 22.6 (≤ 60 %): {d['epoch_ok']}", "",
         f"**On the 3-seed mean LK2D {'PASSES' if d['passes_on_3seed_mean'] else 'FAILS'} criteria 1–2.** (lite2d_3's single-seed verdict, FAIL on ATT, is unchanged.)", "",
         "## 2. test_main (300 patches): LK2D 3-seed mean ± SD vs kira3_fix", "",
         "| Stratum | Target | LK2D RMSE | kira3_fix RMSE | Δ RMSE [95 % CI] | LK2D MAE | kira3_fix MAE | Δ MAE | LK2D CCC | kira3_fix CCC | Δ CCC | per-seed RMSE |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("all", "gm", "wm", "bandA", "bandB", "bandC"):
        if s not in S["test_main"]:
            continue
        for tg in TG:
            q = S["test_main"][s].get(tg)
            if q is None:
                continue
            dd = 3 if tg == "ATT" else 2
            L.append(f"| {s} | {tg} | {ms(q['rmse']['cand'], dd)} | {q['rmse']['ref']:.{dd}f} | {f(q['rmse']['diff'], dd + 1)} | {ms(q['mae']['cand'], dd)} | "
                     f"{q['mae']['ref']:.{dd}f} | {f(q['mae']['diff'], dd + 1)} | {ms(q['ccc']['cand'], 4)} | {q['ccc']['ref']:.4f} | {f(q['ccc']['diff'], 4)} | "
                     + " / ".join(f"{x:.{dd}f}" for x in q["rmse"]["per_seed"]) + " |")
    L += ["", "All 22 strata: results/LITE2D_3SEED_SUMMARY.json (test_main).", "",
          "## 3. test_snr_slab (30 patches per level, all base voxels): LK2D 3-seed mean ± SD vs kira3_fix (RMSE)", "",
          "| SNR | CBF LK2D | CBF kira3_fix | Δ CBF | ATT LK2D | ATT kira3_fix | Δ ATT |", "|---|---|---|---|---|---|---|"]
    for lv in LEVELS:
        a, b = S["snr_slab"][lv]["CBF"]["rmse"], S["snr_slab"][lv]["ATT"]["rmse"]
        L.append(f"| {lv} | {ms(a['cand'])} | {a['ref']:.2f} | {f(a['diff'])} | {ms(b['cand'], 3)} | {b['ref']:.3f} | {f(b['diff'], 3)} |")
    L += ["", "## 4. Bench-H on 3 seeds (fixed voxel subset): 3-seed mean − reference, BENCH_H decision rule (RMSE, MAE ruled; CCC not ruled)", ""]
    NAME = dict(dnnh="DNN-H", nlls3="NLLS-3", bayes="Bayes")
    L += ["| Set | Reference | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |", "|---|---|---|---|---|---|"]
    for s in S["bench_h"]:
        sn = "test_main" if s == "main" else f"SNR {s[4:]}"
        for R in ("dnnh", "nlls3", "bayes"):
            q = S["bench_h"][s][R]
            cells = []
            for tg in TG:
                for k in ("rmse", "mae"):
                    dd = 3 if tg == "ATT" else 2
                    cells.append(f"{f(q[tg][k]['diff'], dd)} {q[tg][k]['verdict']}")
            L.append(f"| {sn} | {NAME[R]} | " + " | ".join(cells) + " |")
    L += ["", "### Bench-H subset RMSE by SNR (LK2D 3-seed mean ± SD; references from results/bench_h, not recomputed)", "",
          "| SNR | CBF LK2D | DNN-H | NLLS-3 | Bayes | ATT LK2D | DNN-H | NLLS-3 | Bayes |", "|---|---|---|---|---|---|---|---|---|"]
    for s in ["main"] + [f"slab{lv}" for lv in LEVELS]:
        q = S["bench_h"][s]
        sn = "test_main" if s == "main" else s[4:]
        L.append(f"| {sn} | {ms(q['dnnh']['CBF']['rmse']['cand'])} | " + " | ".join(f"{q[R]['CBF']['rmse']['ref']:.2f}" for R in ("dnnh", "nlls3", "bayes"))
                 + f" | {ms(q['dnnh']['ATT']['rmse']['cand'], 3)} | " + " | ".join(f"{q[R]['ATT']['rmse']['ref']:.3f}" for R in ("dnnh", "nlls3", "bayes")) + " |")
    L += ["", "## 5. Calibration and timing (test_main)", "", "| Quantity | LK2D mean ± SD (3 seeds) | per seed | kira3_fix |", "|---|---|---|---|"]
    for k, v in S["calibration"].items():
        L.append(f"| {k} | {v['mean']:.3f} ± {v['sd']:.3f} | " + " / ".join(f"{x:.3f}" for x in v["per_seed"]) + f" | {v['kira3_fix']:.3f} |")
    for k, v in S["timing"].items():
        L.append(f"| {k} | {v['mean']:.3f} ± {v['sd']:.3f} | " + " / ".join(f"{x:.3f}" for x in v["per_seed"]) + f" | {v['kira3_fix']:.3f} |")
    L.append("| training min / epoch | " + " / ".join(f"{v['mean']:.2f}" for v in S["epoch_minutes"].values()) + " | | 22.6 |")
    L += ["", "## 6. Real data: seed variability (seg2 Method A tissue fractions; GM / WM = pv > 0.7)", "",
          "| Subject | GM CBF mean (SD) | WM CBF mean (SD) | GM/WM (SD) | GM ATT (SD) | WM ATT (SD) | held-out brain RMSE/σ (SD) | voxel SD CBF (median) | voxel SD ATT (median) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for sid, r in S["realdata"].items():
        m, sd = r["mean"], r["sd"]
        L.append(f"| {sid} | {m['GM_cbf']:.1f} ({sd['GM_cbf']:.2f}) | {m['WM_cbf']:.1f} ({sd['WM_cbf']:.2f}) | {m['ratio']:.2f} ({sd['ratio']:.3f}) | "
                 f"{m['GM_att']:.2f} ({sd['GM_att']:.3f}) | {m['WM_att']:.2f} ({sd['WM_att']:.3f}) | {m['heldout_brain']:.2f} ({sd['heldout_brain']:.3f}) | "
                 f"{r['voxel_sd_median']['CBF']:.2f} | {r['voxel_sd_median']['ATT']:.3f} |")
    txt = "\n".join(L) + "\n"
    (ROOT / "results" / "LITE2D_3SEED_SUMMARY.md").write_text(txt, encoding="utf-8")
    (OUTD / "tables.md").write_text(txt, encoding="utf-8")
    print(txt.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
