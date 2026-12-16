"""LK2D-NB 3-seed simulation analysis (results/lite2d_nb_3seed/README.md "3-seed analysis").
Reads results/{lite2d_nb_3, lite2d_nb_3_s2, lite2d_nb_3_s3}/eval (NB), results/{lite2d_3, _s2, _s3}/eval (lite2d_3 and
kira3_fix), the Bench-H subset stats (NB: benchh_subset.npz of each NB run; lite2d_3: results/bench_h/eval/lk2d.npz +
results/lite2d_3seed/bench_h/; DNN-H / NLLS-3 / Bayes: results/bench_h/eval, not recomputed) and full-set stats of DNN-H
(bench_h/eval/dnnh.npz main_full) and NLLS-3 (results/eval/test_main_stats.npz).
Output: results/lite2d_nb_3seed/sim.json (read by summary_nb.py).
Usage: python code/lite2d_nb_3seed/analyze_nb.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lite2d_3seed"))
import analyze as A3  # noqa: E402,I001  (bench_h path, envguard)

import json  # noqa: E402

import numpy as np  # noqa: E402

import metrics as MX  # noqa: E402

H = A3.H
ROOT = A3.ROOT
NB_RUNS = ("lite2d_nb_3", "lite2d_nb_3_s2", "lite2d_nb_3_s3")
LK_RUNS = A3.RUNS
TG, MET, LEVELS = A3.TG, A3.MET, A3.LEVELS
OUTD = ROOT / "results" / "lite2d_nb_3seed"
TM_SNR = (3, 5, 10, 15, 20, 30)


def ev(run, f):
    return np.load(ROOT / "results" / run / "eval" / f)


def three_vs_three(cands, refs, idx):
    """cands, refs: lists of [P, 9]. -> metric -> dict(cand=[mean, sd], ref=[mean, sd], diff=[pt, lo, hi])."""
    pc, pr = [A3.met_of(c) for c in cands], [A3.met_of(r) for r in refs]
    bc = [MX.from_suff(c[idx].sum(1)) for c in cands]
    br = [MX.from_suff(r[idx].sum(1)) for r in refs]
    out = {}
    for k in MET:
        f = np.abs if k == "bias" else (lambda v: v)
        vc, vr = np.array([f(p[k]) for p in pc], float), np.array([f(p[k]) for p in pr], float)
        d = np.mean([f(b[k]) for b in bc], 0) - np.mean([f(b[k]) for b in br], 0)
        d = d[np.isfinite(d)]
        out[k] = dict(cand=[float(vc.mean()), float(vc.std(ddof=1))], ref=[float(vr.mean()), float(vr.std(ddof=1))],
                      cand_per_seed=vc.tolist(), ref_per_seed=vr.tolist(),
                      diff=[float(vc.mean() - vr.mean()), *np.percentile(d, [2.5, 97.5]).tolist()])
    return out


def test_main():
    nb = [ev(r, "test_main_stats.npz")["stats_LK2D-NB"] for r in NB_RUNS]
    zl = [ev(r, "test_main_stats.npz") for r in LK_RUNS]
    lk = [z["stats_LK2D"] for z in zl]
    k3 = zl[0]["stats_kira3_fix"]
    strata = [str(s) for s in zl[0]["strata"]]
    assert [str(s) for s in ev(NB_RUNS[0], "test_main_stats.npz")["strata"]] == strata
    snr = zl[0]["snr"]
    for r in NB_RUNS:
        assert np.array_equal(ev(r, "test_main_stats.npz")["snr"], snr), "patch order differs"
    P = k3.shape[1]
    idx = MX.boot_idx(P)
    out = dict(vs_lite2d_3={}, vs_kira3_fix={}, by_snr={})
    for si, s in enumerate(strata):
        for ti, tg in enumerate(TG):
            if k3[ti, :, si, 0].sum() == 0:
                continue
            out["vs_lite2d_3"].setdefault(s, {})[tg] = three_vs_three([a[ti, :, si] for a in nb], [a[ti, :, si] for a in lk], idx)
            out["vs_kira3_fix"].setdefault(s, {})[tg] = A3.seed_paired([a[ti, :, si] for a in nb], k3[ti, :, si], idx)
    for lv in TM_SNR:
        sel = np.isclose(snr, lv)
        if not sel.any():
            continue
        ix = MX.boot_idx(int(sel.sum()))
        out["by_snr"][str(lv)] = dict(n_patches=int(sel.sum()), **{tg: three_vs_three([a[ti, sel, 0] for a in nb], [a[ti, sel, 0] for a in lk], ix)
                                                                    for ti, tg in enumerate(TG)})
    out["snr_levels_present"] = sorted(set(float(x) for x in snr))
    return out


def snr_slab():
    out = {}
    nb = [ev(r, "test_snr_slab_stats.npz") for r in NB_RUNS]
    lk = [ev(r, "test_snr_slab_stats.npz") for r in LK_RUNS]
    for lv in LEVELS:
        k3 = lk[0][f"{lv}|kira3_fix"]
        idx = MX.boot_idx(k3.shape[1])
        out[lv] = {tg: dict(vs_lite2d_3=three_vs_three([z[f"{lv}|LK2D-NB"][ti, :, 0] for z in nb], [z[f"{lv}|LK2D"][ti, :, 0] for z in lk], idx),
                            vs_kira3_fix=A3.seed_paired([z[f"{lv}|LK2D-NB"][ti, :, 0] for z in nb], k3[ti, :, 0], idx))
                   for ti, tg in enumerate(TG)}
    return out


def bench_h():
    nb = [ev(r, "benchh_subset.npz") for r in NB_RUNS]
    lk = [np.load(H.EVAL / "lk2d.npz")] + [np.load(ROOT / "results" / "lite2d_3seed" / "bench_h" / f"{r}.npz") for r in LK_RUNS[1:]]
    refs = {m: np.load(H.EVAL / f"{m}.npz") for m in ("dnnh", "nlls3", "bayes")}
    out = {}
    for s in ["main"] + [f"slab{lv}" for lv in LEVELS]:
        P = nb[0][f"{s}_sub"].shape[1]
        idx = MX.boot_idx(P)
        out[s] = {"lite2d_3": {}, "values": {}}
        for ti, tg in enumerate(TG):
            out[s]["lite2d_3"][tg] = three_vs_three([a[f"{s}_sub"][ti, :, 0] for a in nb], [a[f"{s}_sub"][ti, :, 0] for a in lk], idx)
        for R, z in refs.items():
            out[s][R] = {}
            for ti, tg in enumerate(TG):
                med = z[f"{s}_sub_med"][ti, :, 0] if R == "bayes" else None
                sp = A3.seed_paired([a[f"{s}_sub"][ti, :, 0] for a in nb], z[f"{s}_sub"][ti, :, 0], idx, ref_med=med)
                for k in ("rmse", "mae"):
                    sp[k]["verdict"] = A3.verdict(sp[k]["diff"], sp[k]["ref"])
                sp["ccc"]["verdict_not_ruled"] = A3.verdict(sp["ccc"]["diff"], sp["ccc"]["ref"], higher_better=True)
                out[s][R][tg] = sp
    return out


def main_table():
    """test_main pooled metrics for the summary's main table. Full set (every base voxel): NB, lite2d_3 (3-seed mean ± SD),
    kira3_fix, DNN-H, NLLS-3; Bayes only exists on the Bench-H subset (all six rows also given on the subset)."""
    idx = MX.boot_idx(300)

    def row(arrs):
        v = {tg: {k: [A3.met_of(a[ti])[k] for a in arrs] for k in ("rmse", "mae", "ccc")} for ti, tg in enumerate(TG)}
        return {tg: {k: [float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else None] for k, x in d.items()} for tg, d in v.items()}
    full = dict(NB=row([ev(r, "test_main_stats.npz")["stats_LK2D-NB"][:, :, 0] for r in NB_RUNS]),
                lite2d_3=row([ev(r, "test_main_stats.npz")["stats_LK2D"][:, :, 0] for r in LK_RUNS]),
                kira3_fix=row([ev(LK_RUNS[0], "test_main_stats.npz")["stats_kira3_fix"][:, :, 0]]),
                DNNH=row([np.load(H.EVAL / "dnnh.npz")["main_full"]]),
                NLLS3=row([np.load(ROOT / "results" / "eval" / "test_main_stats.npz")["stats_NLLS-3"][:, :, 0]]))
    lk = [np.load(H.EVAL / "lk2d.npz")] + [np.load(ROOT / "results" / "lite2d_3seed" / "bench_h" / f"{r}.npz") for r in LK_RUNS[1:]]
    bay = np.load(H.EVAL / "bayes.npz")

    def bayes_row():
        r = {}
        for ti, tg in enumerate(TG):
            a, m = A3.met_of(bay["main_sub"][ti, :, 0]), A3.met_of(bay["main_sub_med"][ti, :, 0])
            r[tg] = dict(rmse=[float(a["rmse"]), None], mae=[float(m["mae"]), None], ccc=[float(a["ccc"]), None])
        return r
    sub = dict(NB=row([ev(r, "benchh_subset.npz")["main_sub"][:, :, 0] for r in NB_RUNS]), lite2d_3=row([a["main_sub"][:, :, 0] for a in lk]),
               DNNH=row([np.load(H.EVAL / "dnnh.npz")["main_sub"][:, :, 0]]), NLLS3=row([np.load(H.EVAL / "nlls3.npz")["main_sub"][:, :, 0]]),
               Bayes=bayes_row())
    del idx
    return dict(full=full, subset=sub)


def calib_timing():
    ev_nb = [json.loads((ROOT / "results" / r / "eval" / "eval.json").read_text()) for r in NB_RUNS]
    cal = {}
    for tg in TG:
        for k in ("mean_z", "sd_z", "cover90"):
            v = np.array([e["calibration"]["LK2D-NB"][tg][k] for e in ev_nb])
            cal[f"{tg} {k}"] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), per_seed=v.tolist())
    tim = {}
    for k in ("s_per_volume", "s_per_1M_voxels", "peak_vram_gb"):
        v = np.array([e["timing"][k] for e in ev_nb])
        tim[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), per_seed=v.tolist())
    ep = {r: A3.epoch_minutes(r) for r in NB_RUNS}
    return cal, tim, {r: dict(mean_min=v[0], epochs=v[1]) for r, v in ep.items()}, ev_nb[0]["timing"]["params"]


def main():
    tm = test_main()
    a = tm["vs_lite2d_3"]["all"]
    lk_c, lk_a = a["CBF"]["rmse"]["ref"][0], a["ATT"]["rmse"]["ref"][0]
    up_c, up_a = a["CBF"]["rmse"]["diff"][2], a["ATT"]["rmse"]["diff"][2]
    nb_rule = dict(cbf_upper=up_c, cbf_upper_pct=100 * up_c / lk_c, cbf_ok=bool(up_c <= 0.05 * lk_c),
                   att_upper=up_a, att_upper_pct=100 * up_a / lk_a, att_ok=bool(up_a <= 0.10 * lk_a))
    nb_rule["usable_without_sigma"] = nb_rule["cbf_ok"] and nb_rule["att_ok"]
    k = tm["vs_kira3_fix"]["all"]
    k3_rule = dict(cbf_upper=k["CBF"]["rmse"]["diff"][2], cbf_ok=bool(k["CBF"]["rmse"]["diff"][2] <= 0.22),
                   att_upper=k["ATT"]["rmse"]["diff"][2], att_ok=bool(k["ATT"]["rmse"]["diff"][2] <= 0.007))
    k3_rule["passes"] = k3_rule["cbf_ok"] and k3_rule["att_ok"]
    cal, tim, ep, params = calib_timing()
    res = dict(nb_runs=NB_RUNS, lite2d_3_runs=LK_RUNS, nb_rule=nb_rule, kira3_fix_rule=k3_rule, test_main=tm, snr_slab=snr_slab(),
               bench_h=bench_h(), main_table=main_table(), calibration=cal, timing=tim, epochs=ep, params=params)
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "sim.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("NB rule:", json.dumps(nb_rule), "\nkira3_fix rule:", json.dumps(k3_rule), flush=True)


if __name__ == "__main__":
    main()
