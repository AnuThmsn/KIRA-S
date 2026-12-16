"""Bench-H scoring, once per method (README). Per-patch sufficient statistics (metrics.suff) on
  full: every base voxel (stratum `all`)         - LK2D, NLLS-3 (reproduction check vs saved), DNN-H; not Bayes
  sub : the fixed voxel subset (all / gm / wm)   - every method; Bayes: posterior mean (sub) and posterior median (sub_med)
test_main (eval_sets.model_inputs) and test_snr_slab (6 levels; spatial methods and NLLS on sig_eval.floored inputs as
eval_lite2d.py / snr.py; voxel-wise methods on ybar / M0, raw sigma_hat for Bayes as E06).
LK2D / NLLS-3 reproduction check: full-set pooled RMSE and MAE (CBF, ATT) vs the saved statistics, within 0.5 % (relative);
otherwise exit 4 (README: stop and report).
Output: results/bench_h/eval/<method>.npz + <method>.json (refuses if present).
Usage: python code/bench_h/score.py --method lk2d|nlls3|dnnh|bayes [--dry N]"""
import bh_common as H  # noqa: I001

import argparse
import json
import sys
import time

import numpy as np
import torch

import eval_sets as es
import methods as MT
import metrics as MX
import sig_eval as SE

TG = ("cbf", "att")
ST = ("all", "gm", "wm")


def strata3(db, sub):
    b = H.base_mask(db)
    gm = b & (db["pv"][:, 0] >= db["pv"][:, 1])
    return dict(all=sub, gm=sub & gm, wm=sub & ~gm)


def build(method):
    """-> predict(db, slab: bool, sub_mask) -> dict(cbf, att[, cbf_med, att_med]) full-size maps, params."""
    if method == "lk2d":
        import eval_lite2d as EL
        m = EL.lk2d_method("lite2d_3")
        return (lambda db, slab, sub: m.predict(es.model_inputs(SE.floored(db, 3) if slab else db, m.plds))), \
            sum(q.numel() for q in m.net.parameters())
    if method == "nlls3":
        m = MT._nlls("NLLS-3", H.PLD3)
        return (lambda db, slab, sub: m.predict(es.model_inputs(SE.floored(db, 3) if slab else db, m.plds))), 0
    if method == "dnnh":
        import dnnh_train as DT
        f = DT.DNNH()

        def pred(db, slab, sub):
            brain = db["brain"]                      # every brain voxel (base voxels and the subset are subsets)
            y, _ = H.vox_inputs(db, brain)
            c, a = f(y)
            return H.scatter(db, brain, c, a)
        return pred, f.params
    if method == "bayes":
        import l3_sa_bayes as SA
        sab = SA.SABayes(H.sc.plds_of(3), n_avg=4)

        def pred(db, slab, sub):
            y, s = H.vox_inputs(db, sub)
            p = sab(y, s, chunk=256)
            o = H.scatter(db, sub, p["mc"], p["ma"])
            om = H.scatter(db, sub, p["dc"], p["da"])
            return dict(cbf=o["cbf"], att=o["att"], cbf_med=om["cbf"], att_med=om["att"])
        return pred, 0
    raise SystemExit(f"unknown method {method}")


def stats_of(o, db, sub, full_too):
    S = strata3(db, sub)
    r = dict(sub=np.array([[MX.suff(o[t].float(), db[t], S[s]) for s in ST] for t in TG]))
    if "cbf_med" in o:
        r["sub_med"] = np.array([[MX.suff(o[f"{t}_med"].float(), db[t], S[s]) for s in ST] for t in TG])
    if full_too:
        b = H.base_mask(db)
        r["full"] = np.array([MX.suff(o[t].float(), db[t], b) for t in TG])
    return r


def rel_check(new, saved):
    """new, saved [2, P, 9] -> max relative difference of pooled RMSE / MAE."""
    a, b = MX.from_suff(new.sum(1)), MX.from_suff(saved.sum(1))
    return {k: (np.abs(a[k] / b[k] - 1)).tolist() for k in ("rmse", "mae")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--dry", type=int, default=0)
    a = ap.parse_args()
    out_dir = H.EVAL if not a.dry else H.ROOT / "tmp" / "bench_h_dry"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / f"{a.method}.npz").exists() and not a.dry:
        raise SystemExit("already scored: each method is scored once")
    torch.backends.cudnn.benchmark = True
    pred, params = build(a.method)
    sub_main, sub_slab = H.load_subset()
    full_too = a.method != "bayes"
    acc, t0 = {}, time.time()
    with torch.no_grad():
        for p, db in H.iter_main(a.dry or None):
            sub = H.subset_mask(db, sub_main[p])
            for k, v in stats_of(pred(db, False, sub), db, sub, full_too).items():
                acc.setdefault(f"main_{k}", []).append(v)
            if (p + 1) % 50 == 0:
                print(f"test_main {p + 1} ({time.time() - t0:.0f} s)", flush=True)
        for lv in H.LEVELS:
            for p, db in H.iter_slab(lv, a.dry or None):
                sub = H.subset_mask(db, sub_slab[p])
                for k, v in stats_of(pred(db, True, sub), db, sub, full_too).items():
                    acc.setdefault(f"slab{lv}_{k}", []).append(v)
            print(f"slab {lv} ({time.time() - t0:.0f} s)", flush=True)
    arr = {k: np.stack(v, axis=1) for k, v in acc.items()}            # sub: [2, P, 3, 9]; full: [2, P, 9]
    np.savez_compressed(out_dir / f"{a.method}.npz", **arr)
    res = dict(method=a.method, params=params, seconds=time.time() - t0, dry=a.dry)
    ok = True
    if a.method in ("lk2d", "nlls3") and not a.dry:
        if a.method == "lk2d":
            zm = np.load(H.ROOT / "results" / "lite2d_3" / "eval" / "test_main_stats.npz")["stats_LK2D"][:, :, 0]
            zs = np.load(H.ROOT / "results" / "lite2d_3" / "eval" / "test_snr_slab_stats.npz")
            saved = {lv: zs[f"{lv}|LK2D"][:, :, 0] for lv in H.LEVELS}
        else:
            zm = np.load(H.ROOT / "results" / "eval" / "test_main_stats.npz")["stats_NLLS-3"][:, :, 0]
            zs = np.load(H.ROOT / "results" / "realdata" / "snr_sim_nlls3.npz")
            saved = {lv: zs[f"{lv}|NLLS-3"][:, :, 0] for lv in H.LEVELS}
        chk = {"test_main": rel_check(arr["main_full"], zm)}
        for lv in H.LEVELS:
            chk[lv] = rel_check(arr[f"slab{lv}_full"], saved[lv])
        worst = max(max(v["rmse"] + v["mae"]) for v in chk.values())
        ok = worst <= 0.005
        res["reproduction_check"] = dict(max_rel_diff=worst, within_0p5pct=ok, detail=chk)
    (out_dir / f"{a.method}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "reproduction_check"} | (
        {"repro_max_rel_diff": res["reproduction_check"]["max_rel_diff"]} if "reproduction_check" in res else {})))
    if not ok:
        print("REPRODUCTION CHECK FAILED (> 0.5 %): stop and report", flush=True)
        sys.exit(4)


if __name__ == "__main__":
    main()
