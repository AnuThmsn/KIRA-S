"""kim-compare simulation analysis (results/kim_compare/README.md "Statistics and decision rule"). CPU only.
Reads: Kim final runs results/kim_compare/eval/<run>/ (worktree; driver_state.json lists them), NB results/lite2d_nb_3{,_s2,_s3}/eval,
lite2d_3 results/lite2d_3{,_s2,_s3}/eval + Bench-H subsets (results/bench_h/eval/lk2d.npz, results/lite2d_3seed/bench_h/),
DNN-H / NLLS-3 / Bayes from results/BENCH_H_SUMMARY.json (not recomputed), the shared timing session results/kim_compare/timing.json.
Output: results/kim_compare/analysis.json, tables.md (worktree). Usage: python code/kim_compare/analyze_kim.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

import json  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

import metrics as MX  # noqa: E402

ROOT = envguard.KIRA_ROOT
WT = Path(__file__).resolve().parents[2]
RES = WT / "results" / "kim_compare"
TG, MET = ("CBF", "ATT"), ("rmse", "mae", "ccc", "bias")
NB_RUNS = ("lite2d_nb_3", "lite2d_nb_3_s2", "lite2d_nb_3_s3")
LK_RUNS = ("lite2d_3", "lite2d_3_s2", "lite2d_3_s3")
TM_SNR = (3, 5, 10, 15, 20, 30)
SLAB = ("noise-free", "10", "20", "30", "40", "50")
STRATA = ("gm", "wm", "edge", "interior", "bandA", "bandB", "bandC", "les_stenosis", "les_infarct", "les_hyper", "les_independent",
          "les_none")


class Src:
    """One method/seed: test_main stats [2, P, 22, 9], snr, strata, slab dict lv -> [2, 30, 3, 9], Bench-H main subset [2, P, 3, 9]."""

    def __init__(self, tm, key, slab, skey, bh):
        z = np.load(tm)
        self.st, self.snr, self.strata = z[f"stats_{key}"], z["snr"], [str(s) for s in z["strata"]]
        s = np.load(slab)
        self.slab = {lv: s[f"{lv}|{skey}"] for lv in SLAB}
        self.bh = np.load(bh)["main_sub"]


def nb(r):
    d = ROOT / "results" / r / "eval"
    return Src(d / "test_main_stats.npz", "LK2D-NB", d / "test_snr_slab_stats.npz", "LK2D-NB", d / "benchh_subset.npz")


def kim(r):
    d = RES / "eval" / r
    return Src(d / "test_main_stats.npz", "Kim-paper", d / "test_snr_slab_stats.npz", "Kim-paper", d / "benchh_subset.npz")


def lk(r):
    d = ROOT / "results" / r / "eval"
    bh = ROOT / "results" / "bench_h" / "eval" / "lk2d.npz" if r == "lite2d_3" else ROOT / "results" / "lite2d_3seed" / "bench_h" / f"{r}.npz"
    return Src(d / "test_main_stats.npz", "LK2D", d / "test_snr_slab_stats.npz", "LK2D", bh)


def three(cands, refs, idx, rv_key="rmse"):
    """cands, refs: lists of [P, 9] (same patch order). 3-seed (or n-seed) mean difference cand - ref with the shared patch
    bootstrap (average over seeds within each resample). Returns metric -> dict."""
    out = {}
    pc, pr = [MX.from_suff(c.sum(0)) for c in cands], [MX.from_suff(r.sum(0)) for r in refs]
    bc, br = [MX.from_suff(c[idx].sum(1)) for c in cands], [MX.from_suff(r[idx].sum(1)) for r in refs]
    for k in MET:
        f = np.abs if k == "bias" else (lambda v: v)
        vc, vr = np.array([f(p[k]) for p in pc], float), np.array([f(p[k]) for p in pr], float)
        d = np.mean([f(b[k]) for b in bc], 0) - np.mean([f(b[k]) for b in br], 0)
        d = d[np.isfinite(d)]
        out[k] = dict(nb=[float(vc.mean()), float(vc.std(ddof=1)) if len(vc) > 1 else 0.0], nb_per_seed=vc.tolist(),
                      ref=[float(vr.mean()), float(vr.std(ddof=1)) if len(vr) > 1 else 0.0], ref_per_seed=vr.tolist(),
                      diff=[float(vc.mean() - vr.mean()), *np.percentile(d, [2.5, 97.5]).tolist()])
    return out


def decide(diff, ref_rmse):
    pt, lo, hi = diff
    if hi < 0:
        return "NB better"
    if lo > 0:
        return "NB worse"
    if lo >= -0.05 * ref_rmse and hi <= 0.05 * ref_rmse:
        return "equivalent"
    return "inconclusive"


def compare(A, B):
    """A (NB list), B (reference list), same length (seed i vs seed i). All rows; rmse verdict per row."""
    P = A[0].st.shape[1]
    idx = MX.boot_idx(P)
    strata = A[0].strata
    for s in A + B:
        assert s.strata == strata and np.array_equal(s.snr, A[0].snr), "patch order / strata differ"
    out = dict(all={}, snr={}, slab={}, strata={}, benchh={}, per_seed={})

    def put(row, key, a, b, ix):
        for ti, tg in enumerate(TG):
            r = three([x[ti] for x in a], [x[ti] for x in b], ix)
            r["verdict_rmse"] = decide(r["rmse"]["diff"], r["rmse"]["ref"][0])
            row.setdefault(key, {})[tg] = r

    si = strata.index("all")
    put(out, "all", [s.st[:, :, si] for s in A], [s.st[:, :, si] for s in B], idx)
    for lv in TM_SNR:
        sel = np.isclose(A[0].snr, lv)
        put(out["snr"], str(lv), [s.st[:, sel, si] for s in A], [s.st[:, sel, si] for s in B], MX.boot_idx(int(sel.sum())))
    for lv in SLAB:
        put(out["slab"], lv, [s.slab[lv][:, :, 0] for s in A], [s.slab[lv][:, :, 0] for s in B], MX.boot_idx(A[0].slab[lv].shape[1]))
    for st in STRATA:
        j = strata.index(st)
        sel = A[0].st[0, :, j, 0] > 0
        if sel.sum() < 5:
            continue
        put(out["strata"], st, [s.st[:, sel, j] for s in A], [s.st[:, sel, j] for s in B], MX.boot_idx(int(sel.sum())))
    put(out["benchh"], "main", [s.bh[:, :, 0] for s in A], [s.bh[:, :, 0] for s in B], MX.boot_idx(A[0].bh.shape[1]))
    for i in range(len(A)):
        out["per_seed"][i] = {}
        for ti, tg in enumerate(TG):
            r = three([A[i].st[ti, :, si]], [B[i].st[ti, :, si]], idx)
            r["verdict_rmse"] = decide(r["rmse"]["diff"], r["rmse"]["ref"][0])
            out["per_seed"][i][tg] = r
    return out


def summary(S):
    """mean +- SD over seeds of pooled test_main 'all' metrics."""
    si = S[0].strata.index("all")
    out = {}
    for ti, tg in enumerate(TG):
        m = [MX.from_suff(s.st[ti, :, si].sum(0)) for s in S]
        out[tg] = {k: [float(np.mean([x[k] for x in m])), float(np.std([x[k] for x in m], ddof=1)) if len(m) > 1 else 0.0,
                       [float(x[k]) for x in m]] for k in MET}
    return out


def epoch_minutes(run):
    p = ROOT / "logs" / f"{run}.log"
    ts = [float(t) for t in re.findall(r"EPOCH epoch=\d+ .*? time_s=([0-9.]+)", p.read_text())]
    return dict(min_per_epoch=float(np.mean(ts)) / 60 if ts else None, epochs_logged=len(ts), total_min=float(np.sum(ts)) / 60)


def train_info(run):
    meta = json.loads((ROOT / "checkpoints" / run / "meta.json").read_text())
    import torch
    st = torch.load(ROOT / "checkpoints" / run / "best.pt", map_location="cpu", weights_only=False)["state"]
    hist = st["history"]
    best = min(range(len(hist)), key=lambda i: hist[i]["val_loss"])
    stop = "early stop" if meta["epochs"] < 8 else "budget (8 whole epochs)"
    return dict(epochs=meta["epochs"], best_epoch=best + 1, stop=stop, peak_vram_gb=meta["peak_vram_gb"], **epoch_minutes(run))


def main():
    ds = json.loads((RES / "driver_state.json").read_text())
    chosen = ds["chosen"]
    kim3 = [ds["final"][f"{chosen}_s{k}"] for k in (1, 2, 3)]
    other_base = "kim_paper3" if chosen == "kim_paper3_scaled" else "kim_paper3_scaled"
    other = ds["final"][f"{other_base}_s1"]
    NB = [nb(r) for r in NB_RUNS]
    K = [kim(r) for r in kim3]
    KO = [kim(other)]
    LK = [lk(r) for r in LK_RUNS]
    res = dict(kim_runs=kim3, kim_other=other, chosen_variant=chosen, driver=ds)
    res["main"] = compare(NB, K)
    res["sensitivity_other_variant"] = compare(NB[:1], KO)
    res["secondary_lite2d_3_vs_kim"] = compare(LK, K)
    res["summary"] = dict(NB=summary(NB), Kim=summary(K), Kim_other=summary(KO), lite2d_3=summary(LK))
    bh = json.loads((ROOT / "results" / "BENCH_H_SUMMARY.json").read_text())
    res["bench_h_rows"] = dict(full_set={m: bh["full_set"]["main"][m] for m in ("dnnh", "nlls3") if m in bh["full_set"]["main"]},
                               subset={m: bh["subset"]["main"][m] for m in ("dnnh", "nlls3", "bayes")}, timing=bh["timing"])
    res["kim_eval"] = {r: json.loads((RES / "eval" / r / "eval.json").read_text()) for r in kim3 + [other]}
    res["train"] = {r: train_info(r) for r in kim3 + [other] + list(NB_RUNS) + list(LK_RUNS)}
    stalled = [r for r, v in ds.get("verdicts", {}).items() if v != "ok" or ds["final"][r] != r]
    res["restarts"] = {r: dict(verdict=ds["verdicts"][r], final=ds["final"][r]) for r in stalled}
    tp = RES / "timing.json"
    res["timing"] = json.loads(tp.read_text()) if tp.exists() else None
    (RES / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print("main verdicts:", {t: res["main"]["all"][t]["verdict_rmse"] for t in TG})


if __name__ == "__main__":
    main()
