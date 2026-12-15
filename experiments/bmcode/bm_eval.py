"""Evaluate one finished benchmark experiment on the test protocol (once) and compare with the benchmark DNN.

Usage: python experiments/bmcode/bm_eval.py experiments/E01_kiras_bm [--force]

Test sets:
  * SNR grid (the target table's protocol): 2,392-point CBF x ATT grid, rng default_rng(123) in the notebook order.
    Realisation 0 is bit-identical to the notebook's table -> the headline numbers.
    Realisations 0..R-1 (R = 20, same rng continued) -> 47,840 signals per SNR level for CIs.
  * random test (notebook seed 7, 100k, mixed SNR) -> secondary.
CIs: 2,000 bootstrap resamples over blocks of 1,000 consecutive signals; paired differences vs DNN-G use the same
resampled blocks. Predictions of every model are clamped to the physical ranges (as the DNN).
"""
import bmlib as BL  # noqa: I001

import argparse
import json
import math
import sys
import time

import numpy as np
import torch

import common
import sig_model as SM
import bm_train as BT

sys.stdout.reconfigure(encoding="utf-8")
R = 20
NBOOT = 2000
BLOCK = 1000
TABLE_DNN = {10: dict(CBF_RMSE=4.1092, CBF_MAE=3.2233, CBF_CCC=0.9895, ATT_RMSE=0.3583, ATT_MAE=0.2333, ATT_CCC=0.8610),
             15: dict(CBF_RMSE=3.2821, CBF_MAE=2.4624, CBF_CCC=0.9936, ATT_RMSE=0.3090, ATT_MAE=0.2028, ATT_CCC=0.8987)}
GW = BL.ROOT / "data" / "benchmark" / "s7_saved_weights" / "exp g-h"
CACHE = BL.EXP / "E00_benchmark" / f"dnn_g_preds_R{R}.npz"


# ---------------------------------------------------------------- predictors
def dnn_g():
    import reproduce_dnn as RD
    xm, xs = np.load(GW / "X_mean.npy"), np.load(GW / "X_std.npy")
    cy, ay = np.load(GW / "CBF_y_mean_std.npy"), np.load(GW / "ATT_y_mean_std (2).npy")

    def f(X):
        return (RD.predict(GW / "CBF_G_best.pth", X, xm, xs, cy[0], cy[1], BL.B.CBF_MIN, BL.B.CBF_MAX),
                RD.predict(GW / "ATT_G_best.pth", X, xm, xs, ay[0], ay[1], BL.B.ATT_MIN, BL.B.ATT_MAX))
    return f


def kira_predictor(d, cfg):
    BT.CFG.clear()
    BT.CFG.update(cfg)
    net = BT.make_net(cfg).cuda().eval()
    common.load_weights(net, ckpt_dir(d, cfg) / "best.pt")
    plds = torch.tensor(BL.PLDS, device="cuda")

    @torch.no_grad()
    def f(X, snr=None):
        pc, pa = [], []
        for a in range(0, X.shape[0], 100_000):
            Xt = torch.from_numpy(np.ascontiguousarray(X[a:a + 100_000])).cuda()
            st = None if snr is None else torch.as_tensor(snr[a:a + 100_000], device="cuda").float()
            y, s = BL.to_inputs(Xt, cfg, st)
            o = net(y, s, plds, n_avg=float(cfg.get("n_avg", 2.0))) if cfg["model"] == "kiras" else net(y)
            pc.append(BL.point_cbf(o, cfg.get("point_cbf", "median")).float().cpu().numpy())
            pa.append(o["att"].float().cpu().numpy())
        return BL.clamp_pred(np.concatenate(pc), np.concatenate(pa))
    return f, net


def ckpt_dir(d, cfg):
    """E16-style evaluation-only variants re-use another experiment's weights (ckpt_from)."""
    return (BL.EXP / cfg["ckpt_from"] / "ckpt") if "ckpt_from" in cfg else d / "ckpt"


def predictor(d, cfg):
    """Single model, or the mean prediction of an ensemble (cfg['ensemble'] = member experiment folders)."""
    import bm_valcmp as VC
    mem = VC.ens_members(d)
    fs = [kira_predictor(md, mc) for md, mc in mem]
    if len(fs) == 1:
        return fs[0]

    def f(X, snr=None):
        ps = [g(X, snr) for g, _ in fs]
        return np.mean([p[0] for p in ps], 0), np.mean([p[1] for p in ps], 0)
    return f, fs[0][1]


def bayes_preds(snr, kind=""):
    p = BL.EXP / "E05_bayes_mmse" / f"preds_{kind}snr{'inf' if np.isinf(snr) else int(snr)}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return z["cbf"], z["att"]


def time_per_1m(f, X):
    Xb = np.tile(X, (int(math.ceil(1_000_000 / X.shape[0])), 1))[:1_000_000]
    f(Xb[:100_000])
    torch.cuda.synchronize()
    t0 = time.time()
    f(Xb)
    torch.cuda.synchronize()
    return time.time() - t0


# ---------------------------------------------------------------- statistics
def block_sums(t, p, nb):
    """Per-block sufficient statistics for RMSE / MAE / bias / CCC."""
    e = p - t
    parts = np.array_split(np.arange(t.size), nb)
    return np.array([[q.size, (e[q] ** 2).sum(), np.abs(e[q]).sum(), e[q].sum(), t[q].sum(), p[q].sum(),
                      (t[q] ** 2).sum(), (p[q] ** 2).sum(), (t[q] * p[q]).sum()] for q in parts])


def metrics_from(S):
    """S [..., 9] summed statistics -> dict of arrays."""
    n, se2, sae, se, st, sp, st2, sp2, stp = np.moveaxis(S, -1, 0)
    mt, mp = st / n, sp / n
    vt, vp, cov = st2 / n - mt ** 2, sp2 / n - mp ** 2, stp / n - mt * mp
    return dict(RMSE=np.sqrt(se2 / n), MAE=sae / n, Bias=se / n, CCC=2 * cov / (vt + vp + (mt - mp) ** 2))


def boot(t, pa_, pb_, seed=0):
    """Bootstrap CIs for model a, model b and paired a - b (same resampled blocks)."""
    nb = int(math.ceil(t.size / BLOCK))
    Sa, Sb = block_sums(t, pa_, nb), block_sums(t, pb_, nb)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=NBOOT).astype(np.float64)   # block counts per resample
    ma, mb = metrics_from(W @ Sa), metrics_from(W @ Sb)
    out = {}
    for k in ma:
        ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
        out[k] = dict(a_ci=ci(ma[k]), b_ci=ci(mb[k]), diff_ci=ci(ma[k] - mb[k]),
                      p_a_better=float(np.mean(np.abs(ma[k] - (1 if k == "CCC" else 0)) < np.abs(mb[k] - (1 if k == "CCC" else 0)))))
    return out


def band_of(att):
    b1, b2 = BL.ATT_BANDS
    return np.where(att < b1, "A", np.where(att <= b2, "B", "C"))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--force", action="store_true", help="re-run although results exist (test is evaluated once)")
    a = ap.parse_args()
    d = BL.Path(a.exp_dir).resolve()
    if (d / "results.json").exists() and not a.force:
        print("results.json exists: the test set is evaluated once per experiment (use --force only to rebuild the report)")
        return
    cfg = BL.load_cfg(d / "config.yaml")
    md = BL.EXP / cfg["ensemble"][0] if "ensemble" in cfg else d
    ck = ckpt_dir(md, BL.load_cfg(md / "config.yaml") if md != d else cfg)
    if not (ck / "FINISHED").exists() and not (md / "FAILED").exists():
        raise SystemExit("experiment not finished")
    meta = json.loads((ck / "meta.json").read_text())
    sets, gc, ga = BL.B.grid_test_sets(123, repeats=R)
    n0 = gc.size // R
    f, net = predictor(d, cfg)
    g = dnn_g()
    if CACHE.exists():
        with np.load(CACHE) as z:
            gp = {float(k[2:]): (z[k][0], z[k][1]) for k in z.files}
    else:
        gp = {snr: g(X) for snr, X in sets.items()}
        np.savez(CACHE, **{f"s_{k}": np.stack(v) for k, v in gp.items()})
    kp = {snr: f(X, np.full(X.shape[0], snr)) for snr, X in sets.items()}
    n_mem = len(cfg.get("ensemble", [1]))
    res = dict(id=cfg["id"], name=cfg["name"], config=cfg, params=SM.n_params(net) * n_mem, epochs_run=meta.get("epochs_run"),
               best_epoch=meta.get("best_epoch"), stop=meta.get("stop"), train_time_s=meta.get("train_time_s"),
               failed=(d / "FAILED").exists(), comparable=cfg.get("sigma_mode", "const") == "const", snr={})
    for snr in sets:
        key = "inf" if np.isinf(snr) else str(int(snr))
        r = {}
        for tgt, ti, j in (("CBF", gc, 0), ("ATT", ga, 1)):
            pk, pg = kp[snr][j], gp[snr][j]
            r[tgt] = dict(table_protocol=BL.B.calc_metrics(ti[:n0], pk[:n0]), dnn_g_table_protocol=BL.B.calc_metrics(ti[:n0], pg[:n0]),
                          pooled=BL.B.calc_metrics(ti, pk), dnn_g_pooled=BL.B.calc_metrics(ti, pg))
            bp = bayes_preds(snr)
            if bp is not None:                       # E05 Bayes optimum on the same signals: the gap to the floor
                pb = bp[j]
                r[tgt]["bayes_table_protocol"] = BL.B.calc_metrics(ti[:n0], pb[:n0])
                if snr in (10.0, 15.0):
                    pmed = bayes_preds(snr, "median_")[j]
                    r[tgt]["bayes_pooled"] = BL.B.calc_metrics(ti, pb)
                    r[tgt]["bayes_median_pooled"] = BL.B.calc_metrics(ti, pmed)
                    r[tgt]["boot_vs_bayes"] = boot(ti.astype(np.float64), pk.astype(np.float64), pb.astype(np.float64), seed=100 + int(snr))
                    r[tgt]["boot_vs_bayes_median"] = boot(ti.astype(np.float64), pk.astype(np.float64), pmed.astype(np.float64), seed=200 + int(snr))
            if snr in (10.0, 15.0):
                r[tgt]["boot_vs_dnn_g"] = boot(ti.astype(np.float64), pk.astype(np.float64), pg.astype(np.float64), seed=int(snr))
                bands = band_of(ga)
                r[tgt]["bands"] = {b: dict(kira=BL.B.calc_metrics(ti[bands == b], pk[bands == b]),
                                           dnn_g=BL.B.calc_metrics(ti[bands == b], pg[bands == b]), n=int((bands == b).sum()))
                                   for b in "ABC"}
        if snr in (10.0, 15.0):
            ec, ea = kp[snr][0] - gc, kp[snr][1] - ga
            gec, gea = gp[snr][0] - gc, gp[snr][1] - ga
            r["err_corr"] = dict(kira=float(np.corrcoef(ec, ea)[0, 1]), dnn_g=float(np.corrcoef(gec, gea)[0, 1]))
        res["snr"][key] = r
    rt = BL.load_set("test_random", "cpu")
    Xr, snr_r = rt["X"].numpy(), rt["snr"].numpy()
    pc, pa = f(Xr, snr_r)
    gc_r, ga_r = g(Xr)
    res["random_test"] = dict(kira=dict(CBF=BL.B.calc_metrics(rt["cbf"].numpy(), pc), ATT=BL.B.calc_metrics(rt["att"].numpy(), pa)),
                              dnn_g=dict(CBF=BL.B.calc_metrics(rt["cbf"].numpy(), gc_r), ATT=BL.B.calc_metrics(rt["att"].numpy(), ga_r)))
    res["infer_s_per_1M"] = dict(kira=time_per_1m(lambda X: f(X, np.full(X.shape[0], 10.0)), sets[10.0]))
    res["table_dnn_row"] = TABLE_DNN
    (d / "results.json").write_text(json.dumps(res, indent=1))
    (d / "results.md").write_text(report(res), encoding="utf-8")
    print(report(res))


def report(res):
    L = [f"# {res['id']} {res['name']}: test results (seed-123 SNR grid, the target table's protocol)", ""]
    if not res["comparable"]:
        L += ["**NOT comparable with the DNN: this run gives the model the true per-signal SNR.**", ""]
    if res["failed"]:
        L += ["**Experiment FAILED (divergence rule); numbers are from the best checkpoint before failure.**", ""]
    L += [f"Params {res['params']:,}; epochs {res['epochs_run']} (best {res['best_epoch']}, {res['stop']}); "
          f"training {res['train_time_s'] / 60:.1f} min; inference {res['infer_s_per_1M']['kira']:.2f} s per 1M signals (GTX 1650).", "",
          "## Headline: table protocol (realisation 0, identical to the notebook's SNR table)", "",
          "| SNR | Model | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE | ATT MAE | ATT CCC | ATT bias |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("10", "15"):
        t = res["table_dnn_row"][int(s)]
        r = res["snr"][s]
        op = BL.EXP / "E05_bayes_mmse" / "oracle_protocol.json"
        if op.exists():
            o = json.loads(op.read_text())[s]["mean"]
            L.append(f"| {s} | strict bound, SNR known (E05b) | {o['CBF']['RMSE']:.4f} | {o['CBF']['MAE']:.4f} | {o['CBF']['CCC']:.4f} | "
                     f"{o['CBF']['Bias']:+.3f} | {o['ATT']['RMSE']:.4f} | {o['ATT']['MAE']:.4f} | {o['ATT']['CCC']:.4f} | {o['ATT']['Bias']:+.4f} |")
        L.append(f"| {s} | table DNN row | {t['CBF_RMSE']} | {t['CBF_MAE']} | {t['CBF_CCC']} | – | {t['ATT_RMSE']} | {t['ATT_MAE']} | {t['ATT_CCC']} | – |")
        for lab, k in (("Bayes optimum (E05)", "bayes_table_protocol"), ("DNN-G (saved weights)", "dnn_g_table_protocol"),
                       (f"**{res['id']}**", "table_protocol")):
            if k not in r["CBF"]:
                continue
            c, a_ = r["CBF"][k], r["ATT"][k]
            L.append(f"| {s} | {lab} | {c['RMSE']:.4f} | {c['MAE']:.4f} | {c['CCC']:.4f} | {c['Bias']:+.3f} | {a_['RMSE']:.4f} | "
                     f"{a_['MAE']:.4f} | {a_['CCC']:.4f} | {a_['Bias']:+.4f} |")
    L += ["", f"## 20 realisations (47,840 signals per SNR): 95 % block-bootstrap CIs and paired difference vs DNN-G", "",
          "| SNR | Target | Metric | " + res["id"] + " | 95 % CI | DNN-G | 95 % CI | diff (" + res["id"] + " − DNN-G) 95 % CI |",
          "|---|---|---|---|---|---|---|---|"]
    for s in ("10", "15"):
        for tgt in ("CBF", "ATT"):
            r = res["snr"][s][tgt]
            for m in ("RMSE", "MAE", "CCC", "Bias"):
                b = r["boot_vs_dnn_g"][m]
                fm = (lambda x: f"{x:.4f}")  # noqa: E731
                L.append(f"| {s} | {tgt} | {m} | {fm(r['pooled'][m])} | [{fm(b['a_ci'][0])}, {fm(b['a_ci'][1])}] | {fm(r['dnn_g_pooled'][m])} | "
                         f"[{fm(b['b_ci'][0])}, {fm(b['b_ci'][1])}] | [{b['diff_ci'][0]:+.4f}, {b['diff_ci'][1]:+.4f}] |")
    if "boot_vs_bayes" in res["snr"]["10"]["CBF"]:
        L += ["", "## Gap to the Bayes optimum (E05, no SNR information), 20 realisations: " + res["id"] + " − Bayes, 95 % CI",
              "", "RMSE gap vs the posterior mean (RMSE-optimal), MAE gap vs the posterior median (MAE-optimal); 0 = optimal for the "
              "training distribution (on the grid a negative gap is possible, see E05).", "",
              "| SNR | Target | RMSE gap | MAE gap | DNN-G RMSE gap | DNN-G MAE gap |", "|---|---|---|---|---|---|"]
        for s in ("10", "15"):
            for tgt in ("CBF", "ATT"):
                r = res["snr"][s][tgt]
                b, bm = r["boot_vs_bayes"], r["boot_vs_bayes_median"]
                gd = r["dnn_g_pooled"]["RMSE"] - r["bayes_pooled"]["RMSE"]
                gdm = r["dnn_g_pooled"]["MAE"] - r["bayes_median_pooled"]["MAE"]
                L.append(f"| {s} | {tgt} | {r['pooled']['RMSE'] - r['bayes_pooled']['RMSE']:+.4f} [{b['RMSE']['diff_ci'][0]:+.4f}, {b['RMSE']['diff_ci'][1]:+.4f}] | "
                         f"{r['pooled']['MAE'] - r['bayes_median_pooled']['MAE']:+.4f} [{bm['MAE']['diff_ci'][0]:+.4f}, {bm['MAE']['diff_ci'][1]:+.4f}] | "
                         f"{gd:+.4f} | {gdm:+.4f} |")
    L += ["", "## All SNR levels (table protocol, realisation 0): RMSE", "",
          "| SNR | CBF " + res["id"] + " | CBF DNN-G | CBF Bayes | ATT " + res["id"] + " | ATT DNN-G | ATT Bayes |", "|---|---|---|---|---|---|---|"]
    for s, r in res["snr"].items():
        bc = r["CBF"].get("bayes_table_protocol", {}).get("RMSE", float("nan"))
        ba = r["ATT"].get("bayes_table_protocol", {}).get("RMSE", float("nan"))
        L.append(f"| {s} | {r['CBF']['table_protocol']['RMSE']:.4f} | {r['CBF']['dnn_g_table_protocol']['RMSE']:.4f} | {bc:.4f} | "
                 f"{r['ATT']['table_protocol']['RMSE']:.4f} | {r['ATT']['dnn_g_table_protocol']['RMSE']:.4f} | {ba:.4f} |")
    L += ["", "## ATT bands (A < 1.525 s ≤ B ≤ 2.525 s < C), 20 realisations: RMSE", "",
          "| SNR | Band | n | CBF " + res["id"] + " | CBF DNN-G | ATT " + res["id"] + " | ATT DNN-G |", "|---|---|---|---|---|---|---|"]
    for s in ("10", "15"):
        for bnd in "ABC":
            c, a_ = res["snr"][s]["CBF"]["bands"][bnd], res["snr"][s]["ATT"]["bands"][bnd]
            L.append(f"| {s} | {bnd} | {c['n']} | {c['kira']['RMSE']:.4f} | {c['dnn_g']['RMSE']:.4f} | {a_['kira']['RMSE']:.4f} | {a_['dnn_g']['RMSE']:.4f} |")
    L += ["", "CBF–ATT error correlation (Pearson, 20 realisations): " + "; ".join(
        f"SNR {s}: {res['id']} {res['snr'][s]['err_corr']['kira']:+.3f}, DNN-G {res['snr'][s]['err_corr']['dnn_g']:+.3f}" for s in ("10", "15")),
        "", "## Random test set (notebook seed 7, 100k, mixed SNR incl. noise-free)", "",
        "| Model | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE | ATT MAE | ATT CCC |", "|---|---|---|---|---|---|---|"]
    for lab, k in (("DNN-G", "dnn_g"), (res["id"], "kira")):
        c, a_ = res["random_test"][k]["CBF"], res["random_test"][k]["ATT"]
        L.append(f"| {lab} | {c['RMSE']:.4f} | {c['MAE']:.4f} | {c['CCC']:.4f} | {a_['RMSE']:.4f} | {a_['MAE']:.4f} | {a_['CCC']:.4f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
