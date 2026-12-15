"""Test evaluation (once per experiment) for the CBF-gap job on KIRA's own signal benchmark.

Sets: test_signal = the E06 subset (first 100,000; SNR log-U 2-60, strata incl. SNR bins), test_snr_signal levels
10-50 (E06 subsets, 50,000 each) and noise-free (first 50,000; no Bayes), test_voxels (every base brain voxel of the
frozen test_main, pGM or pWM >= 0.5; SNR levels per patch; no Bayes; bootstrap blocks = patches, as the signal table). Per set and stratum: RMSE / MAE / bias / CCC
with 95 % block-bootstrap CIs, paired difference vs the reference, gap to the E06 Bayes optimum (RMSE vs posterior mean,
MAE vs posterior median) with CIs and the closure vs the reference and vs the old KIRA-S3/6 (kiras3/kiras6 checkpoints,
as E06). Success criterion (PLD3, test_signal, pre-registered): CBF RMSE <= 5.02 and CBF MAE <= 2.84 with ATT RMSE and
MAE not worse than the reference by more than their CI half-width.
Usage: python experiments/e7code/e7_eval.py EXP --ref REF [--force]   (EXP == REF: reference itself, no paired rows)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7lib as E  # noqa: E402,I001

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import eval_sets as es  # noqa: E402
import sig_common as sc  # noqa: E402
import sig_model as SM  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
VOX_SNR = [3.0, 5.0, 10.0, 15.0, 20.0, 30.0]
SUCCESS = dict(CBF_RMSE=5.02, CBF_MAE=2.84)


def old_predictor(k):
    net = SM.KiraS().cuda().eval()
    common.load_weights(net, sc.CKPT / ("kiras3" if k == 3 else "kiras6") / "best.pt")
    w = torch.tensor(sc.plds_of(k), device="cuda")

    @torch.no_grad()
    def f(d):
        cb, at = [], []
        for i in range(0, d["cbf"].numel(), 50_000):
            y, s = sc.inputs(d["ybar6"][i:i + 50_000], d["sig6"][i:i + 50_000], k, med_frac=0.1)
            o = net(y, s, w)
            cb.append(o["cbf"].float())
            at.append(o["att"].float())
        return torch.cat(cb).double().cpu().numpy(), torch.cat(at).double().cpu().numpy()
    return f


def voxel_set():
    """test_voxels as one dict of GPU tensors per test_main file (generator) + per-voxel numpy truths / strata."""
    cfg = sc.base_cfg()
    for d in es.iter_chunks(cfg, "test_main"):
        for b in range(d["cbf"].shape[0]):
            brain = d["brain"][b]
            m0 = d["m0"][b][brain].clamp(min=1e-8)
            pv = d["pv"][b][:, brain]
            yield dict(ybar6=(d["ybar"][b][:, brain] / m0).t().contiguous(), sig6=(d["sig"][b][:, brain] / m0).t().contiguous(),
                       cbf=d["cbf"][b][brain], att=d["att"][b][brain], base=(pv[0] >= 0.5) | (pv[1] >= 0.5),
                       snr=torch.full_like(d["cbf"][b][brain], float(d["snr"][b])))


def evaluate_set(name, t, preds, bayes, has_snr_bins, snr=None, levels=None, groups=None):
    """t: dict CBF/ATT truths; preds: name -> dict CBF/ATT; bayes: dict CBF/ATT -> (mean, median) or None."""
    st = E.strata(t["CBF"], t["ATT"], snr if has_snr_bins else None)
    if levels is not None:
        for lv in levels:
            st[f"snr{lv:g}"] = np.abs(snr - lv) < 1e-3
    out = {}
    for sn, m in st.items():
        if m.sum() < 1000:
            continue
        r = dict(n=int(m.sum()))
        gm = None if groups is None else groups[m]
        for tgt in ("CBF", "ATT"):
            tt = t[tgt][m]
            rr = dict(run=E.ci_metrics(tt, preds["run"][tgt][m], seed=1, groups=gm))
            for other in ("ref", "old"):
                if other in preds:
                    rr[f"{other}_metrics"] = E.metrics(tt, preds[other][tgt][m])
                    rr[f"vs_{other}"] = E.paired(tt, preds["run"][tgt][m], preds[other][tgt][m], seed=2, groups=gm)
            if bayes is not None:
                bm, bd = bayes[tgt][0][m], bayes[tgt][1][m]
                rr["bayes"] = dict(RMSE=E.metrics(tt, bm)["RMSE"], MAE=E.metrics(tt, bd)["MAE"])
                rr["gap"] = E.gaps(tt, preds["run"][tgt][m], bm, bd, seed=3)
                for other in ("ref", "old"):
                    if other in preds:
                        go = dict(RMSE=E.metrics(tt, preds[other][tgt][m])["RMSE"] - rr["bayes"]["RMSE"],
                                  MAE=E.metrics(tt, preds[other][tgt][m])["MAE"] - rr["bayes"]["MAE"])
                        rr[f"gap_{other}"] = go
                        rr[f"closure_vs_{other}"] = {x: E.closure(go[x], rr["gap"][x][0]) for x in ("RMSE", "MAE")}
            r[tgt] = rr
        out[sn] = r
    print(f"  {name}: {len(out)} strata", flush=True)
    return out


def mix_stats(net, cfg, d):
    """[E73] A3 output statistics of the mixture head: component-1 exp(log CBF), mixture mean, mixture median."""
    k = cfg["k"]
    w = torch.tensor(sc.plds_of(k), device="cuda")
    c1, mean, med = [], [], []
    with torch.no_grad():
        for i in range(0, d["cbf"].numel(), 50_000):
            y, s = sc.inputs(d["ybar6"][i:i + 50_000], d["sig6"][i:i + 50_000], k, med_frac=cfg.get("eval_med_floor", 0.1))
            o = net(y, s, w, n_avg=torch.full((y.shape[0],), 4.0, device="cuda") if cfg.get("true_n", True) else 4.0)
            pw = torch.softmax(o["mix_logit"], 1)
            sd = o["mix_v"].sqrt()
            lo, hi = (o["mix_m"] - 6 * sd).min(1).values, (o["mix_m"] + 6 * sd).max(1).values
            for _ in range(40):                                         # bisection on the mixture CDF (log(CBF + 1) space)
                mid = 0.5 * (lo + hi)
                cdf = (pw * 0.5 * (1 + torch.erf((mid[:, None] - o["mix_m"]) / (sd * math.sqrt(2))))).sum(1)
                lo, hi = torch.where(cdf < 0.5, mid, lo), torch.where(cdf < 0.5, hi, mid)
            c1.append(o["cbf_c1"].float())
            mean.append(o["cbf"].float())
            med.append((torch.exp(0.5 * (lo + hi)) - 1).clamp(min=0).float())
    return {nm: torch.cat(v).double().cpu().numpy() for nm, v in (("comp1_exp_log", c1), ("mixture_mean", mean), ("mixture_median", med))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = (E.EXP / a.exp).resolve()
    rd = (E.EXP / a.ref).resolve()
    if (d / "results.json").exists() and not a.force:
        print("results.json exists: the test sets are evaluated once per experiment")
        return
    if not E.finished(d) or not E.finished(rd):
        raise SystemExit("experiment or reference not finished")
    t0 = time.time()
    f_run, cfg, nets = E.predictor(d)
    k = cfg["k"]
    P = dict(run=f_run, old=old_predictor(k))
    if rd != d:
        P["ref"] = E.predictor(rd)[0]
    res = dict(id=cfg["id"], name=cfg["name"], exp=d.name, ref=rd.name, config=cfg, k=k, sets={})
    # training meta
    members = [E.EXP / m for m in cfg["ensemble"]] if "ensemble" in cfg else [d]
    metas = [json.loads((m / "ckpt" / "meta.json").read_text()) for m in members]
    res["params"] = sum(sum(p.numel() for p in n.parameters()) for n in nets)
    res["train_time_s"] = sum(m.get("train_time_s") or 0 for m in metas)
    res["epochs"] = [(m.get("epochs_run"), m.get("best_epoch"), m.get("stop")) for m in metas]
    sets = E.load_e06_sets()
    for sname, dd in sets.items():
        t = dict(CBF=dd["cbf"].double().cpu().numpy(), ATT=dd["att"].double().cpu().numpy())
        bp = E.e06_preds(sname, k)
        preds = {nm: dict(zip(("CBF", "ATT"), f(dd))) for nm, f in P.items()}
        res["sets"][sname] = evaluate_set(sname, t, preds, dict(CBF=(bp["mc"], bp["dc"]), ATT=(bp["ma"], bp["da"])),
                                          sname == "test_signal", dd["snr"].double().cpu().numpy())
        if sname == "test_signal" and cfg.get("abl", {}).get("cbf_mix"):
            ms = mix_stats(nets[0], cfg, dd)
            res["mix_stats"] = {nm: dict(metrics=E.metrics(t["CBF"], v), gap_RMSE=E.metrics(t["CBF"], v)["RMSE"] - E.metrics(t["CBF"], bp["mc"])["RMSE"],
                                         gap_MAE=E.metrics(t["CBF"], v)["MAE"] - E.metrics(t["CBF"], bp["dc"])["MAE"]) for nm, v in ms.items()}
    tsn = sc.load_signal_set("test_snr_signal")
    sel = torch.nonzero(tsn["level"].round().long() == 0)[:50_000, 0]
    dd = {x: tsn[x][sel] for x in ("ybar6", "sig6", "cbf", "att")}
    del tsn
    t = dict(CBF=dd["cbf"].double().cpu().numpy(), ATT=dd["att"].double().cpu().numpy())
    preds = {nm: dict(zip(("CBF", "ATT"), f(dd))) for nm, f in P.items()}
    res["sets"]["noise_free"] = evaluate_set("noise_free", t, preds, None, False)
    # test_voxels
    acc = {nm: dict(CBF=[], ATT=[]) for nm in P}
    tv = dict(CBF=[], ATT=[], snr=[], patch=[])
    for ip, vx in enumerate(voxel_set()):
        b = vx["base"].cpu().numpy()
        for nm, f in P.items():
            c, a_ = f(vx)
            acc[nm]["CBF"].append(c[b])
            acc[nm]["ATT"].append(a_[b])
        tv["CBF"].append(vx["cbf"].double().cpu().numpy()[b])
        tv["ATT"].append(vx["att"].double().cpu().numpy()[b])
        tv["snr"].append(vx["snr"].double().cpu().numpy()[b])
        tv["patch"].append(np.full(int(b.sum()), ip))
    tv = {x: np.concatenate(v) for x, v in tv.items()}
    preds = {nm: {x: np.concatenate(v) for x, v in dd_.items()} for nm, dd_ in acc.items()}
    res["sets"]["test_voxels"] = evaluate_set("test_voxels", tv, preds, None, False, tv["snr"], VOX_SNR, groups=tv["patch"])
    # inference time (run model, 100k test_signal x 5)
    X = sets["test_signal"]
    torch.cuda.synchronize()
    t1 = time.time()
    for _ in range(5):
        f_run(X)
    torch.cuda.synchronize()
    res["infer_s_per_1M"] = (time.time() - t1) / (5 * X["cbf"].numel()) * 1e6
    ts = res["sets"]["test_signal"]["all"]
    if k == 3:
        ok_c = ts["CBF"]["run"]["RMSE"][0] <= SUCCESS["CBF_RMSE"] and ts["CBF"]["run"]["MAE"][0] <= SUCCESS["CBF_MAE"]
        att_ok = True
        if "vs_ref" in ts["ATT"]:
            for x in ("RMSE", "MAE"):
                dv, lo, hi = ts["ATT"]["vs_ref"][x]
                att_ok &= dv <= (hi - lo) / 2
        res["success"] = dict(cbf=bool(ok_c), att_not_worse=bool(att_ok), met=bool(ok_c and att_ok), thresholds=SUCCESS)
    res["eval_time_s"] = time.time() - t0
    (d / "results.json").write_text(json.dumps(res, indent=1))
    (d / "results.md").write_text(report(res), encoding="utf-8")
    print(report(res))


def report(res):
    L = [f"# {res['id']} {res['name']} — test evaluation, KIRA signal benchmark, PLD{res['k']} (reference {res['ref']})", "",
         f"Params {res['params']:,}; training {res['train_time_s'] / 60:.1f} min (epochs run, best, stop: {res['epochs']}); "
         f"inference {res['infer_s_per_1M']:.2f} s per 1M signals.", ""]
    if "success" in res:
        s = res["success"]
        L += [f"**Success criterion** (test_signal CBF RMSE ≤ {s['thresholds']['CBF_RMSE']}, CBF MAE ≤ {s['thresholds']['CBF_MAE']}, ATT not worse "
              f"than the reference beyond its CI half-width): CBF {'met' if s['cbf'] else 'not met'}; ATT {'ok' if s['att_not_worse'] else 'worse'} "
              f"→ **{'MET' if s['met'] else 'NOT MET'}**.", ""]
    L += ["## Overall per set (95 % CI)", "",
          "| Set | CBF RMSE | CBF MAE | CBF bias | CBF CCC | ATT RMSE | ATT MAE | ATT bias | ATT CCC |", "|---|---|---|---|---|---|---|---|---|"]
    for sn, r in res["sets"].items():
        c, a = r["all"]["CBF"]["run"], r["all"]["ATT"]["run"]
        L.append(f"| {sn} | {E.fmt_ci(c['RMSE'], 3)} | {E.fmt_ci(c['MAE'], 3)} | {c['Bias'][0]:+.3f} | {c['CCC'][0]:.4f} | "
                 f"{E.fmt_ci(a['RMSE'], 4)} | {E.fmt_ci(a['MAE'], 4)} | {a['Bias'][0]:+.4f} | {a['CCC'][0]:.4f} |")
    L += ["", "## Gap to the Bayes optimum and closure (RMSE vs posterior mean, MAE vs posterior median)", "",
          "| Set | Stratum | CBF RMSE gap | closure vs ref / old | CBF MAE gap | closure vs ref / old | ATT RMSE gap | closure vs ref / old | ATT MAE gap | closure vs ref / old |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sn, rs in res["sets"].items():
        for st, r in rs.items():
            if "gap" not in r["CBF"] or (sn != "test_signal" and st != "all"):
                continue
            cells = []
            for tgt in ("CBF", "ATT"):
                for x in ("RMSE", "MAE"):
                    rr = r[tgt]
                    cr = rr.get("closure_vs_ref", {}).get(x)
                    co = rr["closure_vs_old"][x]
                    cells += [E.fmt_ci(rr["gap"][x], 3 if tgt == "CBF" else 4, True),
                              f"{'–' if cr is None else f'{100 * cr:+.0f} %'} / {100 * co:+.0f} %"]
            L.append(f"| {sn} | {st} | " + " | ".join(cells) + " |")
    if any("vs_ref" in r["all"]["CBF"] for r in res["sets"].values()):
        L += ["", f"## Paired difference vs {res['ref']} (this − ref, 95 % CI)", "",
              "| Set | Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |", "|---|---|---|---|---|---|"]
        for sn, rs in res["sets"].items():
            for st, r in rs.items():
                if sn not in ("test_signal", "test_voxels") and st != "all":
                    continue
                L.append(f"| {sn} | {st} | " + " | ".join(E.fmt_ci(r[t]["vs_ref"][x], 3 if t == "CBF" else 4, True)
                                                          for t in ("CBF", "ATT") for x in ("RMSE", "MAE")) + " |")
    L += ["", "## Strata (test_signal and test_voxels): this model (old KIRA-S in brackets)", "",
          "| Set | Stratum | n | CBF RMSE | CBF MAE | CBF bias | ATT RMSE | ATT MAE | ATT bias |", "|---|---|---|---|---|---|---|---|---|"]
    for sn in ("test_signal", "test_voxels"):
        for st, r in res["sets"][sn].items():
            c, a, co, ao = r["CBF"]["run"], r["ATT"]["run"], r["CBF"]["old_metrics"], r["ATT"]["old_metrics"]
            L.append(f"| {sn} | {st} | {r['n']} | {c['RMSE'][0]:.3f} ({co['RMSE']:.3f}) | {c['MAE'][0]:.3f} ({co['MAE']:.3f}) | "
                     f"{c['Bias'][0]:+.3f} ({co['Bias']:+.3f}) | {a['RMSE'][0]:.4f} ({ao['RMSE']:.4f}) | {a['MAE'][0]:.4f} ({ao['MAE']:.4f}) | "
                     f"{a['Bias'][0]:+.4f} ({ao['Bias']:+.4f}) |")
    if "mix_stats" in res:
        L += ["", "## E73 output statistics (test_signal, CBF)", "", "| Statistic | RMSE | MAE | bias | gap RMSE | gap MAE |", "|---|---|---|---|---|---|"]
        for nm, r in res["mix_stats"].items():
            L.append(f"| {nm} | {r['metrics']['RMSE']:.3f} | {r['metrics']['MAE']:.3f} | {r['metrics']['Bias']:+.3f} | {r['gap_RMSE']:+.3f} | {r['gap_MAE']:+.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
