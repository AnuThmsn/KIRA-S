"""Evaluate a finished Stage-2/3 experiment on KIRA's signal benchmark (once), on the E06 signals:
the first 100,000 of test_signal (SNR log-U 2-60) and the first 50,000 of each test_snr_signal level 10-50.
Headline levels: SNR 10 and 20 (KIRA's test levels; there is no SNR-15 level). Reports RMSE / MAE / CCC / bias,
paired differences vs a reference experiment (95 % block bootstrap, blocks of 1,000 signals, 2,000 resamples) and the
gap to the E06 Bayes optimum (RMSE vs posterior mean, MAE vs posterior median), per ATT band too.
Usage: python experiments/kscode/ks_eval.py EXP_DIR [--ref REF_DIR] [--oracle] [--force]
--oracle (evaluation only): true ATT and true regime probabilities into the CBF head g (written to results_oracle.*)."""
import ks_model as KM  # noqa: I001

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import common
import sig_common as sc

sys.path.insert(0, str(KM.ROOT / "experiments" / "bmcode"))
import bm_eval as BE  # noqa: E402
import ks_train as KT  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
E06 = KM.ROOT / "experiments" / "E06_bayes_kira"
SETS = ["test_signal", "snr10", "snr20", "snr30", "snr40", "snr50"]
HEAD = ["snr10", "snr20"]


def load_sets():
    import bayes_kira as BK                        # same subsets as E06
    out = {}
    t = sc.load_signal_set("test_signal")
    out["test_signal"] = {k: t[k][:BK.N_SIG] for k in ("ybar6", "sig6", "cbf", "att")}
    t = sc.load_signal_set("test_snr_signal")
    lev = t["level"].round().long()
    for ln, li in BK.LEVELS.items():
        sel = torch.nonzero(lev == li)[:BK.N_LEV, 0]
        out[f"snr{ln}"] = {k: t[k][sel] for k in ("ybar6", "sig6", "cbf", "att")}
    return out


@torch.no_grad()
def predict(net, cfg, d, oracle=False):
    k = cfg["k"]
    w = torch.tensor(sc.plds_of(k), device="cuda")
    cb, at = [], []
    for i in range(0, d["cbf"].numel(), 50_000):
        y, s = sc.inputs(d["ybar6"][i:i + 50_000], d["sig6"][i:i + 50_000], k, med_frac=cfg.get("eval_med_floor", cfg.get("sig_med_floor", 0.1)))
        if cfg.get("sigma_pool"):                          # [E71a]
            s = KT.pool_sig(s)
        n =torch.full((y.shape[0],), 4.0, device="cuda") if cfg.get("true_n", True) else 4.0
        orc = None
        if oracle:
            att = d["att"][i:i + 50_000]
            reg = sc.regime(att, sc.plds_of(k))
            orc = dict(att=att, pi=torch.nn.functional.one_hot(reg, 3).float())
        o = net(y, s, w, n_avg=n, oracle=orc)
        pc = o["cbf"]
        if cfg.get("point_cbf") == "mix_median":          # [E73 family] median of the CBF mixture
            pc = mix_median(o)
        if cfg.get("point_cbf") == "mean_log1p":
            import losses as L
            m, v = L.log1p_cbf_moments(o)
            pc = torch.exp(m + 0.5 * v) - 1.0
        cb.append(pc.float())
        at.append(o["att"].float())
    return torch.cat(cb).cpu().numpy(), torch.cat(at).cpu().numpy()


def mix_median(o, iters=40):
    """Median of the 2-component Gaussian mixture on log(CBF + 1) (bisection on the mixture CDF) -> CBF."""
    import math
    pw = torch.softmax(o["mix_logit"], 1)
    sd = o["mix_v"].sqrt()
    lo, hi = (o["mix_m"] - 6 * sd).min(1).values, (o["mix_m"] + 6 * sd).max(1).values
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        cdf = (pw * 0.5 * (1 + torch.erf((mid[:, None] - o["mix_m"]) / (sd * math.sqrt(2))))).sum(1)
        lo, hi = torch.where(cdf < 0.5, mid, lo), torch.where(cdf < 0.5, hi, mid)
    return (torch.exp(0.5 * (lo + hi)) - 1).clamp(min=0)


def load_net(d, cfg):
    net = KT.make_net(cfg).cuda().eval()
    src = (d.parent / cfg["ckpt_from"]) if "ckpt_from" in cfg else d
    common.load_weights(net, src / "ckpt" / "best.pt")
    return net, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = Path(a.exp_dir).resolve()
    tag = "_oracle" if a.oracle else ""
    if (d / f"results{tag}.json").exists() and not a.force:
        print(f"results{tag}.json exists: the test set is evaluated once per experiment")
        return
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    net, src = load_net(d, cfg)
    if not (src / "ckpt" / "FINISHED").exists() and not (src / "FAILED").exists():
        raise SystemExit("experiment not finished")
    meta = json.loads((src / "ckpt" / "meta.json").read_text())
    sets = load_sets()
    ref = None
    if a.ref:
        rd = Path(a.ref).resolve()
        rcfg = yaml.safe_load((rd / "config.yaml").read_text())
        ref = (rd.name, *load_net(rd, rcfg)[:1], rcfg)
    k = cfg["k"]
    res = dict(id=cfg["id"], name=cfg["name"], config=cfg, oracle=a.oracle, params=sum(p.numel() for p in net.parameters()),
               epochs_run=meta.get("epochs_run"), best_epoch=meta.get("best_epoch"), stop=meta.get("stop"),
               train_time_s=meta.get("train_time_s"), failed=(src / "FAILED").exists(), ref=ref[0] if ref else None, sets={})
    t0 = time.time()
    for sname, s in sets.items():
        tc, ta = s["cbf"].cpu().numpy().astype(np.float64), s["att"].cpu().numpy().astype(np.float64)
        pc, pa = (x.astype(np.float64) for x in predict(net, cfg, s, a.oracle))
        with np.load(E06 / f"preds_{sname}_pld{k}.npz") as z:
            bm = {kk: z[kk].astype(np.float64) for kk in z.files}
        r = dict(CBF=BE.BL.B.calc_metrics(tc, pc), ATT=BE.BL.B.calc_metrics(ta, pa),
                 bayes=dict(CBF_mean=BE.BL.B.calc_metrics(tc, bm["mc"]), ATT_mean=BE.BL.B.calc_metrics(ta, bm["ma"]),
                            CBF_median=BE.BL.B.calc_metrics(tc, bm["dc"]), ATT_median=BE.BL.B.calc_metrics(ta, bm["da"])))
        r["gap"] = dict(CBF_RMSE=BE.boot(tc, pc, bm["mc"], seed=1)["RMSE"]["diff_ci"], CBF_MAE=BE.boot(tc, pc, bm["dc"], seed=2)["MAE"]["diff_ci"],
                        ATT_RMSE=BE.boot(ta, pa, bm["ma"], seed=3)["RMSE"]["diff_ci"], ATT_MAE=BE.boot(ta, pa, bm["da"], seed=4)["MAE"]["diff_ci"])
        if ref:
            rc, ra = (x.astype(np.float64) for x in predict(ref[1], ref[2], s))
            bc, ba = BE.boot(tc, pc, rc, seed=5), BE.boot(ta, pa, ra, seed=6)
            r["vs_ref"] = dict(CBF={m: bc[m]["diff_ci"] for m in bc}, ATT={m: ba[m]["diff_ci"] for m in ba},
                               ref_CBF=BE.BL.B.calc_metrics(tc, rc), ref_ATT=BE.BL.B.calc_metrics(ta, ra))
        b = sc.band(s["att"]).cpu().numpy()
        r["bands"] = {nm: dict(n=int((b == i).sum()), CBF=BE.BL.B.calc_metrics(tc[b == i], pc[b == i]),
                               ATT=BE.BL.B.calc_metrics(ta[b == i], pa[b == i]),
                               bayes_CBF_RMSE=BE.BL.B.calc_metrics(tc[b == i], bm["mc"][b == i])["RMSE"],
                               bayes_ATT_RMSE=BE.BL.B.calc_metrics(ta[b == i], bm["ma"][b == i])["RMSE"]) for i, nm in enumerate("ABC")}
        res["sets"][sname] = r
    X = sets["snr10"]
    torch.cuda.synchronize()
    t1 = time.time()
    for _ in range(20):
        predict(net, cfg, X)
    torch.cuda.synchronize()
    res["infer_s_per_1M"] = (time.time() - t1) / (20 * X["cbf"].numel()) * 1e6
    res["eval_time_s"] = time.time() - t0
    (d / f"results{tag}.json").write_text(json.dumps(res, indent=1))
    (d / f"results{tag}.md").write_text(report(res), encoding="utf-8")
    print(report(res))


def report(res):
    L = [f"# {res['id']} {res['name']}{' (ORACLE: true ATT / regime into g)' if res['oracle'] else ''}: KIRA signal benchmark, PLD{res['config']['k']}", ""]
    if res["failed"]:
        L += ["**FAILED (divergence rule v3); best checkpoint before failure.**", ""]
    L += [f"Params {res['params']:,}; epochs {res['epochs_run']} (best {res['best_epoch']}, {res['stop']}); training "
          f"{(res['train_time_s'] or 0) / 60:.1f} min; inference {res['infer_s_per_1M']:.2f} s per 1M signals.", "",
          "| Set | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE | ATT MAE | ATT CCC | ATT bias | Bayes CBF RMSE / MAE | Bayes ATT RMSE / MAE |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sn, r in res["sets"].items():
        c, a, b = r["CBF"], r["ATT"], r["bayes"]
        L.append(f"| {sn} | {c['RMSE']:.4f} | {c['MAE']:.4f} | {c['CCC']:.4f} | {c['Bias']:+.3f} | {a['RMSE']:.4f} | {a['MAE']:.4f} | "
                 f"{a['CCC']:.4f} | {a['Bias']:+.4f} | {b['CBF_mean']['RMSE']:.4f} / {b['CBF_median']['MAE']:.4f} | "
                 f"{b['ATT_mean']['RMSE']:.4f} / {b['ATT_median']['MAE']:.4f} |")
    L += ["", "## Gap to the E06 Bayes optimum (95 % CI; RMSE vs posterior mean, MAE vs posterior median)", "",
          "| Set | CBF RMSE gap | CBF MAE gap | ATT RMSE gap | ATT MAE gap |", "|---|---|---|---|---|"]
    for sn, r in res["sets"].items():
        L.append(f"| {sn} | " + " | ".join(f"[{r['gap'][x][0]:+.4f}, {r['gap'][x][1]:+.4f}]" for x in ("CBF_RMSE", "CBF_MAE", "ATT_RMSE", "ATT_MAE")) + " |")
    if res["ref"]:
        L += ["", f"## Paired difference vs {res['ref']} (this − ref, 95 % CI)", "",
              "| Set | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE | ATT MAE | ATT CCC |", "|---|---|---|---|---|---|---|"]
        for sn, r in res["sets"].items():
            v = r["vs_ref"]
            L.append(f"| {sn} | " + " | ".join(f"[{v[t][m][0]:+.4f}, {v[t][m][1]:+.4f}]" for t in ("CBF", "ATT") for m in ("RMSE", "MAE", "CCC")) + " |")
    L += ["", "## ATT bands (A < 1.525 s ≤ B ≤ 2.525 s < C), headline levels: RMSE (Bayes in brackets)", "",
          "| Set | Band | n | CBF RMSE | ATT RMSE |", "|---|---|---|---|---|"]
    for sn in HEAD:
        for bn, o in res["sets"][sn]["bands"].items():
            L.append(f"| {sn} | {bn} | {o['n']} | {o['CBF']['RMSE']:.4f} ({o['bayes_CBF_RMSE']:.4f}) | {o['ATT']['RMSE']:.4f} ({o['bayes_ATT_RMSE']:.4f}) |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.path.insert(0, str(E06))
    main()
