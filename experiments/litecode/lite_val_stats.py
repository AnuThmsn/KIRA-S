"""Evaluation-only check on VAL (never test): CBF point statistic of the KIRA-Lite log-CBF mixture.
  (a) mixture mean   sum_r w_r exp(m_r + v_r / 2)          (current o['cbf'])
  (b) mixture median exp(median of the log-CBF mixture)     (bisection on the mixture CDF, 60 steps)
  (c) exp(sum_r w_r m_r)                                     (exp of the mixture mean of log CBF)
Per val SNR bin (2-5, 5-10, 10-20, 20-40, 40-60) and all: RMSE, MAE, bias; paired 95 % block-bootstrap CIs vs (a).
Inputs as the test evaluation (sigma_hat floor 0.1 x median, descriptor N = 4); val = data/signal/val (200k, N = 4).
Decision rule (fixed before looking): (b) or (c) is chosen if its paired RMSE difference vs (a) at SNR 2-5 has a CI
entirely < 0 and in no bin above SNR 5 its CI is entirely > 0; if both qualify, the one with the lower SNR 2-5 RMSE.
Usage: python experiments/litecode/lite_val_stats.py E120_lite  -> <exp>/val_point_stats.json / .md"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

sys.path.insert(0, str(HERE.parent / "e7code"))
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import e7lib as E  # noqa: E402
import sig_common as sc  # noqa: E402

STATS = {"a": "mixture mean (current)", "b": "mixture median", "c": "exp(sum w m)"}


def point_stats(o, iters=60):
    """dict a / b / c of CBF point estimates from the log-CBF mixture outputs."""
    mm, vv = o["mix_m"], o["mix_v"]
    pw = torch.softmax(o["mix_logit"], 1)
    sd = vv.sqrt()
    lo, hi = (mm - 8 * sd).min(1).values, (mm + 8 * sd).max(1).values
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        cdf = (pw * 0.5 * (1 + torch.erf((mid[:, None] - mm) / (sd * math.sqrt(2))))).sum(1)
        lo, hi = torch.where(cdf < 0.5, mid, lo), torch.where(cdf < 0.5, hi, mid)
    return dict(a=o["cbf"], b=torch.exp(0.5 * (lo + hi)), c=torch.exp((pw * mm).sum(1)))


@torch.no_grad()
def predict(net, d, med):
    w = torch.tensor(sc.plds_of(3), device="cuda")
    out = {k: [] for k in STATS}
    for i in range(0, d["cbf"].numel(), 50_000):
        y, s = sc.inputs(d["ybar6"][i:i + 50_000], d["sig6"][i:i + 50_000], 3, med_frac=med)
        ps = point_stats(net(y, s, w))
        for k in out:
            out[k].append(ps[k].double())
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def decide(r):
    ok = {}
    for k in ("b", "c"):
        lo_bin = r["snr2-5"][k]["vs_a"]["RMSE"]
        better = lo_bin[2] < 0
        worse_above = [b for b in ("snr5-10", "snr10-20", "snr20-40", "snr40-60") if r[b][k]["vs_a"]["RMSE"][1] > 0]
        ok[k] = dict(better_2_5=bool(better), worse_bins_above_5=worse_above, qualifies=bool(better and not worse_above))
    q = [k for k in ok if ok[k]["qualifies"]]
    chosen = min(q, key=lambda k: r["snr2-5"][k]["RMSE"]) if q else "a"
    return ok, chosen


def main():
    exp = sys.argv[1]
    d = (E.EXP / exp).resolve()
    cfg = E.load_cfg(d)
    net = LM.KiraLite(**cfg.get("model", {})).cuda().eval()
    common.load_weights(net, d / "ckpt" / "best.pt")
    val = sc.load_signal_set("val", "cuda")
    med = cfg.get("eval_med_floor", 0.1)
    P = predict(net, val, med)
    t = val["cbf"].double().cpu().numpy()
    snr = val["snr"].double().cpu().numpy()
    st = {"all": np.ones(t.size, bool), **{nm: (snr >= lo) & (snr < hi) for nm, lo, hi in E.SNR_BINS}}
    r = {}
    for sn, m in st.items():
        r[sn] = {"n": int(m.sum())}
        for k in STATS:
            mt = E.metrics(t[m], P[k][m])
            r[sn][k] = dict(RMSE=mt["RMSE"], MAE=mt["MAE"], Bias=mt["Bias"])
            if k != "a":
                pr = E.paired(t[m], P[k][m], P["a"][m], seed=5)
                r[sn][k]["vs_a"] = dict(RMSE=pr["RMSE"], MAE=pr["MAE"])
    ok, chosen = decide(r)
    res = dict(exp=exp, set="val (200k, N = 4, SNR log-U 2-60)", sigma_floor_med=med, stats=STATS, strata=r, rule=ok, chosen=chosen)
    (d / "val_point_stats.json").write_text(json.dumps(res, indent=1))
    L = [f"Val-only check ({exp} best checkpoint; val 200k, inputs as the test evaluation). CBF point statistic: (a) {STATS['a']}, "
         f"(b) {STATS['b']}, (c) {STATS['c']}. Paired differences vs (a) with 95 % block-bootstrap CIs.", "",
         "| Val SNR bin | n | RMSE a | RMSE b (b − a) | RMSE c (c − a) | MAE a | MAE b (b − a) | MAE c (c − a) | bias a | bias b | bias c |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"  # noqa: E731
    for sn, q in r.items():
        L.append(f"| {sn} | {q['n']} | {q['a']['RMSE']:.3f} | {q['b']['RMSE']:.3f} ({f(q['b']['vs_a']['RMSE'])}) | {q['c']['RMSE']:.3f} "
                 f"({f(q['c']['vs_a']['RMSE'])}) | {q['a']['MAE']:.3f} | {q['b']['MAE']:.3f} ({f(q['b']['vs_a']['MAE'])}) | {q['c']['MAE']:.3f} "
                 f"({f(q['c']['vs_a']['MAE'])}) | {q['a']['Bias']:+.3f} | {q['b']['Bias']:+.3f} | {q['c']['Bias']:+.3f} |")
    L += ["", "Rule (fixed before looking): a statistic is chosen if its SNR 2–5 RMSE difference vs (a) has a CI entirely < 0 and "
          "no bin above SNR 5 has a CI entirely > 0. " + "; ".join(
              f"({k}): better at 2–5 {v['better_2_5']}, worse above 5 in {v['worse_bins_above_5'] or 'none'}" for k, v in ok.items())
          + f" → **chosen: ({chosen}) {STATS[chosen]}**."]
    (d / "val_point_stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
