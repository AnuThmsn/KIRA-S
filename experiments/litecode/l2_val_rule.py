"""KIRA-Lite L2 decision rule on VALIDATION (fixed in each README before any val result):
a variant is kept over the reference (default L0 = E120_lite) if
  (1) CBF RMSE at SNR 2-5 is better with the paired 95 % CI entirely below 0, and
  (2) no val SNR bin above 5 (5-10, 10-20, 20-40, 40-60) has a CBF RMSE difference with the CI entirely above 0, and
  (3) ATT RMSE overall is not worse beyond the CI (paired CI not entirely above 0).
Val = data/signal/val (200k, N = 4), best checkpoints (selected on the mid-SNR val bands as in training), inputs as the
test evaluation (sigma_hat floor 0.1 x median), reported point CBF (mixture mean). Paired 95 % block-bootstrap CIs (e7lib).
Usage: python experiments/litecode/l2_val_rule.py E123_point_loss [--ref E120_lite] -> <exp>/val_rule.json / .md"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

sys.path.insert(0, str(HERE.parent / "e7code"))
import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import e7lib as E  # noqa: E402
import lite2_model as L2M  # noqa: E402
import sig_common as sc  # noqa: E402


@torch.no_grad()
def predict(exp, v):
    d = (E.EXP / exp).resolve()
    cfg = E.load_cfg(d)
    net = L2M.KiraLite2(**cfg.get("model", {})).cuda().eval()
    common.load_weights(net, d / "ckpt" / "best.pt")
    w = torch.tensor(sc.plds_of(3), device="cuda")
    c, a = [], []
    for i in range(0, v["cbf"].numel(), 50_000):
        y, s = sc.inputs(v["ybar6"][i:i + 50_000], v["sig6"][i:i + 50_000], 3, med_frac=cfg.get("eval_med_floor", 0.1))
        o = net(y, s, w)
        c.append(o["cbf"].double())
        a.append(o["att"].double())
    return torch.cat(c).cpu().numpy(), torch.cat(a).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--ref", default="E120_lite")
    a = ap.parse_args()
    v = sc.load_signal_set("val", "cuda")
    t, ta, snr = (v[k].double().cpu().numpy() for k in ("cbf", "att", "snr"))
    pc, pa = predict(a.exp, v)
    rc, ra = predict(a.ref, v)
    bins = {nm: (snr >= lo) & (snr < hi) for nm, lo, hi in E.SNR_BINS}
    bins["all"] = np.ones(t.size, bool)
    r = {}
    for b, m in bins.items():
        r[b] = dict(n=int(m.sum()), CBF=dict(run=E.metrics(t[m], pc[m]), ref=E.metrics(t[m], rc[m]), diff=E.paired(t[m], pc[m], rc[m], seed=21)),
                    ATT=dict(run=E.metrics(ta[m], pa[m]), ref=E.metrics(ta[m], ra[m]), diff=E.paired(ta[m], pa[m], ra[m], seed=22)))
    c1 = r["snr2-5"]["CBF"]["diff"]["RMSE"][2] < 0
    worse = [b for b in ("snr5-10", "snr10-20", "snr20-40", "snr40-60") if r[b]["CBF"]["diff"]["RMSE"][1] > 0]
    c3 = not (r["all"]["ATT"]["diff"]["RMSE"][1] > 0)
    keep = bool(c1 and not worse and c3)
    res = dict(exp=a.exp, ref=a.ref, strata=r, rule=dict(cbf_2_5_better=bool(c1), cbf_worse_bins_above_5=worse, att_not_worse=bool(c3)), kept=keep)
    out = (E.EXP / a.exp).resolve()
    (out / "val_rule.json").write_text(json.dumps(res, indent=1))
    f = lambda x, n: f"{x[0]:+.{n}f} [{x[1]:+.{n}f}, {x[2]:+.{n}f}]"  # noqa: E731
    L = [f"Val decision rule: {a.exp} vs {a.ref} (val 200k; paired 95 % CIs; this − ref).", "",
         "| Val SNR bin | n | CBF RMSE this | ref | diff | CBF bias this | ref | ATT RMSE this | ref | diff |", "|---|---|---|---|---|---|---|---|---|---|"]
    for b, q in r.items():
        L.append(f"| {b} | {q['n']} | {q['CBF']['run']['RMSE']:.3f} | {q['CBF']['ref']['RMSE']:.3f} | {f(q['CBF']['diff']['RMSE'], 3)} | "
                 f"{q['CBF']['run']['Bias']:+.3f} | {q['CBF']['ref']['Bias']:+.3f} | {q['ATT']['run']['RMSE']:.4f} | {q['ATT']['ref']['RMSE']:.4f} | {f(q['ATT']['diff']['RMSE'], 4)} |")
    L += ["", f"(1) CBF SNR 2–5 better (CI < 0): {c1}; (2) bins above SNR 5 worse (CI > 0): {worse or 'none'}; (3) ATT overall not worse: {c3} "
          f"→ **{'KEPT' if keep else 'NOT KEPT'}**."]
    (out / "val_rule.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
