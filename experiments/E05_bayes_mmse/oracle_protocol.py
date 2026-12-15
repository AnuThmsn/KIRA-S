"""E05b: strict lower bound for the SNR-table protocol. Bayes posterior mean AND median with the test protocol known:
SNR fixed at the test level (no marginalisation) and prior CBF ~ U(10, 100), ATT ~ U(0.5, 3.0) (the grid's range).
No estimator can have lower expected RMSE (posterior mean) / MAE (posterior median) on signals drawn this way; the
2,392-point grid is a near-uniform sample of that prior. Writes oracle_protocol.{json,md}."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bayes_mmse as BM  # noqa: E402,I001

import json  # noqa: E402

import numpy as np  # noqa: E402

B = BM.B


def main():
    tc, ta, S = BM.theta_grid()
    keep = tc >= 10.0 - 1e-6
    tc, ta, S = tc[keep], ta[keep], S[keep]
    sets, gc, ga = B.grid_test_sets(123, repeats=BM.BE.R)
    n0 = gc.size // BM.BE.R
    res = {}
    for snr in (10, 15):
        md = [BM.rice_sum_table(B.SIG_REF_SC / snr)]
        X = sets[float(snr)]
        pc, pa = mmse_sub(X, md, tc, ta, S)
        out = {}
        for lab, c, a in (("mean", pc, pa), ("median", BM.MED["cbf"], BM.MED["att"])):
            rc = [np.sqrt(np.mean((c[r * n0:(r + 1) * n0] - gc[:n0]) ** 2)) for r in range(BM.BE.R)]
            out[lab] = dict(CBF=B.calc_metrics(gc[:n0], c[:n0]), ATT=B.calc_metrics(ga[:n0], a[:n0]),
                            CBF_pooled=B.calc_metrics(gc, c), ATT_pooled=B.calc_metrics(ga, a),
                            CBF_RMSE_per_realisation=[float(v) for v in rc])
        res[str(snr)] = out
    (HERE / "oracle_protocol.json").write_text(json.dumps(res, indent=1))
    L = ["# E05b: strict bound for the table protocol (SNR known, prior CBF 10-100)", "",
         "| SNR | Estimator | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE | ATT MAE | ATT CCC | CBF RMSE over 20 realisations (min–max) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s, out in res.items():
        t = BM.BE.TABLE_DNN[int(s)]
        L.append(f"| {s} | table DNN row | {t['CBF_RMSE']} | {t['CBF_MAE']} | {t['CBF_CCC']} | {t['ATT_RMSE']} | {t['ATT_MAE']} | {t['ATT_CCC']} | – |")
        for lab, o in out.items():
            c, a = o["CBF"], o["ATT"]
            L.append(f"| {s} | oracle-protocol posterior {lab} | {c['RMSE']:.4f} | {c['MAE']:.4f} | {c['CCC']:.4f} | {a['RMSE']:.4f} | "
                     f"{a['MAE']:.4f} | {a['CCC']:.4f} | {min(o['CBF_RMSE_per_realisation']):.3f}–{max(o['CBF_RMSE_per_realisation']):.3f} |")
    (HERE / "oracle_protocol.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def mmse_sub(X, models, tc, ta, S):
    """BM.mmse on a CBF-restricted grid (the median reshape assumes the full 401 x 251 grid, so recompute here)."""
    import torch
    BM.MED.clear()
    Xt = torch.tensor(X, device=BM.DEV, dtype=torch.float32)
    md = models[0]
    p = torch.clamp(torch.round(S / md["h"]), 0, md["nnu"] - 1).long() * md["nx"]
    nc = int(tc.numel() // 251)
    gc_, ga_ = tc.reshape(nc, 251)[:, 0], ta.reshape(nc, 251)[0]
    oc, oa, mc, ma = [], [], [], []
    with torch.no_grad():
        for a in range(0, Xt.shape[0], 24):
            x = Xt[a:a + 24]
            xi = torch.clamp(torch.round(x / md["h"]) - 1, 0, md["nx"] - 1).long()
            w = torch.softmax(md["logT"][p[None] + xi[:, None]].sum(-1), 1)
            oc.append((w * tc[None]).sum(1).cpu().numpy())
            oa.append((w * ta[None]).sum(1).cpu().numpy())
            w3 = w.reshape(-1, nc, 251)
            mc.append(BM._median(w3.sum(2), gc_))
            ma.append(BM._median(w3.sum(1), ga_))
    BM.MED.update(cbf=np.concatenate(mc), att=np.concatenate(ma))
    return np.concatenate(oc), np.concatenate(oa)


if __name__ == "__main__":
    main()
