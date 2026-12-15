"""E05 (reference analysis, not a trained model): exact Bayes posterior-mean (MMSE) estimator for the s7 benchmark.

Prior = the benchmark's training distribution: CBF ~ U(0, 100), ATT ~ U(0.5, 3.0), SNR uniform over the 12 levels
(incl. noise-free). Likelihood = the benchmark noise model: X_k = Mc + Ml, two independent Rician magnitudes with
location S_k(CBF, ATT) and sigma = SIG_REF_SC / SNR. The SNR is NOT given to the estimator (marginalised), exactly the
information the DNN has. Posterior means of CBF and ATT minimise the expected squared error under this prior, so
their RMSE (averaged over the prior) is the lowest any estimator trained on this distribution can reach; on the
test grid it is a close practical floor.

Numerics: posterior on a 401 x 251 grid (CBF step 0.25, ATT step 0.01). The density of Mc + Ml is tabulated
for each SNR <= 100 by FFT convolution of two Rice densities (grid step sigma / 8); for SNR 200 / 500 / noise-free
a Gaussian approximation N(2 sqrt(S^2 + sigma^2), 2 sigma^2) is used (noise-free as sigma = 0.3, i.e. SNR ~ 1,100).
Usage: python experiments/E05_bayes_mmse/bayes_mmse.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bmcode"))
import bmlib as BL  # noqa: E402,I001  (envguard first)

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402
from scipy.special import i0e  # noqa: E402

import bm_eval as BE  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
B = BL.B
DEV = "cuda"
SMAX = 1000.0
LEVELS = B.SNR_VALUES


def rice_sum_table(sig):
    """log density of Mc + Ml on (nu grid, x grid), step h = sig / 8."""
    h = sig / 8.0
    nu = np.arange(0.0, SMAX + h, h)
    m = np.arange(0.0, SMAX + 10 * sig, h) + h / 2           # cell centres
    z = m[None, :] * nu[:, None] / sig ** 2
    pdf = (m[None, :] / sig ** 2) * np.exp(-(m[None, :] - nu[:, None]) ** 2 / (2 * sig ** 2)) * i0e(z)
    pdf /= pdf.sum(1, keepdims=True) * h                      # normalise each row on the grid
    conv = fftconvolve(pdf, pdf, axes=1) * h                  # density of the sum; x_j = (j + 1) h
    conv = np.clip(conv, 1e-300, None)
    return dict(kind="table", h=h, nnu=nu.size, nx=conv.shape[1],
                logT=torch.tensor(np.log(conv), dtype=torch.float32, device=DEV).reshape(-1))


def level_models():
    out = []
    for s in LEVELS:
        sig = 0.3 if np.isinf(s) else B.SIG_REF_SC / s
        out.append(rice_sum_table(sig) if (not np.isinf(s) and s <= 100) else dict(kind="gauss", sig=sig))
    return out


def theta_grid():
    c, a = np.meshgrid(np.linspace(0, 100, 401), np.linspace(0.5, 3.0, 251), indexing="ij")
    c, a = c.ravel(), a.ravel()
    S = B.signals(c, a) * B.SCALE
    return torch.tensor(c, device=DEV, dtype=torch.float32), torch.tensor(a, device=DEV, dtype=torch.float32), \
        torch.tensor(S, device=DEV, dtype=torch.float32)


@torch.no_grad()
def mmse(X, models, tc, ta, S, nb=24):
    """X [N, 4] -> posterior-mean CBF, ATT (SNR marginalised with prior 1/12)."""
    out_c, out_a, med_c, med_a = [], [], [], []
    gc_, ga_ = tc.reshape(401, 251)[:, 0], ta.reshape(401, 251)[0]
    Xt = torch.tensor(X, device=DEV, dtype=torch.float32)
    pre = []
    for md in models:
        if md["kind"] == "table":
            pre.append((torch.clamp(torch.round(S / md["h"]), 0, md["nnu"] - 1).long() * md["nx"]))   # [T, 4]
        else:
            pre.append(2.0 * torch.sqrt(S ** 2 + md["sig"] ** 2))
    for a in range(0, Xt.shape[0], nb):
        x = Xt[a:a + nb]                                                    # [n, 4]
        lls = []
        for md, p in zip(models, pre):
            if md["kind"] == "table":
                xi = torch.clamp(torch.round(x / md["h"]) - 1, 0, md["nx"] - 1).long()    # [n, 4]
                ll = md["logT"][p[None] + xi[:, None]].sum(-1)                           # [n, T]
            else:
                v = 2.0 * md["sig"] ** 2
                ll = (-(x[:, None] - p[None]) ** 2 / (2 * v) - 0.5 * np.log(2 * np.pi * v)).sum(-1)
            lls.append(ll)
        lp = torch.logsumexp(torch.stack(lls), 0)                           # [n, T]  (equal SNR prior)
        w = torch.softmax(lp, 1)
        out_c.append((w * tc[None]).sum(1).cpu().numpy())
        out_a.append((w * ta[None]).sum(1).cpu().numpy())
        w3 = w.reshape(-1, 401, 251)
        med_c.append(_median(w3.sum(2), gc_))
        med_a.append(_median(w3.sum(1), ga_))
    MED.update(cbf=np.concatenate(med_c), att=np.concatenate(med_a))
    return np.concatenate(out_c), np.concatenate(out_a)


MED: dict = {}


def _median(pm, grid):
    """Posterior median from a marginal pmf on a grid (linear interpolation of the CDF): optimal for MAE."""
    cdf = pm.cumsum(1)
    i = torch.searchsorted(cdf, torch.full((cdf.shape[0], 1), 0.5, device=cdf.device)).clamp(1, grid.numel() - 1)
    c0, c1 = cdf.gather(1, i - 1)[:, 0], cdf.gather(1, i)[:, 0]
    g0, g1 = grid[i[:, 0] - 1], grid[i[:, 0]]
    return (g0 + (0.5 - c0) / (c1 - c0).clamp(min=1e-12) * (g1 - g0)).cpu().numpy()


def main():
    t0 = time.time()
    models = level_models()
    tc, ta, S = theta_grid()
    sets, gc, ga = B.grid_test_sets(123, repeats=BE.R)
    n0 = gc.size // BE.R
    with np.load(BE.CACHE) as z:
        gp = {float(k[2:]): (z[k][0], z[k][1]) for k in z.files}
    res = dict(snr={})
    for snr, X in sets.items():
        Xs = X if snr in (10.0, 15.0) else X[:n0]                         # all realisations only where CIs are reported
        pc, pa = mmse(Xs, models, tc, ta, S)
        np.savez(HERE / f"preds_snr{snr}.npz", cbf=pc, att=pa)
        np.savez(HERE / f"preds_median_snr{snr}.npz", cbf=MED["cbf"], att=MED["att"])
        key = "inf" if np.isinf(snr) else str(int(snr))
        r = {}
        for tgt, ti, p, j in (("CBF", gc, pc, 0), ("ATT", ga, pa, 1)):
            pm = MED["cbf" if j == 0 else "att"]
            r[tgt] = dict(table_protocol=B.calc_metrics(ti[:n0], p[:n0]), dnn_g_table_protocol=B.calc_metrics(ti[:n0], gp[snr][j][:n0]),
                          median_table_protocol=B.calc_metrics(ti[:n0], pm[:n0]))
            if snr in (10.0, 15.0):
                r[tgt]["pooled"] = B.calc_metrics(ti, p)
                r[tgt]["median_pooled"] = B.calc_metrics(ti, pm)
                r[tgt]["dnn_g_pooled"] = B.calc_metrics(ti, gp[snr][j])
                r[tgt]["boot_vs_dnn_g"] = BE.boot(ti.astype(np.float64), p.astype(np.float64), gp[snr][j].astype(np.float64), seed=int(snr))
        res["snr"][key] = r
        print(f"SNR {key}: CBF RMSE {r['CBF']['table_protocol']['RMSE']:.4f} (DNN-G {r['CBF']['dnn_g_table_protocol']['RMSE']:.4f})  "
              f"ATT RMSE {r['ATT']['table_protocol']['RMSE']:.4f} (DNN-G {r['ATT']['dnn_g_table_protocol']['RMSE']:.4f})  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    res["time_s"] = time.time() - t0
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    L = ["# E05 Bayes MMSE reference (exact posterior mean, SNR not given) on the seed-123 grid", "",
         "| SNR | Model | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE | ATT MAE | ATT CCC | ATT bias |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("10", "15"):
        t = BE.TABLE_DNN[int(s)]
        L.append(f"| {s} | table DNN row | {t['CBF_RMSE']} | {t['CBF_MAE']} | {t['CBF_CCC']} | – | {t['ATT_RMSE']} | {t['ATT_MAE']} | {t['ATT_CCC']} | – |")
        for lab, k in (("DNN-G", "dnn_g_table_protocol"), ("Bayes posterior mean (RMSE-optimal)", "table_protocol"),
                       ("Bayes posterior median (MAE-optimal)", "median_table_protocol")):
            c, a_ = res["snr"][s]["CBF"][k], res["snr"][s]["ATT"][k]
            L.append(f"| {s} | {lab} | {c['RMSE']:.4f} | {c['MAE']:.4f} | {c['CCC']:.4f} | {c['Bias']:+.3f} | {a_['RMSE']:.4f} | "
                     f"{a_['MAE']:.4f} | {a_['CCC']:.4f} | {a_['Bias']:+.4f} |")
    L += ["", "Paired difference Bayes − DNN-G, 20 realisations (95 % block-bootstrap CI):", ""]
    for s in ("10", "15"):
        for tgt in ("CBF", "ATT"):
            b = res["snr"][s][tgt]["boot_vs_dnn_g"]
            L.append(f"- SNR {s} {tgt}: RMSE {res['snr'][s][tgt]['pooled']['RMSE']:.4f} vs {res['snr'][s][tgt]['dnn_g_pooled']['RMSE']:.4f}, "
                     f"diff [{b['RMSE']['diff_ci'][0]:+.4f}, {b['RMSE']['diff_ci'][1]:+.4f}]; MAE diff [{b['MAE']['diff_ci'][0]:+.4f}, {b['MAE']['diff_ci'][1]:+.4f}]")
    L += ["", "| SNR | CBF RMSE Bayes | CBF RMSE DNN-G | ATT RMSE Bayes | ATT RMSE DNN-G |", "|---|---|---|---|---|"]
    for s, r in res["snr"].items():
        L.append(f"| {s} | {r['CBF']['table_protocol']['RMSE']:.4f} | {r['CBF']['dnn_g_table_protocol']['RMSE']:.4f} | "
                 f"{r['ATT']['table_protocol']['RMSE']:.4f} | {r['ATT']['dnn_g_table_protocol']['RMSE']:.4f} |")
    (HERE / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
