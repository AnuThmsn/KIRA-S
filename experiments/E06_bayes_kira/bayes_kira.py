"""E06 (reference analysis): Bayes optimum on KIRA's own signal benchmark, PLD3 and PLD6, with the information
KIRA-S receives (ybar and sigma_hat per PLD, N = 4 averages; the SNR itself is not given).

Model (the KIRA signal generator, data/signal): ybar_k = mean over N = 4 averages of control-minus-label magnitude
differences. The control magnitude (1 - bs >= 0.02) is >> the channel noise, so each difference is Gaussian to a very
good approximation: ybar_k ~ N(S_k, sigma^2 / N) and (N - 1) N sigma_hat_k^2 / sigma^2 ~ chi2_{N-1}, independent,
with one sigma (= SD of a single-average PWI) shared by all PLDs of a signal. S_k = plain single-T1 Buxton (physics.buxton).
Prior: CBF/ATT = 2-D histogram of the 2,000,000 training truths (what KIRA-S was trained on; test truths come from
disjoint phantoms of the same generator) on a 601 x 281 grid (CBF 0-150 step 0.25, ATT 0.3-3.8 step 0.0125);
sigma log-uniform over the test range SNR 2-60 (sigma = snr_ref / SNR). sigma is integrated out analytically:
  p(data | theta) ∝ A^(-a) [P(a, A / s_min^2) - P(a, A / s_max^2)],  a = N K / 2,
  A = (N / 2) sum_k [(ybar_k - S_k)^2 + (N - 1) sigma_hat_k^2],  P = regularised lower incomplete gamma.
Outputs posterior mean (RMSE-optimal) and posterior median (MAE-optimal) of CBF and ATT.
Sets: first 100,000 signals of test_signal (SNR log-U 2-60) and the first 50,000 of each test_snr_signal level 10-50
(the noise-free level is skipped: sigma = 0 is outside the prior). KIRA-S3/6 and MLP-3/6 (best checkpoints, sigma_hat
floor 0.1 x median as in the reported signal table) are scored on the identical signals.
Usage: python experiments/E06_bayes_kira/bayes_kira.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code" / "signal"))
import sig_common as sc  # noqa: E402,I001  (envguard first)

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import physics as ph  # noqa: E402
import sig_model as SM  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments" / "bmcode"))
sys.stdout.reconfigure(encoding="utf-8")
DEV = "cuda"
N_AVG = 4
CG = torch.arange(601, device=DEV, dtype=torch.float32) * 0.25
AG = 0.3 + torch.arange(281, device=DEV, dtype=torch.float32) * 0.0125
LEVELS = {"10": 1, "20": 2, "30": 3, "40": 4, "50": 5}     # index into sc.LEVEL_NAMES
N_SIG, N_LEV = 100_000, 50_000


def prior():
    d = sc.DATA / "train"
    man = json.loads((d / "manifest.json").read_text())
    c, a = [], []
    for f in sorted(man["files"]):
        with np.load(d / f) as z:
            c.append(z["cbf"])
            a.append(z["att"])
    c, a = np.concatenate(c).astype(np.float64), np.concatenate(a).astype(np.float64)
    ic = np.clip(np.round(c / 0.25), 0, 600).astype(int)
    ia = np.clip(np.round((a - 0.3) / 0.0125), 0, 280).astype(int)
    h = np.zeros((601, 281))
    np.add.at(h, (ic, ia), 1.0)
    h += 1e-3 * h.sum() / h.size / 1e3                  # tiny floor: no hard zeros
    return torch.tensor(np.log(h / h.sum()), device=DEV, dtype=torch.float32).reshape(-1), int(c.size)


@torch.no_grad()
def bayes(y, s, w, logprior, chunk=24):
    """y, s [M, K] (raw sigma_hat), w [K] -> posterior mean / median of CBF, ATT."""
    K = w.numel()
    tc, ta = torch.meshgrid(CG, AG, indexing="ij")
    S = ph.buxton(tc.reshape(-1, 1), ta.reshape(-1, 1), w[None]).float()      # [T, K]
    ref = sc.snr_ref()
    smin, smax = ref / 60.0, ref / 2.0
    a = torch.tensor(N_AVG * K / 2.0, device=DEV, dtype=torch.float64)
    out = {k: [] for k in ("mc", "ma", "dc", "da")}
    for i in range(0, y.shape[0], chunk):
        yy, ss = y[i:i + chunk].float(), s[i:i + chunk].float()
        A = (N_AVG / 2.0) * (((yy[:, None] - S[None]) ** 2).sum(-1) + (N_AVG - 1) * (ss ** 2).sum(-1)[:, None])   # [n, T]
        A = A.double()
        win = (torch.special.gammainc(a, A / smin ** 2) - torch.special.gammainc(a, A / smax ** 2)).clamp(min=1e-300)
        lp = (-a * torch.log(A) + torch.log(win)).float() + logprior[None]
        wgt = torch.softmax(lp, 1)
        w3 = wgt.reshape(-1, 601, 281)
        pc, pa = w3.sum(2), w3.sum(1)
        out["mc"].append((pc * CG).sum(1))
        out["ma"].append((pa * AG).sum(1))
        out["dc"].append(_median(pc, CG))
        out["da"].append(_median(pa, AG))
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def _median(pm, grid):
    cdf = pm.cumsum(1)
    i = torch.searchsorted(cdf, torch.full((cdf.shape[0], 1), 0.5, device=cdf.device)).clamp(1, grid.numel() - 1)
    c0, c1 = cdf.gather(1, i - 1)[:, 0], cdf.gather(1, i)[:, 0]
    return grid[i[:, 0] - 1] + (0.5 - c0) / (c1 - c0).clamp(min=1e-12) * (grid[i[:, 0]] - grid[i[:, 0] - 1])


def nets():
    out = []
    for run, nm, k, kind in (("kiras3", "KIRA-S3", 3, "kiras"), ("kiras6", "KIRA-S6", 6, "kiras"),
                             ("mlp3", "MLP-3", 3, "mlp"), ("mlp6", "MLP-6", 6, "mlp")):
        net = (SM.KiraS() if kind == "kiras" else SM.MLP(k)).cuda().eval()
        common.load_weights(net, sc.CKPT / run / "best.pt")
        out.append((nm, k, net))
    return out


@torch.no_grad()
def net_pred(net, k, y6, s6):
    w = torch.tensor(sc.plds_of(k), device=DEV)
    cb, at = [], []
    for i in range(0, y6.shape[0], 100_000):
        y, s = sc.inputs(y6[i:i + 100_000], s6[i:i + 100_000], k, med_frac=0.1)
        o = net(y, s, w)
        cb.append(o["cbf"].float())
        at.append(o["att"].float())
    return torch.cat(cb).cpu().numpy(), torch.cat(at).cpu().numpy()


def metrics(t, p):
    import bench as B   # noqa: F401  (bmcode path) -> same calc_metrics as the s7 benchmark
    return B.calc_metrics(t, p)


def main():
    import bm_eval as BE
    t0 = time.time()
    logprior, n_prior = prior()
    sets = {}
    t = sc.load_signal_set("test_signal")
    sets["test_signal"] = {k: t[k][:N_SIG] for k in ("ybar6", "sig6", "cbf", "att")}
    t = sc.load_signal_set("test_snr_signal")
    lev = t["level"].round().long()
    for ln, li in LEVELS.items():
        sel = torch.nonzero(lev == li)[:N_LEV, 0]
        sets[f"snr{ln}"] = {k: t[k][sel] for k in ("ybar6", "sig6", "cbf", "att")}
    del t
    nn_ = nets()
    res = dict(n_prior=n_prior, sets={})
    for sname, d in sets.items():
        tc_, ta_ = d["cbf"].cpu().numpy(), d["att"].cpu().numpy()
        res["sets"][sname] = {}
        for k in (3, 6):
            idx = sc.IDX3 if k == 3 else list(range(6))
            w = torch.tensor(sc.plds_of(k), device=DEV)
            p = HERE / f"preds_{sname}_pld{k}.npz"
            if p.exists():
                with np.load(p) as z:
                    bp = {kk: z[kk] for kk in z.files}
            else:
                bp = bayes(d["ybar6"][:, idx], d["sig6"][:, idx], w, logprior)
                np.savez(p, **bp)
            r = dict(bayes_mean=dict(CBF=metrics(tc_, bp["mc"]), ATT=metrics(ta_, bp["ma"])),
                     bayes_median=dict(CBF=metrics(tc_, bp["dc"]), ATT=metrics(ta_, bp["da"])))
            for nm, kk, net in nn_:
                if kk != k:
                    continue
                pc, pa = net_pred(net, k, d["ybar6"], d["sig6"])
                r[nm] = dict(CBF=metrics(tc_, pc), ATT=metrics(ta_, pa))
                bmn = BE.boot(tc_.astype(np.float64), pc.astype(np.float64), bp["mc"].astype(np.float64), seed=1)
                bmd = BE.boot(tc_.astype(np.float64), pc.astype(np.float64), bp["dc"].astype(np.float64), seed=2)
                amn = BE.boot(ta_.astype(np.float64), pa.astype(np.float64), bp["ma"].astype(np.float64), seed=3)
                amd = BE.boot(ta_.astype(np.float64), pa.astype(np.float64), bp["da"].astype(np.float64), seed=4)
                r[nm]["gap"] = dict(CBF_RMSE=bmn["RMSE"]["diff_ci"], CBF_MAE=bmd["MAE"]["diff_ci"],
                                    ATT_RMSE=amn["RMSE"]["diff_ci"], ATT_MAE=amd["MAE"]["diff_ci"])
            res["sets"][sname][f"pld{k}"] = r
            print(f"{sname} PLD{k}: Bayes CBF RMSE {r['bayes_mean']['CBF']['RMSE']:.3f} MAE(med) {r['bayes_median']['CBF']['MAE']:.3f} | "
                  f"ATT RMSE {r['bayes_mean']['ATT']['RMSE']:.4f} MAE(med) {r['bayes_median']['ATT']['MAE']:.4f} | "
                  + " | ".join(f"{nm} {r[nm]['CBF']['RMSE']:.3f}/{r[nm]['CBF']['MAE']:.3f}/{r[nm]['ATT']['RMSE']:.4f}/{r[nm]['ATT']['MAE']:.4f}"
                               for nm in r if nm not in ("bayes_mean", "bayes_median")) + f"  [{time.time() - t0:.0f} s]", flush=True)
    res["time_s"] = time.time() - t0
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    L = ["# E06 Bayes optimum on KIRA's signal benchmark (information = ybar + sigma_hat, N = 4; SNR not given)", "",
         "RMSE gap vs the posterior mean, MAE gap vs the posterior median (paired, 95 % block-bootstrap CI, blocks of 1,000).", ""]
    for k in (3, 6):
        L += [f"## PLD{k}", "", "| Set | Model | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE | ATT MAE | ATT CCC | gap CBF RMSE | gap CBF MAE | gap ATT RMSE | gap ATT MAE |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for sname, rs in res["sets"].items():
            r = rs[f"pld{k}"]
            for nm, o in r.items():
                c, a_ = o["CBF"], o["ATT"]
                g = o.get("gap")
                gs = " | ".join(f"[{g[x][0]:+.4f}, {g[x][1]:+.4f}]" for x in ("CBF_RMSE", "CBF_MAE", "ATT_RMSE", "ATT_MAE")) if g else "– | – | – | –"
                L.append(f"| {sname} | {nm.replace('_', ' ')} | {c['RMSE']:.4f} | {c['MAE']:.4f} | {c['CCC']:.4f} | {a_['RMSE']:.4f} | "
                         f"{a_['MAE']:.4f} | {a_['CCC']:.4f} | {gs} |")
        L.append("")
    (HERE / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"done in {res['time_s'] / 60:.1f} min")


if __name__ == "__main__":
    main()
