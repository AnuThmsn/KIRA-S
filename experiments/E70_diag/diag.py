"""E70_diag (Stage A of the CBF-gap job): where is KIRA-S's gap to the Bayes optimum, and why? No training.

A0  Bayes optimum (E06 method) on the first 30,000 val signals, PLD3 and PLD6 -> bayes_val_pld{k}.npz (for val screens).
A1  Gap decomposition of KIRA-S3 / KIRA-S6 on the E06 test_signal subset (first 100,000): gap per SNR bin, ATT band,
    CBF range; MSE split into conditional bias^2 and within-cell variance (cells: CBF 5 x ATT 0.25 s x SNR bin) for
    the model and the posterior mean; share of the total CBF MSE gap per SNR bin.
A2  Noise-estimate effect (no retraining): sigma_hat inputs (a) per PLD as now, (b) pooled sqrt(mean_k sigma_hat_k^2)
    for every PLD, (c) oracle true sigma (= snr_ref / SNR / sqrt(N)); metrics, gap to Bayes and SD(s - s_true),
    s_true = log ||S_clean|| (equal weights: the true sigma is shared by all PLDs; CBF = 0 truths excluded).
A3  CBF output statistic: exp(log CBF) (current) vs log-normal mean exp(m + v/2) - 1 (log(CBF+1) moments), against the
    Bayes posterior mean (RMSE) and median (MAE).
A4  Calibration: SD of standardised errors per SNR bin, ATT (att - att_true) / sqrt(att_var) and CBF in log(CBF + 1)
    units, plus 90 % Gaussian coverage.
Inputs as the reported signal table / E06: sigma_hat floors 1e-4 ||y|| and 0.1 x median.
Usage: python experiments/E70_diag/diag.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e7code"))
import e7lib as E  # noqa: E402,I001  (envguard first)

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import bayes_kira as BK  # noqa: E402
import common  # noqa: E402
import losses as L  # noqa: E402
import physics as ph  # noqa: E402
import sig_common as sc  # noqa: E402
import sig_model as SM  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DEV = "cuda"
NETS = {3: "kiras3", 6: "kiras6"}


def a0_val_bayes(logprior):
    v = sc.load_signal_set("val")
    out = {}
    for k in (3, 6):
        p = HERE / f"bayes_val_pld{k}.npz"
        if p.exists():
            out[k] = "exists"
            continue
        idx = sc.IDX3 if k == 3 else list(range(6))
        t0 = time.time()
        bp = BK.bayes(v["ybar6"][:E.N_VAL_BAYES][:, idx], v["sig6"][:E.N_VAL_BAYES][:, idx], torch.tensor(sc.plds_of(k), device=DEV), logprior)
        np.savez(p, n=E.N_VAL_BAYES, **bp)
        out[k] = f"{time.time() - t0:.0f} s"
        print(f"A0 val Bayes PLD{k}: {out[k]}", flush=True)
    return out


@torch.no_grad()
def run(net, k, d, mode="a"):
    """mode a = per-PLD sigma_hat, b = pooled, c = oracle true sigma."""
    w = torch.tensor(sc.plds_of(k), device=DEV)
    ref = sc.snr_ref()
    keys = ("cbf", "att", "att_var", "log_cbf", "var_log_cbf", "s")
    acc = {x: [] for x in keys + ("mlog1p", "s_true")}
    for i in range(0, d["cbf"].numel(), 50_000):
        sl = slice(i, i + 50_000)
        y, s = sc.inputs(d["ybar6"][sl], d["sig6"][sl], k, med_frac=0.1)
        if mode == "b":
            s = torch.sqrt((s ** 2).mean(1, keepdim=True)).expand_as(s).contiguous()
        elif mode == "c":
            s = (ref / d["snr"][sl] / math.sqrt(BK.N_AVG))[:, None].expand_as(s).contiguous().float()
        o = net(y, s, w)
        for x in keys:
            acc[x].append(o[x].float())
        m, v = L.log1p_cbf_moments(o)
        acc["mlog1p"].append(torch.exp(m + 0.5 * v) - 1.0)
        clean = ph.buxton(d["cbf"][sl, None], d["att"][sl, None], w[None])
        acc["s_true"].append(torch.log(torch.linalg.vector_norm(clean.float(), dim=1)))
    return {x: torch.cat(v).double().cpu().numpy() for x, v in acc.items()}


def main():
    t0 = time.time()
    logprior, _ = BK.prior()
    res = dict(A0=a0_val_bayes(logprior))
    del logprior
    sets = E.load_e06_sets()
    d = sets["test_signal"]
    tc, ta, snr = (d[x].double().cpu().numpy() for x in ("cbf", "att", "snr"))
    st = E.strata(tc, ta, snr)
    cl = E.cells(tc, ta, snr)
    # noise-model check: E[sigma_hat^2] / sigma_true^2 (raw sigma_hat, PLD6)
    sig_true = sc.snr_ref() / d["snr"] / math.sqrt(BK.N_AVG)
    ratio = float(((d["sig6"].double() ** 2).mean(1) / sig_true.double() ** 2).mean())
    res["noise_check_mean_sigmahat2_over_sigma2"] = ratio
    print(f"noise check: mean sigma_hat^2 / sigma_true^2 = {ratio:.4f}", flush=True)
    res["A1"], res["A2"], res["A3"], res["A4"] = {}, {}, {}, {}
    for k, run_name in NETS.items():
        net = SM.KiraS().to(DEV).eval()
        common.load_weights(net, sc.CKPT / run_name / "best.pt")
        bp = E.e06_preds("test_signal", k)
        outs = {m: run(net, k, d, m) for m in ("a", "b", "c")}
        oa = outs["a"]
        # ---- A1
        a1 = {}
        dm_tot = {}
        for sn, m in st.items():
            r = dict(n=int(m.sum()))
            for tgt, t, p, bm, bd in (("CBF", tc, oa["cbf"], bp["mc"], bp["dc"]), ("ATT", ta, oa["att"], bp["ma"], bp["da"])):
                g = E.gaps(t[m], p[m], bm[m], bd[m], seed=11)
                cm, cb = E.cond_bias_var(t[m], p[m], cl[m]), E.cond_bias_var(t[m], bm[m], cl[m])
                r[tgt] = dict(model=E.metrics(t[m], p[m]), bayes_mean=E.metrics(t[m], bm[m]), bayes_median=E.metrics(t[m], bd[m]),
                              gap=g, dec_model=cm, dec_bayes=cb, d_mse=cm["mse"] - cb["mse"], d_bias2=cm["bias2"] - cb["bias2"],
                              d_var=cm["var"] - cb["var"])
                if sn.startswith("snr"):
                    dm_tot.setdefault(tgt, {})[sn] = (cm["mse"] - cb["mse"]) * m.sum()
            a1[sn] = r
        for tgt, dd in dm_tot.items():
            tot = sum(dd.values())
            for sn, v in dd.items():
                a1[sn][tgt]["share_of_mse_gap"] = v / tot
        res["A1"][f"pld{k}"] = a1
        print(f"A1 PLD{k} done [{time.time() - t0:.0f} s]", flush=True)
        # ---- A2
        a2 = {}
        for mode, o in outs.items():
            r = {}
            for sn in ["all"] + [x[0] for x in E.SNR_BINS]:
                m = st[sn]
                ds = o["s"][m] - o["s_true"][m]
                ds = ds[np.isfinite(ds)]                                    # CBF = 0 truths: s_true = log 0
                r[sn] = dict(CBF=E.metrics(tc[m], o["cbf"][m]), ATT=E.metrics(ta[m], o["att"][m]),
                             gap_CBF=E.gaps(tc[m], o["cbf"][m], bp["mc"][m], bp["dc"][m], seed=21),
                             gap_ATT=E.gaps(ta[m], o["att"][m], bp["ma"][m], bp["da"][m], seed=23),
                             sd_s=float(ds.std()), mean_s=float(ds.mean()))
                if mode != "a":
                    r[sn]["vs_a_CBF"] = E.paired(tc[m], o["cbf"][m], oa["cbf"][m], seed=25)
                    r[sn]["vs_a_ATT"] = E.paired(ta[m], o["att"][m], oa["att"][m], seed=27)
            a2[mode] = r
        res["A2"][f"pld{k}"] = a2
        print(f"A2 PLD{k} done [{time.time() - t0:.0f} s]", flush=True)
        # ---- A3
        a3 = {}
        for sn in ["all"] + [x[0] for x in E.SNR_BINS]:
            m = st[sn]
            a3[sn] = dict(exp_log=E.metrics(tc[m], oa["cbf"][m]), lognormal_mean=E.metrics(tc[m], oa["mlog1p"][m]),
                          bayes_mean=E.metrics(tc[m], bp["mc"][m]), bayes_median=E.metrics(tc[m], bp["dc"][m]),
                          lnmean_vs_exp=E.paired(tc[m], oa["mlog1p"][m], oa["cbf"][m], seed=31))
        res["A3"][f"pld{k}"] = a3
        # ---- A4
        za = (oa["att"] - ta) / np.sqrt(oa["att_var"])
        mlc, vlc = np.log1p(np.exp(oa["log_cbf"])), oa["var_log_cbf"] * (1 / (1 + np.exp(-oa["log_cbf"]))) ** 2
        zc = (mlc - np.log1p(np.maximum(tc, 0))) / np.sqrt(np.maximum(vlc, 1e-6))
        a4 = {}
        for sn in ["all"] + [x[0] for x in E.SNR_BINS]:
            m = st[sn]
            a4[sn] = dict(sd_z_att=float(za[m].std()), mean_z_att=float(za[m].mean()), cov90_att=float((np.abs(za[m]) < 1.645).mean()),
                          sd_z_cbf=float(zc[m].std()), mean_z_cbf=float(zc[m].mean()), cov90_cbf=float((np.abs(zc[m]) < 1.645).mean()))
        res["A4"][f"pld{k}"] = a4
        print(f"A3/A4 PLD{k} done [{time.time() - t0:.0f} s]", flush=True)
    res["time_s"] = time.time() - t0
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    (HERE / "results.md").write_text(report(res), encoding="utf-8")
    print(report(res))


def report(res):
    f4 = lambda x: f"{x:.4f}"  # noqa: E731
    L_ = ["# E70_diag — where KIRA-S's gap to the Bayes optimum is (test_signal, first 100,000 signals; E06 posterior)", "",
          f"Noise-model check: mean σ̂² / σ² = {res['noise_check_mean_sigmahat2_over_sigma2']:.4f} (σ = snr_ref / SNR / √4).", ""]
    for kk in ("pld3", "pld6"):
        a1 = res["A1"][kk]
        L_ += [f"## A1 gap decomposition, {kk.upper()} (KIRA-S{kk[-1]} vs Bayes posterior mean / median)", "",
               "| Stratum | n | CBF RMSE (Bayes) | gap CBF RMSE | gap CBF MAE | share of CBF MSE gap | Δbias² / Δvar (CBF) | ATT RMSE (Bayes) | gap ATT RMSE | gap ATT MAE | Δbias² / Δvar (ATT) |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for sn, r in a1.items():
            c, a = r["CBF"], r["ATT"]
            sh = f"{100 * c['share_of_mse_gap']:.0f} %" if "share_of_mse_gap" in c else "–"
            L_.append(f"| {sn} | {r['n']} | {c['model']['RMSE']:.3f} ({c['bayes_mean']['RMSE']:.3f}) | {E.fmt_ci(c['gap']['RMSE'], 3, True)} | "
                      f"{E.fmt_ci(c['gap']['MAE'], 3, True)} | {sh} | {c['d_bias2']:+.3f} / {c['d_var']:+.3f} | "
                      f"{a['model']['RMSE']:.4f} ({a['bayes_mean']['RMSE']:.4f}) | {E.fmt_ci(a['gap']['RMSE'], 4, True)} | "
                      f"{E.fmt_ci(a['gap']['MAE'], 4, True)} | {a['d_bias2']:+.5f} / {a['d_var']:+.5f} |")
        L_ += ["", "Δbias² / Δvar: model − posterior mean, conditional bias² over cells (CBF 5 × ATT 0.25 s × SNR bin) and "
               "within-cell variance; they add up to the MSE gap.", ""]
        a2 = res["A2"][kk]
        L_ += [f"## A2 noise estimate in the CBF path, {kk.upper()} (no retraining)", "",
               "| σ input | Stratum | CBF RMSE | gap CBF RMSE | CBF MAE | gap CBF MAE | ATT RMSE | ATT MAE | SD(s − s_true) | Δ CBF RMSE vs (a) | Δ ATT RMSE vs (a) |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for mode, nm in (("a", "(a) per PLD"), ("b", "(b) pooled"), ("c", "(c) oracle σ")):
            for sn, r in a2[mode].items():
                dv = E.fmt_ci(r["vs_a_CBF"]["RMSE"], 3, True) if "vs_a_CBF" in r else "–"
                da = E.fmt_ci(r["vs_a_ATT"]["RMSE"], 4, True) if "vs_a_ATT" in r else "–"
                L_.append(f"| {nm} | {sn} | {r['CBF']['RMSE']:.3f} | {r['gap_CBF']['RMSE'][0]:+.3f} | {r['CBF']['MAE']:.3f} | "
                          f"{r['gap_CBF']['MAE'][0]:+.3f} | {r['ATT']['RMSE']:.4f} | {r['ATT']['MAE']:.4f} | {r['sd_s']:.4f} | {dv} | {da} |")
        a3 = res["A3"][kk]
        L_ += ["", f"## A3 CBF output statistic, {kk.upper()}", "",
               "| Stratum | RMSE exp(log CBF) | RMSE log-normal mean | RMSE Bayes mean | MAE exp(log CBF) | MAE log-normal mean | MAE Bayes median | Δ RMSE (ln-mean − exp) | Δ MAE |",
               "|---|---|---|---|---|---|---|---|---|"]
        for sn, r in a3.items():
            L_.append(f"| {sn} | {r['exp_log']['RMSE']:.3f} | {r['lognormal_mean']['RMSE']:.3f} | {r['bayes_mean']['RMSE']:.3f} | "
                      f"{r['exp_log']['MAE']:.3f} | {r['lognormal_mean']['MAE']:.3f} | {r['bayes_median']['MAE']:.3f} | "
                      f"{E.fmt_ci(r['lnmean_vs_exp']['RMSE'], 3, True)} | {E.fmt_ci(r['lnmean_vs_exp']['MAE'], 3, True)} |")
        a4 = res["A4"][kk]
        L_ += ["", f"## A4 calibration, {kk.upper()} (standardised errors; ideal SD 1, 90 % coverage 0.90)", "",
               "| Stratum | SD z ATT | mean z ATT | cov90 ATT | SD z CBF (log(CBF+1)) | mean z CBF | cov90 CBF |", "|---|---|---|---|---|---|---|"]
        for sn, r in a4.items():
            L_.append(f"| {sn} | {f4(r['sd_z_att'])} | {r['mean_z_att']:+.3f} | {r['cov90_att']:.3f} | {f4(r['sd_z_cbf'])} | "
                      f"{r['mean_z_cbf']:+.3f} | {r['cov90_cbf']:.3f} |")
        L_.append("")
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    main()
