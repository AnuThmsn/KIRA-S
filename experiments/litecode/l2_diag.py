"""KIRA-Lite L2 Step 0 diagnostics (validation / training-distillation data only; no test data, no training).
Val subset = the first 20,000 val signals (E06 posterior cached in E70_diag/bayes_val_pld3.npz for the first 30,000).
Models: E120 (L0) and E121 (L1) best checkpoints, E78 seed 1 (E78_combined/full_val.npz), Bayes posterior mean (E06).
Inputs as the test evaluation (sigma_hat floor 0.1 x median).
  1 CBF bias / RMSE per val SNR bin (2-5, 5-10, 10-20, 20-40, 40-60) for Bayes, E78, L0, L1
  2 SNR 2-5: CBF bias / RMSE by true-CBF bin (0-10, 10-20, 20-40, 40-60, > 60)
  3 distillation-target quality on data/distill_pld3 (300k): grid steps; target - truth RMSE / bias per SNR bin (fine bins
    incl. 60-200 and noise-free), RMSE / sqrt(mean posterior variance) (1 = as the posterior SD suggests), RMSE / (step / 2);
    E121's per-sample distillation loss (and its MSE / KL parts) per SNR bin
  4 L0 at SNR 2-5: ratio exp(m + v/2)-mixture mean / mixture median (and mean - median) by true-CBF bin
Usage: python experiments/litecode/l2_diag.py  -> experiments/E122_diag/results.json, tables.md"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

sys.path.insert(0, str(HERE.parent / "e7code"))
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import e7lib as E  # noqa: E402
import lite_losses as LL  # noqa: E402
import lite_val_stats as VS  # noqa: E402
import sig_common as sc  # noqa: E402
import sig_train as ST  # noqa: E402

N = 20_000
OUT = E.EXP / "E122_diag"
CBF_BINS = [("0-10", 0, 10), ("10-20", 10, 20), ("20-40", 20, 40), ("40-60", 40, 60), (">60", 60, np.inf)]
FINE = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 60, 100, 200.5]
STEP = dict(CBF=0.25, ATT=0.0125)


def load(exp):
    d = E.EXP / exp
    net = LM.KiraLite().cuda().eval()
    common.load_weights(net, d / "ckpt" / "best.pt")
    return net


@torch.no_grad()
def run(net, y, s):
    w = torch.tensor(sc.plds_of(3), device="cuda")
    out = {}
    for i in range(0, y.shape[0], 50_000):
        o = net(y[i:i + 50_000], s[i:i + 50_000], w)
        ps = VS.point_stats(o)
        o = dict(o, median=ps["b"])
        for k, v in o.items():
            if torch.is_tensor(v):
                out.setdefault(k, []).append(v.detach())
    return {k: torch.cat(v) for k, v in out.items()}


def bm(t, p):
    e = p - t
    return dict(n=int(t.size), bias=float(e.mean()), RMSE=float(np.sqrt((e ** 2).mean())))


def main():
    OUT.mkdir(exist_ok=True)
    res = {}
    v = sc.load_signal_set("val", "cuda")
    y, s = sc.inputs(v["ybar6"][:N], v["sig6"][:N], 3, med_frac=0.1)
    t = v["cbf"][:N].double().cpu().numpy()
    ta = v["att"][:N].double().cpu().numpy()
    snr = v["snr"][:N].double().cpu().numpy()
    with np.load(E.EXP / "E70_diag" / "bayes_val_pld3.npz") as z:
        assert int(z["n"]) >= N
        bay = z["mc"][:N].astype(np.float64)
    with np.load(E.EXP / "E78_combined" / "full_val.npz") as z:
        assert z["cbf"].size == 200_000
        e78 = z["cbf"][:N].astype(np.float64)
    o0, o1 = run(load("E120_lite"), y, s), run(load("E121_lite_distill"), y, s)
    P = dict(Bayes=bay, E78=e78, L0=o0["cbf"].double().cpu().numpy(), L1=o1["cbf"].double().cpu().numpy())
    bins = {nm: (snr >= lo) & (snr < hi) for nm, lo, hi in E.SNR_BINS}
    bins["all"] = np.ones(N, bool)
    res["1_per_snr"] = {b: {k: bm(t[m], p[m]) for k, p in P.items()} for b, m in bins.items()}
    m25 = bins["snr2-5"]
    res["2_snr2_5_by_cbf"] = {cb: {k: bm(t[m25 & (t >= lo) & (t < hi)], p[m25 & (t >= lo) & (t < hi)]) for k, p in P.items()}
                              for cb, lo, hi in CBF_BINS}
    # 4 mean / median ratio for L0 at SNR 2-5
    mean0, med0 = o0["cbf"].double().cpu().numpy(), o0["median"].double().cpu().numpy()
    res["4_L0_mean_over_median_snr2_5"] = {}
    for cb, lo, hi in CBF_BINS:
        m = m25 & (t >= lo) & (t < hi)
        r = mean0[m] / np.maximum(med0[m], 1e-6)
        res["4_L0_mean_over_median_snr2_5"][cb] = dict(n=int(m.sum()), ratio_mean=float(r.mean()), ratio_median=float(np.median(r)),
                                                       ratio_p90=float(np.percentile(r, 90)), mean_minus_median=float((mean0[m] - med0[m]).mean()),
                                                       bias_mean=float((mean0[m] - t[m]).mean()), bias_median=float((med0[m] - t[m]).mean()))
    # 3 distillation-target quality
    dz, man = LT_load()
    dsnr = dz["snr"]
    nf = dsnr == 0
    q = {}
    edges = list(zip(FINE[:-1], FINE[1:]))
    for lo, hi in edges + [("noise-free", None)]:
        m = nf if lo == "noise-free" else (~nf) & (dsnr >= lo) & (dsnr < hi)
        key = "noise-free" if lo == "noise-free" else f"{lo:g}-{hi:g}"
        r = dict(n=int(m.sum()))
        for tg, mu, var, tr in (("CBF", "cbf_mean", "cbf_var", "cbf"), ("ATT", "att_mean", "att_var", "att")):
            e = (dz[mu][m] - dz[tr][m]).astype(np.float64)
            rmse = float(np.sqrt((e ** 2).mean()))
            psd = float(np.sqrt(dz[var][m].astype(np.float64).mean()))
            r[tg] = dict(RMSE=rmse, bias=float(e.mean()), post_sd_rms=psd, rmse_over_sd=rmse / psd if psd > 0 else float("nan"),
                         rmse_over_half_step=rmse / (STEP[tg] / 2), sd_lt_2_steps=float((np.sqrt(dz[var][m]) < 2 * STEP[tg]).mean()))
        q[key] = r
    res["3_distill_targets"] = dict(grid_step=STEP, n=int(dsnr.size), sha256_all=man["sha256_all"], bins=q)
    # E121 distillation loss on the distillation set, per SNR bin
    net1 = load("E121_lite_distill")
    G = ST.load_train("cuda")
    sd_lc = float(torch.log1p(G["cbf"].clamp(min=0)).std())
    sd_att = float(G["att"].std())
    del G
    w = torch.tensor(sc.plds_of(3), device="cuda")
    parts = {k: [] for k in ("total", "mse", "kl", "kl_lc", "kl_att")}
    with torch.no_grad():
        for i in range(0, dsnr.size, 50_000):
            sl = slice(i, i + 50_000)
            yy = torch.from_numpy(dz["y"][sl]).cuda()
            ss = sc.floor_sig(yy, torch.from_numpy(dz["s"][sl]).cuda(), 0.0)
            o = net1(yy, ss, w)
            b = {k: torch.from_numpy(dz[k][sl]).cuda() for k in ("lc_mean", "lc_var", "att_mean", "att_var")}
            mse = 0.5 * (((o["lc_mu"] - b["lc_mean"]) / sd_lc) ** 2 + ((o["att"] - b["att_mean"]) / sd_att) ** 2)
            kl_lc = LL.gauss_kl(b["lc_mean"], b["lc_var"], o["lc_mu"], o["lc_var"])
            kl_at = LL.gauss_kl(b["att_mean"], b["att_var"], o["att"], o["att_var"])
            tot = LL.distill_terms(o, b, sd_lc, sd_att)
            for k, x in (("total", tot), ("mse", mse), ("kl", 0.5 * (kl_lc + kl_at)), ("kl_lc", kl_lc), ("kl_att", kl_at)):
                parts[k].append(x.double().cpu().numpy())
    parts = {k: np.concatenate(x) for k, x in parts.items()}
    dl = {}
    for lo, hi in edges + [("noise-free", None)]:
        m = nf if lo == "noise-free" else (~nf) & (dsnr >= lo) & (dsnr < hi)
        key = "noise-free" if lo == "noise-free" else f"{lo:g}-{hi:g}"
        dl[key] = dict(n=int(m.sum()), share_of_total_loss=float(parts["total"][m].sum() / parts["total"].sum()),
                       **{f"mean_{k}": float(x[m].mean()) for k, x in parts.items()})
    res["3b_E121_distill_loss_by_snr"] = dl
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:200])


def LT_load():
    d = sc.DATA.parent / "distill_pld3"
    man = json.loads((d / "manifest.json").read_text())
    z = {}
    for f in man["files"]:
        with np.load(d / f) as q:
            for k in q.files:
                z.setdefault(k, []).append(q[k])
    return {k: np.concatenate(v) for k, v in z.items()}, man


if __name__ == "__main__":
    main()
