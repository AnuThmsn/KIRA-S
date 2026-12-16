"""KIRA-Lite L3 Step A (validation only, no training): is the low-SNR CBF bias the noise energy in ||y||? (H3)
Definitions and decision rule: experiments/E126_diag/README.md (written before this ran).
  W_k = 1 (KIRA-Lite M2 equal weights), ||y||^2 = sum_k y_k^2 over PLD3; true sigma of each averaged PLD signal =
  snr_ref / (2 SNR) (val: N = 4); predicted log-CBF bias = 0.5 log(1 + 3 sigma^2 / ||y_true||^2);
  realised noise energy = ||y_obs||^2 - ||y_true||^2; rho = log(sigma_pool / ||y||) from the model inputs.
Models: E120 seeds 1-3, E78 seed 1 (E78_combined/full_val.npz), Bayes posterior mean (E70_diag cache, first 30k).
Usage: python experiments/litecode/l3_rho_diag.py -> experiments/E126_diag/results.json, tables.md, *.png"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

sys.path.insert(0, str(HERE.parent / "e7code"))
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import common  # noqa: E402
import e7lib as E  # noqa: E402
import physics as ph  # noqa: E402
import sig_common as sc  # noqa: E402

OUT = E.EXP / "E126_diag"
SEEDS = {"L0_s1": "E120_lite", "L0_s2": "E120_lite_s2", "L0_s3": "E120_lite_s3"}
NB = 20
CMIN = 10.0
CLIP = 1e-3


@torch.no_grad()
def lite_preds(exp, v):
    net = LM.KiraLite().cuda().eval()
    common.load_weights(net, E.EXP / exp / "ckpt" / "best.pt")
    w = torch.tensor(sc.plds_of(3), device="cuda")
    c, a, nu = [], [], []
    for i in range(0, v["cbf"].numel(), 50_000):
        y, s = sc.inputs(v["ybar6"][i:i + 50_000], v["sig6"][i:i + 50_000], 3, med_frac=0.1)
        o = net(y, s, w)
        c.append(o["cbf"].double())
        a.append(o["att"].double())
        nu.append(o["nu"].double())
    return (torch.cat(x).cpu().numpy() for x in (c, a, nu))


def inputs_info(v):
    """rho (unclamped, model definition), noise energies, predicted bias, input inflation (float64)."""
    y, s = sc.inputs(v["ybar6"], v["sig6"], 3, med_frac=0.1)
    y, s = y.double(), s.double()
    w = torch.tensor(sc.plds_of(3), device="cuda", dtype=torch.float64)
    yt = ph.buxton(v["cbf"].double()[:, None], v["att"].double()[:, None], w[None])
    n2o, n2t = (y ** 2).sum(1), (yt ** 2).sum(1)
    rho = torch.log(torch.sqrt((s ** 2).mean(1)) / torch.sqrt(n2o))
    sig = sc.snr_ref() / (2.0 * v["snr"].double())
    pred = 0.5 * torch.log1p(3 * sig ** 2 / n2t)
    infl = 0.5 * torch.log(n2o / n2t)
    k2 = (ph.buxton(torch.ones_like(v["att"]).double()[:, None], v["att"].double()[:, None], w[None]) ** 2).sum(1)
    c = v["cbf"].double()
    pred_cbf = torch.sqrt(c ** 2 + 3 * sig ** 2 / k2) - c          # c (sqrt(1 + 3 sigma^2 / ||y_true||^2) - 1), finite at c = 0
    out = dict(rho=rho, noise_energy=n2o - n2t, pred_cbf=pred_cbf, rel_noise_energy=(n2o - n2t) / n2t, pred=pred, inflation=infl,
               sum_w_sig2_true=3 * sig ** 2, sum_w_sighat2=3 * (s ** 2).mean(1))
    return {k: x.cpu().numpy() for k, x in out.items()}


def binned(x, edges, vals, mask):
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = mask & (idx == b)
        out.append({k: (float(np.mean(v[m])) if m.sum() else float("nan")) for k, v in vals.items()} | {"n": int(m.sum())})
    return out


def boot_spearman(x, y, nboot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = x.size
    r = []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        r.append(spearmanr(x[i], y[i]).statistic)
    return [float(spearmanr(x, y).statistic), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def main():
    OUT.mkdir(exist_ok=True)
    v = sc.load_signal_set("val", "cuda")
    N = v["cbf"].numel()
    t = v["cbf"].double().cpu().numpy()
    snr = v["snr"].double().cpu().numpy()
    info = inputs_info(v)
    P = {}
    nus = {}
    for k, exp in SEEDS.items():
        c, _, nu = lite_preds(exp, v)
        P[k], nus[k] = c, nu
    with np.load(E.EXP / "E78_combined" / "full_val.npz") as z:
        assert z["cbf"].size == N
        P["E78"] = z["cbf"].astype(np.float64)
    with np.load(E.EXP / "E70_diag" / "bayes_val_pld3.npz") as z:
        nbay = int(z["n"])
        bay = np.full(N, np.nan)
        bay[:nbay] = z["mc"][:nbay].astype(np.float64)
    P["Bayes"] = bay
    has = {k: np.isfinite(p) for k, p in P.items()}
    lr = {k: np.log(np.clip(p, CLIP, None) / np.clip(t, CLIP, None)) for k, p in P.items()}
    lr["L0_mean"] = np.mean([lr[k] for k in SEEDS], 0)
    P["L0_mean"] = np.mean([P[k] for k in SEEDS], 0)
    has["L0_mean"] = np.ones(N, bool)
    nclip = {k: int(((p < CLIP) & (t >= CMIN)).sum()) for k, p in P.items() if k != "Bayes"}
    rho = info["rho"]
    big = t >= CMIN
    edges = np.quantile(rho[big], np.linspace(0, 1, NB + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    res = dict(n_val=N, n_bayes=nbay, cbf_min=CMIN, clip=CLIP, n_clipped=nclip, rho_edges=edges[1:-1].tolist(),
               nu_clamped_share=float(np.mean((rho < LM.RHO_CLAMP[0]) | (rho > LM.RHO_CLAMP[1]))),
               nu_vs_rho_maxdiff=float(np.max(np.abs(np.clip(rho, *LM.RHO_CLAMP) - nus["L0_s1"]))))
    # 1 + 2: bias against rho
    tab = {}
    for k in P:
        m = big & has[k]
        tab[k] = binned(rho, edges, dict(logbias=lr[k], bias=P[k] - t, rho=rho, snr=snr), m)
    tab["pred"] = binned(rho, edges, dict(pred=info["pred"], inflation=info["inflation"], rho=rho, snr=snr), big)
    res["1_bias_vs_rho"] = tab
    sp = {k: float(spearmanr([b["rho"] for b in tab[k]], [b["logbias"] for b in tab[k]]).statistic) for k in P}
    res["spearman_logbias_vs_rho_bins"] = sp
    # 3: within SNR 2-5, bias against the realised noise energy
    m25 = (snr >= 2) & (snr < 5)
    mm = m25 & big
    ne, rne = info["noise_energy"], info["rel_noise_energy"]
    e_ne = np.quantile(ne[mm], np.linspace(0, 1, NB + 1))
    e_ne[0], e_ne[-1] = -np.inf, np.inf
    e_rne = np.quantile(rne[mm], np.linspace(0, 1, NB + 1))
    e_rne[0], e_rne[-1] = -np.inf, np.inf
    res["3_snr2_5_vs_noise_energy"] = {k: binned(ne, e_ne, dict(logbias=lr[k], bias=P[k] - t, ne=ne, pred=info["pred"],
                                                                inflation=info["inflation"]), mm & has[k]) for k in P}
    res["3_snr2_5_vs_rel_noise_energy"] = {k: binned(rne, e_rne, dict(logbias=lr[k], bias=P[k] - t, rne=rne, pred=info["pred"],
                                                                      inflation=info["inflation"]), mm & has[k]) for k in P}
    corr = {"L0_mean": boot_spearman(ne[mm], lr["L0_mean"][mm])}
    for k in ("L0_s1", "L0_s2", "L0_s3", "E78"):
        corr[k] = [float(spearmanr(ne[mm], lr[k][mm]).statistic)]
    mb = mm & has["Bayes"]
    corr["Bayes"] = [float(spearmanr(ne[mb], lr["Bayes"][mb]).statistic)]
    corr["L0_mean_rel_noise_energy"] = [float(spearmanr(rne[mm], lr["L0_mean"][mm]).statistic)]
    res["spearman_snr2_5_logbias_vs_noise_energy"] = corr
    # decision rule
    c1 = sp["L0_mean"] >= 0.8
    c2 = corr["L0_mean"][1] > 0
    res["rule"] = dict(spearman_rho_bins_L0_mean=sp["L0_mean"], c1=bool(c1), noise_energy_corr_ci=corr["L0_mean"], c2=bool(c2),
                       H3_supported=bool(c1 and c2))
    # share of the SNR 2-5 bias accounted for
    pred_cbf = info["pred_cbf"]
    share = {}
    for nm, msk in (("cbf>=10", mm), ("all_cbf", m25)):
        fin = nm == "cbf>=10"
        d = dict(n=int(msk.sum()), pred_logbias=float(info["pred"][msk].mean()) if fin else None,
                 inflation=float(info["inflation"][msk].mean()) if fin else None,
                 pred_cbf_bias=float(pred_cbf[msk].mean()))
        for k in P:
            q = msk & has[k]
            d[k] = dict(logbias=float(lr[k][q].mean()), bias=float((P[k] - t)[q].mean()),
                        share_log=float(info["pred"][q].mean() / lr[k][q].mean()) if nm == "cbf>=10" else None,
                        share_cbf=float(pred_cbf[q].mean() / (P[k] - t)[q].mean()))
        share[nm] = d
    res["share_snr2_5"] = share
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    write_tables(res)
    figures(res)
    print(json.dumps(dict(rule=res["rule"], spearman=sp, share=share), indent=1))


def write_tables(res):
    tab = res["1_bias_vs_rho"]
    ks = ["L0_s1", "L0_s2", "L0_s3", "L0_mean", "E78", "Bayes"]
    L = ["# E126_diag tables (val; CBF_true ≥ 10)", "", "## 1–2. Mean log(ĉ/c) and mean ĉ − c by ρ bin (20 equal-count bins)", "",
         "| bin | n | mean ρ | mean SNR | predicted ½log(1+3σ²/‖y_true‖²) | realised log(‖y_obs‖/‖y_true‖) | "
         + " | ".join(f"{k} log-bias" for k in ks) + " | " + " | ".join(f"{k} bias" for k in ks) + " |",
         "|" + "---|" * (6 + 2 * len(ks))]
    for i in range(len(tab["pred"])):
        p = tab["pred"][i]
        L.append(f"| {i + 1} | {p['n']} | {p['rho']:.2f} | {p['snr']:.1f} | {p['pred']:+.4f} | {p['inflation']:+.4f} | "
                 + " | ".join(f"{tab[k][i]['logbias']:+.4f}" for k in ks) + " | " + " | ".join(f"{tab[k][i]['bias']:+.2f}" for k in ks) + " |")
    L += ["", "Spearman (bin mean ρ vs bin log-bias): " + ", ".join(f"{k} {v:+.3f}" for k, v in res["spearman_logbias_vs_rho_bins"].items()), ""]
    for key, nm, f in (("3_snr2_5_vs_noise_energy", "realised noise energy ‖y_obs‖² − ‖y_true‖²", "ne"),
                       ("3_snr2_5_vs_rel_noise_energy", "relative noise energy (‖y_obs‖² − ‖y_true‖²)/‖y_true‖²", "rne")):
        t3 = res[key]
        L += [f"## 3. SNR 2–5: log-bias by {nm} (20 equal-count bins)", "",
              f"| bin | n | mean {f} | predicted | realised inflation | " + " | ".join(f"{k} log-bias" for k in ks) + " |", "|" + "---|" * (5 + len(ks))]
        for i in range(len(t3["L0_mean"])):
            p = t3["L0_mean"][i]
            L.append(f"| {i + 1} | {p['n']} | {p[f]:.3g} | {p['pred']:+.4f} | {p['inflation']:+.4f} | "
                     + " | ".join(f"{t3[k][i]['logbias']:+.4f}" for k in ks) + " |")
        L.append("")
    c = res["spearman_snr2_5_logbias_vs_noise_energy"]
    L += ["Spearman, SNR 2–5, per-signal log-bias vs realised noise energy: " + ", ".join(
        f"{k} {v[0]:+.3f}" + (f" [{v[1]:+.3f}, {v[2]:+.3f}]" if len(v) == 3 else "") for k, v in c.items()), ""]
    L += ["## Share of the SNR 2–5 bias accounted for by the predicted noise-energy curve", "",
          "| subset | n | predicted log-bias | realised inflation | model | observed log-bias | share (log) | observed CBF bias | predicted CBF bias | share (CBF) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for nm, d in res["share_snr2_5"].items():
        for k in ks:
            q = d[k]
            fx = lambda x, f: "–" if x is None else format(x, f)  # noqa: E731
            L.append(f"| {nm} | {d['n']} | {fx(d['pred_logbias'], '+.4f')} | {fx(d['inflation'], '+.4f')} | {k} | {q['logbias']:+.4f} | {fx(q['share_log'], '.2f')} | "
                     f"{q['bias']:+.3f} | {d['pred_cbf_bias']:+.3f} | {q['share_cbf']:.2f} |")
    r = res["rule"]
    L += ["", f"**Rule**: (1) Spearman across ρ bins, L0 3-seed mean = {r['spearman_rho_bins_L0_mean']:+.3f} (≥ 0.8: {r['c1']}); "
          f"(2) SNR 2–5 Spearman vs realised noise energy = {r['noise_energy_corr_ci'][0]:+.3f} [{r['noise_energy_corr_ci'][1]:+.3f}, "
          f"{r['noise_energy_corr_ci'][2]:+.3f}] (CI > 0: {r['c2']}) → **H3 {'SUPPORTED' if r['H3_supported'] else 'NOT SUPPORTED'}**.", ""]
    (OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"L0_mean": "#2a6fdb", "E78": "#d9822b", "Bayes": "#3a9a5b", "pred": "#555555", "inflation": "#999999"}
    tab = res["1_bias_vs_rho"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    x = [b["rho"] for b in tab["pred"]]
    ax[0].plot(x, [b["pred"] for b in tab["pred"]], "--", color=col["pred"], lw=2, label="predicted ½log(1+3σ²/‖y_true‖²)")
    ax[0].plot(x, [b["inflation"] for b in tab["pred"]], ":", color=col["inflation"], lw=2, label="realised log(‖y_obs‖/‖y_true‖)")
    for k, nm in (("L0_mean", "KIRA-Lite L0 (3-seed mean)"), ("E78", "E78"), ("Bayes", "Bayes (first 30k)")):
        ax[0].plot([b["rho"] for b in tab[k]], [b["logbias"] for b in tab[k]], "o-", color=col[k], lw=2, ms=4, label=nm)
    for k in ("L0_s1", "L0_s2", "L0_s3"):
        ax[0].plot([b["rho"] for b in tab[k]], [b["logbias"] for b in tab[k]], "-", color=col["L0_mean"], lw=0.8, alpha=0.4)
    ax[0].axhline(0, color="#bbbbbb", lw=0.8)
    ax[0].set_xlabel("ρ = log(σ̂_pool / ‖y‖)  (20 equal-count bins)")
    ax[0].set_ylabel("mean log(ĉ / c), CBF_true ≥ 10")
    ax[0].legend(fontsize=8, frameon=False)
    ax[0].set_title("Log-CBF bias against ρ (val)")
    for k, nm in (("L0_mean", "KIRA-Lite L0"), ("E78", "E78"), ("Bayes", "Bayes")):
        ax[1].plot([b["rho"] for b in tab[k]], [b["bias"] for b in tab[k]], "o-", color=col[k], lw=2, ms=4, label=nm)
    ax[1].axhline(0, color="#bbbbbb", lw=0.8)
    ax[1].set_xlabel("ρ")
    ax[1].set_ylabel("mean ĉ − c (ml/100g/min), CBF_true ≥ 10")
    ax[1].legend(fontsize=8, frameon=False)
    ax[1].set_title("CBF bias against ρ (val)")
    fig.tight_layout()
    fig.savefig(OUT / "bias_vs_rho.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for j, (key, f, lab) in enumerate((("3_snr2_5_vs_noise_energy", "ne", "realised noise energy ‖y_obs‖² − ‖y_true‖²"),
                                       ("3_snr2_5_vs_rel_noise_energy", "rne", "relative noise energy (‖y_obs‖² − ‖y_true‖²) / ‖y_true‖²"))):
        t3 = res[key]
        ax[j].plot([b[f] for b in t3["L0_mean"]], [b["pred"] for b in t3["L0_mean"]], "--", color=col["pred"], lw=2, label="predicted")
        ax[j].plot([b[f] for b in t3["L0_mean"]], [b["inflation"] for b in t3["L0_mean"]], ":", color=col["inflation"], lw=2,
                   label="realised input inflation")
        for k, nm in (("L0_mean", "KIRA-Lite L0"), ("E78", "E78"), ("Bayes", "Bayes")):
            ax[j].plot([b[f] for b in t3[k]], [b["logbias"] for b in t3[k]], "o-", color=col[k], lw=2, ms=4, label=nm)
        ax[j].axhline(0, color="#bbbbbb", lw=0.8)
        ax[j].set_xlabel(lab)
        ax[j].set_ylabel("mean log(ĉ / c), CBF_true ≥ 10")
        if f == "rne":
            ax[j].set_xscale("symlog", linthresh=0.05)
        ax[j].legend(fontsize=8, frameon=False)
        ax[j].set_title("Val SNR 2–5 only")
    fig.tight_layout()
    fig.savefig(OUT / "snr2_5_bias_vs_noise_energy.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
