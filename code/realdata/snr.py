"""SNR-based results (results/realdata/README.md section 5).
(a) Simulation with ground truth: test_snr_slab (30 patches per level, GM or WM >= 0.5): CBF / ATT RMSE, MAE, bias with
    95 % patch-bootstrap CIs at SNR 10-50, for LK2D and kira3_fix (saved statistics results/lite2d_3/eval/test_snr_slab_stats.npz;
    LK2D NOT re-tested) and NLLS-3 (run here on the slabs: methods._nlls on sig_eval.floored inputs, as eval_lite2d.py).
(b) Real data, noise injection: native SNR s0 = median GM dM(2.025) / sigma_2025. For each level s < s0: Gaussian noise with
    SD sqrt(sigma_eff_k^2 - sigma_k^2), sigma_eff_k = sigma_k * s0 / s, added to the three input PLDs (all voxels), 5 draws
    (seeds 0-4); the models get sigma_eff_k as sigma_hat. Per draw: CBF / ATT RMSE and bias vs the method's own native-SNR
    prediction (brain), GM / WM means, held-out 2.525 s residual (vs the measured native Perfusion_2525, in native sigma_2525).
    Levels >= s0: "N/A (native SNR = x)".
Output (local): results/realdata/snr_results.md, snr.json, figures/snr_cbf_rmse.png; results/realdata/snr_sim_nlls3.npz.
Usage: python code/realdata/snr.py"""
from __future__ import annotations

import sys

import rd_common as R  # noqa: I001  (envguard first)

for p in (R.ROOT / "code" / "signal", R.ROOT / "experiments" / "e7code"):
    sys.path.insert(0, str(p))
import sig_common as sc  # noqa: E402,I001

import json  # noqa: E402

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_sets as es  # noqa: E402
import methods as MT  # noqa: E402
import metrics as MX  # noqa: E402
import physics as ph  # noqa: E402
import sig_eval as SE  # noqa: E402
import run_inference as RI  # noqa: E402

LEVELS = ["10", "20", "30", "40", "50"]
DRAWS = 5


def sim_nlls3():
    p = R.OUT / "snr_sim_nlls3.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    m = MT._nlls("NLLS-3", list(ph.PHYS["pld3"]))
    out = {}
    for ln in ["noise-free"] + LEVELS:
        rows = []
        for d in SE.iter_dir(sc.DATA / "test_snr_slab" / ln.replace("-", "_")):
            Bc = d["cbf"].shape[0]
            for b in range(Bc):
                db = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}
                st = SE.slab_strata(db, None)
                o = m.predict(es.model_inputs(SE.floored(db, 3), m.plds))
                rows.append([[MX.suff(o[tg].float(), db[tg], st[s]) for s in ("all", "gm", "wm")] for tg in ("cbf", "att")])
        out[f"{ln}|NLLS-3"] = np.array(rows).transpose(1, 0, 2, 3)
        print("NLLS-3 slab", ln, flush=True)
    np.savez_compressed(p, **out)
    return out


def part_a():
    zl = np.load(R.ROOT / "results" / "lite2d_3" / "eval" / "test_snr_slab_stats.npz")
    zn = sim_nlls3()
    res = {}
    for ln in LEVELS:
        res[ln] = {}
        for nm, src in (("LK2D", zl), ("kira3_fix", zl), ("NLLS-3", zn)):
            a = src[f"{ln}|{nm}"]
            ix = MX.boot_idx(a.shape[1])
            res[ln][nm] = {tg: MX.pooled_ci(a[ti, :, 0], ix) for ti, tg in ((0, "CBF"), (1, "ATT"))}
    return res


def part_b(lk, k3):
    res = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        d = R.OUT / sid
        an = json.loads((R.OUT / "analysis.json").read_text())[sid]
        s0 = an["snr_native"]
        sig = {int(k): v for k, v in an["sigma"].items()}
        pv = np.moveaxis(np.asarray(nib.load(str(d / "pv.nii.gz")).dataobj, dtype=np.float32), -1, 0) * sub["mask"][None]
        br = sub["brain"]
        g, w = br & (pv[0] > 0.7), br & (pv[1] > 0.7)
        native = {nm: (np.asarray(nib.load(str(d / f"{tag}_cbf.nii.gz")).dataobj, dtype=np.float64),
                       np.asarray(nib.load(str(d / f"{tag}_att.nii.gz")).dataobj, dtype=np.float64))
                  for nm, tag in (("LK2D", "lk2d"), ("kira3_fix", "kira3_fix"), ("NLLS-3", "nlls3"))}
        rs = dict(snr_native=s0, levels={})
        for ln in LEVELS:
            s = float(ln)
            if s >= s0:
                rs["levels"][ln] = f"N/A (native SNR = {s0:.1f})"
                continue
            f = s0 / s
            sig_eff = {p: sig[p] * f for p in sig}
            draws = {nm: [] for nm in native}
            for k in range(DRAWS):
                rng = np.random.default_rng(1000 * int(ln) + k)
                noisy = dict(sub)
                noisy["dm"] = {p: (sub["dm"][p] + rng.normal(0, np.sqrt(sig_eff[p] ** 2 - sig[p] ** 2), sub["shape"]) if p in R.MODEL_PLDS
                                   else sub["dm"][p]) for p in R.PLD_MS}
                x = RI.build_inputs(noisy, R.MODEL_PLDS, sig_eff, pv)
                outs = dict(LK2D=RI.run_lk2d(lk, x), kira3_fix=RI.run_k3(k3, x),
                            **{"NLLS-3": RI.run_nlls(x, [R.PLD_S[p] for p in R.MODEL_PLDS], [sig_eff[p] / float(x["m0med"]) for p in R.MODEL_PLDS])})
                for nm, o in outs.items():
                    c, a = RI.xyz(o["cbf"][0]).astype(np.float64), RI.xyz(o["att"][0]).astype(np.float64)
                    c0, a0 = native[nm]
                    dc, da = c[br] - c0[br], a[br] - a0[br]
                    pred = ph.buxton(torch.as_tensor(c[br]), torch.as_tensor(a[br]), R.PLD_S[R.HELD_OUT]).numpy() * sub["m0"][br]
                    r = pred - sub["dm"][R.HELD_OUT][br]
                    draws[nm].append(dict(cbf_rmse=float(np.sqrt(np.mean(dc ** 2))), cbf_bias=float(dc.mean()), att_rmse=float(np.sqrt(np.mean(da ** 2))),
                                          att_bias=float(da.mean()), gm_cbf=float(c[g].mean()), wm_cbf=float(c[w].mean()), gm_att=float(a[g].mean()),
                                          wm_att=float(a[w].mean()), heldout_rmse_over_sigma=float(np.sqrt(np.mean(r ** 2)) / sig[R.HELD_OUT])))
            rs["levels"][ln] = {nm: {k: [float(np.mean([d_[k] for d_ in v])), float(np.std([d_[k] for d_ in v], ddof=1))] for k in v[0]}
                                for nm, v in draws.items()}
            print(sid, ln, {nm: round(v["cbf_rmse"][0], 2) for nm, v in rs["levels"][ln].items()}, flush=True)
        res[sid] = rs
    return res


def fmt(t, d):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def report(a, b):
    L = ["# SNR results (local only)", "",
         "## (a) Simulation with ground truth: test_snr_slab (30 patches per level, GM or WM ≥ 0.5; 95 % patch-bootstrap CIs)", "",
         "LK2D and kira3_fix: saved statistics (LK2D not re-tested). NLLS-3: run on the slabs here.", "",
         "| SNR | Method | CBF RMSE | CBF MAE | CBF bias | ATT RMSE (s) | ATT MAE (s) | ATT bias (s) |", "|---|---|---|---|---|---|---|---|"]
    for ln in LEVELS:
        for nm, r in a[ln].items():
            L.append(f"| {ln} | {nm} | {fmt(r['CBF']['rmse'], 2)} | {fmt(r['CBF']['mae'], 2)} | {fmt(r['CBF']['bias'], 2)} | "
                     f"{fmt(r['ATT']['rmse'], 3)} | {fmt(r['ATT']['mae'], 3)} | {fmt(r['ATT']['bias'], 3)} |")
    L += ["", "## (b) Real data, noise injection (5 draws; mean ± SD over draws; change vs the method's own native-SNR prediction, brain)", "",
          "Robustness to noise on real anatomy, not accuracy. Native SNR = median GM ΔM at 2.025 s / σ_2025.", "",
          "| Subject | SNR | Method | CBF RMSE vs native | CBF bias | ATT RMSE vs native (s) | ATT bias (s) | GM CBF | WM CBF | GM ATT | WM ATT | held-out RMSE/σ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid, r in b.items():
        for ln, v in r["levels"].items():
            if isinstance(v, str):
                L.append(f"| {sid} | {ln} | — | {v} | | | | | | | | |")
                continue
            for nm, m in v.items():
                f2 = lambda k, d=2: f"{m[k][0]:.{d}f} ± {m[k][1]:.{d}f}"   # noqa: E731
                L.append(f"| {sid} | {ln} | {nm} | {f2('cbf_rmse')} | {f2('cbf_bias')} | {f2('att_rmse', 3)} | {f2('att_bias', 3)} | {f2('gm_cbf', 1)} | "
                         f"{f2('wm_cbf', 1)} | {f2('gm_att')} | {f2('wm_att')} | {f2('heldout_rmse_over_sigma')} |")
    (R.OUT / "snr_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


def plot(a, b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"LK2D": "#1f77b4", "kira3_fix": "#ff7f0e", "NLLS-3": "#2ca02c"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="white")
    xs = [float(x) for x in LEVELS]
    for nm, c in cols.items():
        y = [a[ln][nm]["CBF"]["rmse"] for ln in LEVELS]
        ax[0].errorbar(xs, [v[0] for v in y], yerr=[[v[0] - v[1] for v in y], [v[2] - v[0] for v in y]], color=c, marker="o", ms=5, lw=2, capsize=3, label=nm)
    ax[0].set_title("(a) Simulation: CBF RMSE vs ground truth", fontsize=10)
    mk = {"sub-15": "o", "sub-16": "s", "sub-17": "^"}
    for sid, r in b.items():
        for nm, c in cols.items():
            pts = [(float(ln), v[nm]["cbf_rmse"]) for ln, v in r["levels"].items() if not isinstance(v, str)]
            if pts:
                ax[1].errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts], color=c, marker=mk[sid], ms=8,
                               lw=2, capsize=3, ls="-", label=f"{nm} {sid}")
    ax[1].set_title("(b) Real data: CBF RMSE vs own native-SNR prediction", fontsize=10)
    for x_ in ax:
        x_.set_xlabel("SNR")
        x_.set_ylabel("CBF RMSE (ml/100g/min)")
        x_.set_xticks(xs)
        x_.grid(alpha=0.3)
        x_.legend(fontsize=7)
    fig.tight_layout()
    p = R.OUT / "figures" / "snr_cbf_rmse.png"
    fig.savefig(p, dpi=150, facecolor="white")
    plt.close(fig)
    print(p)


def main():
    torch.backends.cudnn.benchmark = True
    a = part_a()
    lk, k3 = RI.load_lk2d("cuda"), RI.load_k3("cuda")
    b = part_b(lk, k3)
    (R.OUT / "snr.json").write_text(json.dumps(dict(a=a, b=b), indent=1), encoding="utf-8")
    report(a, b)
    plot(a, b)


if __name__ == "__main__":
    main()
