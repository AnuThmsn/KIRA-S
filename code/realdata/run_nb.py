"""LK2D-NB on the real data (results/lite2d_nb_3/README.md "Real data"; outputs LOCAL ONLY under results/realdata/nb/).
Inputs exactly as the lite2d_3 real-data run (run_inference.build_inputs: dM = Perfusion/100, M0 = mean of the 4 M0, brain =
mask & M0 > 500, tau 1.8 s, GMM pv, n_avg 4, PLDs 1.525 / 2.025 / 3.025 s; 2.525 s held out). No sigma_hat is needed: a
placeholder (1.0) is passed and ignored by the model; checked bit-exact on every subject against the option-A sigma and
its x 0.5 / x 2 versions.
Steps per subject: maps (CBF, ATT, CBF SD, ATT SD, flag) -> nb/<sub>/lk2d_nb_*.nii.gz; timing (GPU 3 warm-ups + 10 runs;
CPU fp32 3 + 10 if the first run < 20 s, else 1 + 3) for LK2D-NB, lite2d_3 and NLLS-3; consistency (tissue statistics,
implausible fraction, agreement with NLLS-4, held-out 2.525 s) for LK2D-NB, lite2d_3, NLLS-3, NLLS-4 (the last three from
the saved lite2d_3 run maps); lite2d_3's sigma x 0.5 / x 2 movement vs LK2D-NB; SNR (b) noise injection for LK2D-NB with the
same seeds / noise as code/realdata/snr.py (lite2d_3 and NLLS-3 rows reused from results/realdata/snr.json); figures as
code/realdata/figures.py.
Output: results/realdata/nb/{<sub>/..., figures/, nb.json, tables.md}.  Usage: python code/realdata/run_nb.py"""
from __future__ import annotations

import copy
import json
import time

import rd_common as R  # noqa: I001  (envguard first)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import analysis as A  # noqa: E402
import common  # noqa: E402
import config  # noqa: E402
import figures as FG  # noqa: E402
import methods as MT  # noqa: E402
import model_lite2d_nb as NBM  # noqa: E402
import run_inference as RI  # noqa: E402

NB = R.OUT / "nb"
LEVELS = ["10", "20", "30", "40", "50"]
DRAWS = 5
TITLE = "KIRA-Lite-2D, no noise input (3 PLD)"


def load_nb(dev):
    cfg = config.load(str(R.ROOT / "configs" / "lite2d_nb_3.yaml"))
    net = NBM.KiraLite2DNB(cfg).to(dev).eval()
    common.load_weights(net, MT.CK / "lite2d_nb_3" / "best.pt")
    return net


def save(sub, tag, out):
    for k, v in out.items():
        a = RI.xyz(v[0])
        a[~sub["brain"]] = np.nan
        R.save_nii(a, sub, NB / sub["sid"] / f"{tag}_{k}.nii.gz")


def cpu_bench(fn, x):
    t1 = time.perf_counter()
    fn(x)
    one = time.perf_counter() - t1
    w, r = (3, 10) if one < 20 else (1, 3)
    b = RI.bench(fn, x, "cpu", w, r)
    b["first_run_s"] = one
    return b


def gm_wm(sid, sub):
    pv = A.ld(R.OUT / sid / "pv.nii.gz")
    br = sub["brain"]
    return pv, br & (pv[..., 0] > 0.7), br & (pv[..., 1] > 0.7)


def subject(sid, nb, lk):
    sub = R.load_subject(sid)
    sig = {p: v["sigma"] for p, v in R.sigma_k(sub).items()}
    pvn = np.moveaxis(np.asarray(nib.load(str(R.OUT / sid / "pv.nii.gz")).dataobj, dtype=np.float32), -1, 0) * sub["mask"][None]
    placeholder = {p: 1.0 for p in R.PLD_MS}
    x3 = RI.build_inputs(sub, R.MODEL_PLDS, placeholder, pvn)
    o = RI.run_lk2d(nb, x3)
    save(sub, "lk2d_nb", o)
    # sigma_hat is ignored: option-A sigma and x 0.5 / x 2 give bit-identical maps
    same = {}
    for tag, mult in (("optionA", 1.0), ("x0.5", 0.5), ("x2", 2.0)):
        o2 = RI.run_lk2d(nb, RI.build_inputs(sub, R.MODEL_PLDS, sig, pvn, sig_mult=mult))
        same[tag] = all(torch.equal(o[k], o2[k]) for k in o)
    res = dict(sid=sid, sigma_ignored_bit_exact=same, timing={})
    # timing
    xa = RI.build_inputs(sub, R.MODEL_PLDS, sig, pvn)                         # lite2d_3's own inputs (option-A sigma)
    sn = [sig[p] / float(xa["m0med"]) for p in R.MODEL_PLDS]
    pl = [R.PLD_S[p] for p in R.MODEL_PLDS]
    res["timing"]["gpu"] = {"LK2D-NB": RI.bench(lambda x: RI.run_lk2d(nb, x), x3, "cuda"),
                            "lite2d_3": RI.bench(lambda x: RI.run_lk2d(lk, x), xa, "cuda"),
                            "NLLS-3": RI.bench(lambda x: RI.run_nlls(x, pl, sn), xa, "cuda")}
    cpu = {}
    for nm, net, x in (("LK2D-NB", nb, x3), ("lite2d_3", lk, xa)):
        nc = copy.deepcopy(net).cpu().float()
        xc = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in x.items()}
        cpu[nm] = cpu_bench(lambda xx: RI.run_lk2d(nc, xx), xc)
        del nc, xc
    try:
        xc = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in xa.items()}
        cpu["NLLS-3"] = cpu_bench(lambda xx: RI.run_nlls(xx, pl, sn), xc)
    except Exception as e:                                                       # noqa: BLE001
        cpu["NLLS-3"] = dict(error=f"{type(e).__name__}: {e}"[:200])
    res["timing"]["cpu"] = cpu
    res["brain_voxels"] = int(sub["brain"].sum())
    return res, sub


def consistency(sid, sub):
    d = R.OUT / sid
    pv, g, w = gm_wm(sid, sub)
    br = sub["brain"]
    sig = json.loads((d / "run.json").read_text())["sigma"]
    s25 = sig[str(R.HELD_OUT)]
    srcs = {"LK2D-NB": NB / sid / "lk2d_nb", "lite2d_3": d / "lk2d", "NLLS-3": d / "nlls3", "NLLS-4": d / "nlls4"}
    maps, out = {}, {}
    for nm, base in srcs.items():
        c, a = A.ld(f"{base}_cbf.nii.gz"), A.ld(f"{base}_att.nii.gz")
        maps[nm] = (c, a)
        m = A.tissue(c, a, g, w, br)
        m["heldout"] = {k: A.heldout(c, a, sub, s, s25) for k, s in (("GM", g), ("WM", w), ("brain", br))}
        m["flag_frac"] = float((A.ld(f"{base}_flag.nii.gz")[br] > 0.5).mean())
        out[nm] = m
    c4, a4 = maps["NLLS-4"]
    for nm in ("LK2D-NB", "lite2d_3", "NLLS-3"):
        c, a = maps[nm]
        ag = {}
        for t, x, y in (("CBF", c[br], c4[br]), ("ATT", a[br], a4[br])):
            dd = x - y
            ag[t] = dict(ccc=A.ccc(x, y), mean_diff=float(dd.mean()), loa=[float(dd.mean() - 1.96 * dd.std()), float(dd.mean() + 1.96 * dd.std())])
        out[nm]["agree_nlls4"] = ag
    # lite2d_3 sigma x 0.5 / x 2 movement (vs its own baseline) and LK2D-NB vs lite2d_3
    c0, a0 = maps["lite2d_3"]
    mv = {}
    for lab, tag in (("lite2d_3 σ × 0.5", "sigx0p5"), ("lite2d_3 σ × 2", "sigx2"), ("lite2d_3 σ / 0.655", "sigd0p655")):
        c, a = A.ld(d / "sens" / f"lk2d_{tag}_cbf.nii.gz"), A.ld(d / "sens" / f"lk2d_{tag}_att.nii.gz")
        mv[lab] = dict(cbf_rms=float(np.sqrt(np.mean((c[br] - c0[br]) ** 2))), att_rms=float(np.sqrt(np.mean((a[br] - a0[br]) ** 2))),
                       gm_cbf_shift=float(c[g].mean() - c0[g].mean()), wm_cbf_shift=float(c[w].mean() - c0[w].mean()),
                       gm_att_shift=float(a[g].mean() - a0[g].mean()), wm_att_shift=float(a[w].mean() - a0[w].mean()))
    cn, an = maps["LK2D-NB"]
    mv["LK2D-NB vs lite2d_3"] = dict(cbf_rms=float(np.sqrt(np.mean((cn[br] - c0[br]) ** 2))), att_rms=float(np.sqrt(np.mean((an[br] - a0[br]) ** 2))),
                                     gm_cbf_shift=float(cn[g].mean() - c0[g].mean()), wm_cbf_shift=float(cn[w].mean() - c0[w].mean()),
                                     gm_att_shift=float(an[g].mean() - a0[g].mean()), wm_att_shift=float(an[w].mean() - a0[w].mean()))
    mv["LK2D-NB σ × 0.5 / × 2"] = dict(cbf_rms=0.0, att_rms=0.0, note="no sigma input: bit-identical maps (checked)")
    return out, mv


def snr_b(sid, sub, nb):
    """Noise injection exactly as code/realdata/snr.py part (b) (same seeds -> same noise), LK2D-NB only."""
    d = R.OUT / sid
    an = json.loads((R.OUT / "analysis.json").read_text())[sid]
    s0 = an["snr_native"]
    sig = {int(k): v for k, v in an["sigma"].items()}
    pvn = np.moveaxis(np.asarray(nib.load(str(d / "pv.nii.gz")).dataobj, dtype=np.float32), -1, 0) * sub["mask"][None]
    _, g, w = gm_wm(sid, sub)
    br = sub["brain"]
    c0, a0 = A.ld(NB / sid / "lk2d_nb_cbf.nii.gz"), A.ld(NB / sid / "lk2d_nb_att.nii.gz")
    rs = dict(snr_native=s0, levels={})
    for ln in LEVELS:
        s = float(ln)
        if s >= s0:
            rs["levels"][ln] = f"N/A (native SNR = {s0:.1f})"
            continue
        f = s0 / s
        sig_eff = {p: sig[p] * f for p in sig}
        draws = []
        for k in range(DRAWS):
            rng = np.random.default_rng(1000 * int(ln) + k)
            noisy = dict(sub)
            noisy["dm"] = {p: (sub["dm"][p] + rng.normal(0, np.sqrt(sig_eff[p] ** 2 - sig[p] ** 2), sub["shape"]) if p in R.MODEL_PLDS
                               else sub["dm"][p]) for p in R.PLD_MS}
            o = RI.run_lk2d(nb, RI.build_inputs(noisy, R.MODEL_PLDS, sig_eff, pvn))
            c, a = RI.xyz(o["cbf"][0]).astype(np.float64), RI.xyz(o["att"][0]).astype(np.float64)
            dc, da = c[br] - c0[br], a[br] - a0[br]
            ho = A.heldout(c, a, sub, br, sig[R.HELD_OUT])
            draws.append(dict(cbf_rmse=float(np.sqrt(np.mean(dc ** 2))), cbf_bias=float(dc.mean()), att_rmse=float(np.sqrt(np.mean(da ** 2))),
                              att_bias=float(da.mean()), gm_cbf=float(c[g].mean()), wm_cbf=float(c[w].mean()), gm_att=float(a[g].mean()),
                              wm_att=float(a[w].mean()), heldout_rmse_over_sigma=ho["rmse_over_sigma"]))
        rs["levels"][ln] = {kk: [float(np.mean([q[kk] for q in draws])), float(np.std([q[kk] for q in draws], ddof=1))] for kk in draws[0]}
    return rs


def figures(sid, sub):
    out = NB / "figures"
    out.mkdir(parents=True, exist_ok=True)
    mask = sub["mask"]
    zs, note = FG.slices_for(mask.shape[2])
    c, a = A.ld(NB / sid / "lk2d_nb_cbf.nii.gz"), A.ld(NB / sid / "lk2d_nb_att.nii.gz")
    fig, axg = plt.subplots(len(zs), 2, figsize=(12, 12), facecolor="white")
    for i, z in enumerate(zs):
        FG.panel(axg[i, 0], c, mask, z, "CBF")
        FG.panel(axg[i, 1], a, mask, z, "ATT")
    fig.suptitle(f"{sid} - {TITLE} ASL Results (Slices {', '.join(str(z) for z in zs)}){note}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = out / f"{sid}_lk2d_nb.png"
    fig.savefig(p1, dpi=200, facecolor="white")
    plt.close(fig)
    z = zs[1]
    cols = (("NLLS (4 PLD)", R.OUT / sid / "nlls4"), ("NLLS (3 PLD)", R.OUT / sid / "nlls3"),
            ("KIRA-Lite-2D (option-A σ)", R.OUT / sid / "lk2d"), ("KIRA-Lite-2D, no noise input", NB / sid / "lk2d_nb"))
    fig, axg = plt.subplots(2, 4, figsize=(20, 9.5), facecolor="white")
    for j, (lab, base) in enumerate(cols):
        FG.panel(axg[0, j], A.ld(f"{base}_cbf.nii.gz"), mask, z, "CBF")
        FG.panel(axg[1, j], A.ld(f"{base}_att.nii.gz"), mask, z, "ATT")
        axg[0, j].set_title(f"{lab}\n" + axg[0, j].get_title(), fontsize=10)
    fig.suptitle(f"{sid} - NLLS-4 | NLLS-3 | LK2D (option-A σ) | LK2D-NB (slice {z})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p2 = out / f"{sid}_side_by_side_nb_slice{z}.png"
    fig.savefig(p2, dpi=200, facecolor="white")
    plt.close(fig)
    return [p1, p2]


def main():
    torch.backends.cudnn.benchmark = True
    nb, lk = load_nb("cuda"), RI.load_lk2d("cuda")
    old_b = json.loads((R.OUT / "snr.json").read_text())["b"]
    res = {}
    for sid in R.subjects():
        r, sub = subject(sid, nb, lk)
        r["consistency"], r["movement"] = consistency(sid, sub)
        r["snr_b"] = {"LK2D-NB": snr_b(sid, sub, nb), "reused": old_b[sid]}
        r["figures"] = [str(p.relative_to(R.ROOT)) for p in figures(sid, sub)]
        res[sid] = r
        t = r["timing"]
        print(sid, "sigma ignored:", r["sigma_ignored_bit_exact"], "GPU NB %.3f lite %.3f NLLS %.2f" % tuple(
            t["gpu"][k]["mean_s"] for k in ("LK2D-NB", "lite2d_3", "NLLS-3")), flush=True)
        (NB / "nb.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
