"""LK2D-NB (3 seeds) on the real data with the seg2 tissue fractions (results/lite2d_nb_3seed/README.md "Real data" and
amendment 1). Inputs as the seg2 run (code/realdata/seg2/infer2.py -> run_inference.build_inputs): Method A pv, dM =
Perfusion / 100, mean M0, brain = mask & M0 > 500 (model region), PLDs 1.525 / 2.025 / 3.025 s (2.525 s held out); a
placeholder sigma (1.0) is passed and ignored (checked bit-exact against option-A sigma x 1 and x 2 for every seed and subject).
Statistics region brain_x = brain & extracted brain (seg2/<sub>/brain_extracted_A.nii.gz); GM / WM = brain_x & pv > 0.7.
Stages (argv; default all, in order):
  means    lite2d_3 3-seed mean maps from the seg2 seed maps (lk2d, lk2d_s2, lk2d_s3) -> <sub>/lk2d_mean_*      (CPU)
  infer    NB maps per seed -> <sub>/nb{,_s2,_s3}_*; 3-seed mean -> <sub>/nb_mean_*                         (GPU)
  timing   GPU (3 warm-ups + 10 runs) and CPU fp32 for NB (seed 1), lite2d_3 (seed 1) and NLLS-3            (GPU / CPU)
  snr      SNR (b) at levels below native SNR (code/realdata/snr.py noise and seeds), 5 draws: NB 3-seed mean and
           lite2d_3 3-seed mean (seg2 pv, sigma_eff), change vs their own native mean maps; NLLS-3 reused    (GPU)
  tables   tissue statistics, agreement with NLLS-4, held-out 2.525 s, seed variability                     (CPU)
  figures  reference style from the 3-seed mean maps -> seg2/figures_nb/                                    (CPU)
Output: results/realdata/seg2/nb_seg2.json, nb_tables.md, figures_nb/.
Usage: python code/realdata/seg2/nb_seg2.py [means infer timing snr tables figures]"""
from __future__ import annotations

import copy
import json
import sys
import time

import s2common as S  # noqa: I001

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import analysis as A  # noqa: E402
import common  # noqa: E402
import config  # noqa: E402
import figures as FG  # noqa: E402
import methods as MT  # noqa: E402
import model_lite2d_nb as NBM  # noqa: E402
import run_inference as RI  # noqa: E402
import infer2 as I2  # noqa: E402

R = S.R
NB_RUNS = {"nb": "lite2d_nb_3", "nb_s2": "lite2d_nb_3_s2", "nb_s3": "lite2d_nb_3_s3"}
LK_TAGS = ("lk2d", "lk2d_s2", "lk2d_s3")
KEYS = ("cbf", "att", "cbf_sd", "att_sd", "flag")
DRAWS = 5
LEVELS = ["10", "20", "30", "40", "50"]
FIGD = S.OUT2 / "figures_nb"
JS = S.OUT2 / "nb_seg2.json"


def load_nb(run, dev="cuda"):
    cfg = config.load(str(R.ROOT / "configs" / f"{run}.yaml"))
    net = NBM.KiraLite2DNB(cfg).to(dev).eval()
    common.load_weights(net, MT.CK / run / "best.pt")
    return net


def state():
    return json.loads(JS.read_text(encoding="utf-8")) if JS.exists() else {}


def put(key, val):
    s = state()
    s[key] = val
    JS.write_text(json.dumps(s, indent=1), encoding="utf-8")


def regions(sid, sub):
    pv = S.load_pv(S.OUT2 / sid / "pv.nii.gz")
    xb = A.ld(S.OUT2 / sid / "brain_extracted_A.nii.gz") > 0.5
    bx = sub["brain"] & xb
    return pv, bx, bx & (pv[0] > 0.7), bx & (pv[1] > 0.7)


def inputs(sub, sid, sig=None, mult=1.0):
    pv = S.load_pv(S.OUT2 / sid / "pv.nii.gz") * sub["mask"][None]
    s = sig if sig is not None else {p: 1.0 for p in R.PLD_MS}
    return RI.build_inputs(sub, R.MODEL_PLDS, s, pv, sig_mult=mult)


def mean_maps(sid, sub, tags, out_tag):
    for k in KEYS:
        a = np.mean([A.ld(S.OUT2 / sid / f"{t}_{k}.nii.gz") for t in tags], 0)
        R.save_nii(a, sub, S.OUT2 / sid / f"{out_tag}_{k}.nii.gz")


def st_means():
    for sid in R.subjects():
        mean_maps(sid, R.load_subject(sid), LK_TAGS, "lk2d_mean")
        print("lite2d_3 mean maps", sid, flush=True)


def st_infer():
    torch.backends.cudnn.benchmark = True
    nets = {t: load_nb(r) for t, r in NB_RUNS.items()}
    chk = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        sig = {p: v["sigma"] for p, v in R.sigma_k(sub).items()}
        x = inputs(sub, sid)
        for t, net in nets.items():
            o = RI.run_lk2d(net, x)
            I2.save(sub, t, o)
            same = {}
            for lab, m in (("optionA", 1.0), ("x2", 2.0)):
                o2 = RI.run_lk2d(net, inputs(sub, sid, sig, m))
                same[lab] = all(torch.equal(o[k], o2[k]) for k in o)
            chk[f"{sid}/{t}"] = same
            print(sid, t, "sigma ignored bit-exact:", same, flush=True)
        mean_maps(sid, sub, tuple(NB_RUNS), "nb_mean")
    put("sigma_ignored_bit_exact", chk)


def st_timing():
    torch.backends.cudnn.benchmark = True
    nb, lk = load_nb(NB_RUNS["nb"]), RI.load_lk2d("cuda")
    res = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        sig = {p: v["sigma"] for p, v in R.sigma_k(sub).items()}
        xn, xa = inputs(sub, sid), inputs(sub, sid, sig)
        sn = [sig[p] / float(xa["m0med"]) for p in R.MODEL_PLDS]
        pl = [R.PLD_S[p] for p in R.MODEL_PLDS]
        g = {"LK2D-NB": RI.bench(lambda x: RI.run_lk2d(nb, x), xn, "cuda"), "lite2d_3": RI.bench(lambda x: RI.run_lk2d(lk, x), xa, "cuda"),
             "NLLS-3": RI.bench(lambda x: RI.run_nlls(x, pl, sn), xa, "cuda", 1, 3)}
        cpu = {}
        for nm, net, x in (("LK2D-NB", nb, xn), ("lite2d_3", lk, xa)):
            nc = copy.deepcopy(net).cpu().float()
            xc = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in x.items()}
            t1 = time.perf_counter()
            RI.run_lk2d(nc, xc)
            one = time.perf_counter() - t1
            w, r = (3, 10) if one < 20 else (1, 3)
            cpu[nm] = RI.bench(lambda xx: RI.run_lk2d(nc, xx), xc, "cpu", w, r)
            del nc, xc
        xc = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in xa.items()}
        t1 = time.perf_counter()
        RI.run_nlls(xc, pl, sn)
        one = time.perf_counter() - t1
        cpu["NLLS-3"] = RI.bench(lambda xx: RI.run_nlls(xx, pl, sn), xc, "cpu", *((3, 10) if one < 20 else (1, 3)))
        res[sid] = dict(gpu=g, cpu=cpu, brain_voxels=int(sub["brain"].sum()))
        print(sid, "GPU", {k: round(v["mean_s"], 3) for k, v in g.items()}, "CPU", {k: round(v["mean_s"], 2) for k, v in cpu.items()}, flush=True)
    put("timing", res)


def st_snr():
    torch.backends.cudnn.benchmark = True
    nbs = [load_nb(r) for r in NB_RUNS.values()]
    lks = [I2.load_lk(I2.LK_RUNS[t]) for t in LK_TAGS]
    an = json.loads((R.OUT / "analysis.json").read_text(encoding="utf-8"))
    old_b = json.loads((R.OUT / "snr.json").read_text(encoding="utf-8"))["b"]
    res = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        _, bx, g, w = regions(sid, sub)
        br = sub["brain"]
        s0 = an[sid]["snr_native"]
        sig = {int(k): v for k, v in an[sid]["sigma"].items()}
        nat = {"LK2D-NB": (A.ld(S.OUT2 / sid / "nb_mean_cbf.nii.gz"), A.ld(S.OUT2 / sid / "nb_mean_att.nii.gz")),
               "lite2d_3": (A.ld(S.OUT2 / sid / "lk2d_mean_cbf.nii.gz"), A.ld(S.OUT2 / sid / "lk2d_mean_att.nii.gz"))}
        rs = dict(snr_native=s0, levels={}, nlls3_reused=old_b[sid])
        for ln in LEVELS:
            s = float(ln)
            if s >= s0:
                rs["levels"][ln] = f"N/A (native SNR = {s0:.1f})"
                continue
            f = s0 / s
            sig_eff = {p: sig[p] * f for p in sig}
            draws = {"LK2D-NB": [], "lite2d_3": []}
            for k in range(DRAWS):
                rng = np.random.default_rng(1000 * int(ln) + k)              # code/realdata/snr.py seeds
                noisy = dict(sub)
                noisy["dm"] = {p: (sub["dm"][p] + rng.normal(0, np.sqrt(sig_eff[p] ** 2 - sig[p] ** 2), sub["shape"]) if p in R.MODEL_PLDS
                                   else sub["dm"][p]) for p in R.PLD_MS}
                for nm, nets, sg in (("LK2D-NB", nbs, None), ("lite2d_3", lks, sig_eff)):
                    x = inputs(noisy, sid, sg)
                    outs = [RI.run_lk2d(n, x) for n in nets]
                    c = np.mean([RI.xyz(o["cbf"][0]) for o in outs], 0).astype(np.float64)
                    a = np.mean([RI.xyz(o["att"][0]) for o in outs], 0).astype(np.float64)
                    c0, a0 = nat[nm]
                    q = {}
                    for rn, rg in (("brain_x", bx), ("brain", br)):
                        dc, da = c[rg] - c0[rg], a[rg] - a0[rg]
                        q[rn] = dict(cbf_rmse=float(np.sqrt(np.mean(dc ** 2))), cbf_bias=float(dc.mean()),
                                     att_rmse=float(np.sqrt(np.mean(da ** 2))), att_bias=float(da.mean()))
                    q["gm_cbf"], q["wm_cbf"], q["gm_att"], q["wm_att"] = float(c[g].mean()), float(c[w].mean()), float(a[g].mean()), float(a[w].mean())
                    q["heldout_brain_x"] = A.heldout(c, a, sub, bx, sig[R.HELD_OUT])["rmse_over_sigma"]
                    draws[nm].append(q)
            agg = {}
            for nm, dl in draws.items():
                flat = [{**{f"{rn}_{kk}": v for rn in ("brain_x", "brain") for kk, v in d[rn].items()},
                         **{kk: d[kk] for kk in ("gm_cbf", "wm_cbf", "gm_att", "wm_att", "heldout_brain_x")}} for d in dl]
                agg[nm] = {kk: [float(np.mean([x[kk] for x in flat])), float(np.std([x[kk] for x in flat], ddof=1))] for kk in flat[0]}
            rs["levels"][ln] = agg
            print(sid, ln, {nm: round(v["brain_x_cbf_rmse"][0], 2) for nm, v in agg.items()}, flush=True)
        res[sid] = rs
    put("snr_b", res)


def stats_block(c, a, sub, g, w, bx, s25, flag=None):
    m = A.tissue(c, a, g, w, bx)
    m["heldout"] = {k: A.heldout(c, a, sub, s, s25) for k, s in (("GM", g), ("WM", w), ("brain_x", bx), ("brain", sub["brain"]))}
    if flag is not None:
        m["flag_frac"] = float((flag[bx] > 0.5).mean())
    return m


def st_tables():
    res = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        pv, bx, g, w = regions(sid, sub)
        s25 = json.loads((R.OUT / sid / "run.json").read_text())["sigma"][str(R.HELD_OUT)]
        src = {"LK2D-NB": S.OUT2 / sid / "nb_mean", "lite2d_3": S.OUT2 / sid / "lk2d_mean", "NLLS-3": R.OUT / sid / "nlls3", "NLLS-4": R.OUT / sid / "nlls4"}
        maps, rr = {}, dict(n_brain_x=int(bx.sum()), n_brain=int(sub["brain"].sum()), n_gm=int(g.sum()), n_wm=int(w.sum()),
                            fractions_brain_x=S.fractions(pv, bx), models={})
        for nm, base in src.items():
            c, a = A.ld(f"{base}_cbf.nii.gz"), A.ld(f"{base}_att.nii.gz")
            maps[nm] = (c, a)
            rr["models"][nm] = stats_block(c, a, sub, g, w, bx, s25, A.ld(f"{base}_flag.nii.gz"))
        c4, a4 = maps["NLLS-4"]
        for nm in ("LK2D-NB", "lite2d_3", "NLLS-3"):
            c, a = maps[nm]
            ag = {}
            for t, x, y in (("CBF", c[bx], c4[bx]), ("ATT", a[bx], a4[bx])):
                dd = x - y
                ag[t] = dict(ccc=A.ccc(x, y), mean_diff=float(dd.mean()), loa=[float(dd.mean() - 1.96 * dd.std()), float(dd.mean() + 1.96 * dd.std())])
            rr["models"][nm]["agree_nlls4"] = ag
        for fam, tags in (("LK2D-NB", tuple(NB_RUNS)), ("lite2d_3", LK_TAGS)):
            per = {}
            C, Aa = [], []
            for t in tags:
                c, a = A.ld(S.OUT2 / sid / f"{t}_cbf.nii.gz"), A.ld(S.OUT2 / sid / f"{t}_att.nii.gz")
                C.append(c[bx])
                Aa.append(a[bx])
                m = stats_block(c, a, sub, g, w, bx, s25)
                per[t] = dict(GM_cbf=m["GM"]["cbf_mean"], WM_cbf=m["WM"]["cbf_mean"], GM_att=m["GM"]["att_mean"], WM_att=m["WM"]["att_mean"],
                              ratio=m["gm_wm_cbf_ratio"], heldout_brain_x=m["heldout"]["brain_x"]["rmse_over_sigma"],
                              implausible_cbf=m["implausible_cbf_frac"], implausible_att=m["implausible_att_frac"])
            rr["models"][fam]["seeds"] = dict(per_seed=per, mean={k: float(np.mean([p[k] for p in per.values()])) for k in per[tags[0]]},
                                              sd={k: float(np.std([p[k] for p in per.values()], ddof=1)) for k in per[tags[0]]},
                                              voxel_sd_median=dict(CBF=float(np.median(np.std(np.stack(C), 0, ddof=1))),
                                                                   ATT=float(np.median(np.std(np.stack(Aa), 0, ddof=1)))))
        res[sid] = rr
    put("tables", res)
    write_md()


def write_md():
    s = state()
    T = s["tables"]
    L = ["# LK2D-NB (3 seeds) on the real data, seg2 tissue fractions", "",
         "Statistics region brain_x = brain & extracted brain (Method A); GM / WM = brain_x & pv > 0.7. NB and lite2d_3 = 3-seed mean maps "
         "(per-seed SD in brackets where given); NLLS maps unchanged. Held-out residual in units of σ_2525 (option A; σ is not a model input for NB).", "",
         "## Tissue statistics", "", "| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT (s) | WM ATT (s) | CBF implausible | ATT at bounds | flag > 0.5 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sid, r in T.items():
        for nm, m in r["models"].items():
            sd = m.get("seeds", {}).get("sd")
            ex = (lambda k: f" ({sd[k]:.2f})") if sd else (lambda k: "")
            L.append(f"| {sid} | {nm} | {m['GM']['cbf_mean']:.1f}{ex('GM_cbf')} | {m['WM']['cbf_mean']:.1f}{ex('WM_cbf')} | {m['gm_wm_cbf_ratio']:.2f}{ex('ratio')} | "
                     f"{m['GM']['att_mean']:.2f}{ex('GM_att')} | {m['WM']['att_mean']:.2f}{ex('WM_att')} | {m['implausible_cbf_frac']:.4f} | {m['implausible_att_frac']:.4f} | "
                     f"{m.get('flag_frac', float('nan')):.3f} |")
    L += ["", "## Held-out 2.525 s check (RMSE/σ, bias/σ, r)", "",
          "| Subject | Method | GM | WM | brain_x | brain (old region) |", "|---|---|---|---|---|---|"]
    for sid, r in T.items():
        for nm, m in r["models"].items():
            h = m["heldout"]
            cell = lambda q: f"{q['rmse_over_sigma']:.2f} / {q['bias_over_sigma']:+.2f} / {q['r']:.3f}"  # noqa: E731
            L.append(f"| {sid} | {nm}{' (used 2.525 s)' if nm == 'NLLS-4' else ''} | {cell(h['GM'])} | {cell(h['WM'])} | {cell(h['brain_x'])} | {cell(h['brain'])} |")
    L += ["", "## Agreement with NLLS-4 (brain_x)", "", "| Subject | Method | CBF CCC | CBF mean diff | CBF LoA | ATT CCC | ATT mean diff (s) | ATT LoA (s) |",
          "|---|---|---|---|---|---|---|---|"]
    for sid, r in T.items():
        for nm in ("LK2D-NB", "lite2d_3", "NLLS-3"):
            a = r["models"][nm]["agree_nlls4"]
            L.append(f"| {sid} | {nm} | {a['CBF']['ccc']:.3f} | {a['CBF']['mean_diff']:+.2f} | [{a['CBF']['loa'][0]:.1f}, {a['CBF']['loa'][1]:.1f}] | "
                     f"{a['ATT']['ccc']:.3f} | {a['ATT']['mean_diff']:+.3f} | [{a['ATT']['loa'][0]:.2f}, {a['ATT']['loa'][1]:.2f}] |")
    L += ["", "## Seed variability (SD across the 3 seeds; voxel-wise SD = median over brain_x)", "",
          "| Subject | Model | SD GM CBF | SD WM CBF | SD GM ATT | SD WM ATT | SD held-out | median voxel SD CBF | median voxel SD ATT |", "|---|---|---|---|---|---|---|---|---|"]
    for sid, r in T.items():
        for nm in ("LK2D-NB", "lite2d_3"):
            q = r["models"][nm]["seeds"]
            sd = q["sd"]
            L.append(f"| {sid} | {nm} | {sd['GM_cbf']:.2f} | {sd['WM_cbf']:.2f} | {sd['GM_att']:.3f} | {sd['WM_att']:.3f} | {sd['heldout_brain_x']:.3f} | "
                     f"{q['voxel_sd_median']['CBF']:.2f} | {q['voxel_sd_median']['ATT']:.3f} |")
    if "timing" in s:
        L += ["", "## Timing (s; GPU GTX 1650 3 warm-ups + mean ± SD of 10 runs, NLLS-3 GPU 1 + 3; CPU fp32)", "",
              "| Subject | brain voxels | NB GPU | lite2d_3 GPU | NLLS-3 GPU | NB CPU | lite2d_3 CPU | NLLS-3 CPU |", "|---|---|---|---|---|---|---|---|"]
        for sid, t in s["timing"].items():
            g, c = t["gpu"], t["cpu"]
            f = lambda q, d: f"{q['mean_s']:.{d}f} ± {q['sd_s']:.{d}f}"  # noqa: E731
            L.append(f"| {sid} | {t['brain_voxels']:,} | {f(g['LK2D-NB'], 3)} | {f(g['lite2d_3'], 3)} | {f(g['NLLS-3'], 2)} | {f(c['LK2D-NB'], 2)} | "
                     f"{f(c['lite2d_3'], 2)} | {f(c['NLLS-3'], 2)} |")
    if "snr_b" in s:
        L += ["", "## SNR (b): noise injection (5 draws; change vs each model's own native 3-seed-mean maps; NLLS-3 from snr.json, old region)", "",
              "| Subject | SNR | Model | CBF RMSE brain_x | CBF bias | ATT RMSE brain_x | ATT bias | CBF RMSE (old brain) | ATT RMSE (old brain) | GM CBF | WM CBF | held-out brain_x |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for sid, r in s["snr_b"].items():
            for ln, v in r["levels"].items():
                if isinstance(v, str):
                    L.append(f"| {sid} | {ln} | all | {v} | | | | | | | | |")
                    continue
                for nm, q in v.items():
                    L.append(f"| {sid} | {ln} | {nm} | {q['brain_x_cbf_rmse'][0]:.2f} ± {q['brain_x_cbf_rmse'][1]:.2f} | {q['brain_x_cbf_bias'][0]:+.2f} | "
                             f"{q['brain_x_att_rmse'][0]:.3f} ± {q['brain_x_att_rmse'][1]:.3f} | {q['brain_x_att_bias'][0]:+.3f} | {q['brain_cbf_rmse'][0]:.2f} | "
                             f"{q['brain_att_rmse'][0]:.3f} | {q['gm_cbf'][0]:.1f} | {q['wm_cbf'][0]:.1f} | {q['heldout_brain_x'][0]:.2f} |")
                nl = r["nlls3_reused"]["levels"].get(ln, {}).get("NLLS-3") if isinstance(r["nlls3_reused"].get("levels", {}).get(ln), dict) else None
                if nl:
                    L.append(f"| {sid} | {ln} | NLLS-3 (reused) | | {nl['cbf_bias'][0]:+.2f} | | {nl['att_bias'][0]:+.3f} | {nl['cbf_rmse'][0]:.2f} | "
                             f"{nl['att_rmse'][0]:.3f} | {nl['gm_cbf'][0]:.1f} | {nl['wm_cbf'][0]:.1f} | |")
    (S.OUT2 / "nb_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


def panel(ax, vol, mask, z, kind):
    FG.panel(ax, vol, mask, z, kind)


def st_figures():
    FIGD.mkdir(parents=True, exist_ok=True)
    paths = []
    for sid in R.subjects():
        sub = R.load_subject(sid)
        _, bx, _, _ = regions(sid, sub)
        zs, note = FG.slices_for(bx.shape[2])
        c, a = A.ld(S.OUT2 / sid / "nb_mean_cbf.nii.gz"), A.ld(S.OUT2 / sid / "nb_mean_att.nii.gz")
        fig, axg = plt.subplots(len(zs), 2, figsize=(12, 12), facecolor="white")
        for i, z in enumerate(zs):
            panel(axg[i, 0], c, bx, z, "CBF")
            panel(axg[i, 1], a, bx, z, "ATT")
        fig.suptitle(f"{sid} - KIRA-Lite-2D-NB (3 PLD) ASL Results (Slices {', '.join(str(z) for z in zs)}){note}", fontsize=13, fontweight="bold")
        fig.tight_layout()
        p = FIGD / f"{sid}_lk2d_nb_3seed.png"
        fig.savefig(p, dpi=200, facecolor="white")
        plt.close(fig)
        paths.append(p)
        z = zs[1]
        cols = (("NLLS (4 PLD)", R.OUT / sid / "nlls4"), ("NLLS (3 PLD)", R.OUT / sid / "nlls3"),
                ("KIRA-Lite-2D, 3-seed mean (seg2)", S.OUT2 / sid / "lk2d_mean"), ("KIRA-Lite-2D-NB, 3-seed mean", S.OUT2 / sid / "nb_mean"))
        fig, axg = plt.subplots(2, 4, figsize=(20, 9.5), facecolor="white")
        for j, (lab, base) in enumerate(cols):
            panel(axg[0, j], A.ld(f"{base}_cbf.nii.gz"), bx, z, "CBF")
            panel(axg[1, j], A.ld(f"{base}_att.nii.gz"), bx, z, "ATT")
            axg[0, j].set_title(f"{lab}\n" + axg[0, j].get_title(), fontsize=10)
        fig.suptitle(f"{sid} - NLLS-4 | NLLS-3 | lite2d_3 (3-seed) | LK2D-NB (3-seed) (slice {z}; seg2)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        p = FIGD / f"{sid}_side_by_side_slice{z}.png"
        fig.savefig(p, dpi=200, facecolor="white")
        plt.close(fig)
        paths.append(p)
    put("figures", [str(p.relative_to(R.ROOT)) for p in paths])
    print("\n".join(str(p) for p in paths))


STAGES = dict(means=st_means, infer=st_infer, timing=st_timing, snr=st_snr, tables=st_tables, figures=st_figures)

if __name__ == "__main__":
    for st in (sys.argv[1:] or list(STAGES)):
        STAGES[st]()
