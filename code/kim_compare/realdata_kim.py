"""kim-compare Step D: real data (sub-15/16/17, seg2), consistency only (no ground truth). results/kim_compare/README.md.
Inputs identical to the NB seg2 run (code/realdata/seg2/nb_seg2.py :: inputs: dM = Perfusion / 100, mean M0, brain = mask & M0 > 500,
PLDs 1.525 / 2.025 / 3.025 s, 2.525 s held out; Kim ignores sigma and pv). Kim (3 seeds of the chosen variant, driver_state.json)
runs on the whole volume at once (3x3x3 first layer: whole-volume context, as the official test mode), whitening constant from training.
Statistics region brain_x = brain & extracted brain (seg2); GM / WM = brain_x & pv > 0.7 (seg2 Method A pv); tissue = brain_x &
pv_CSF <= 0.5; CSF = brain_x & pv_CSF > 0.7. NB = existing seg2 maps (nb, nb_s2, nb_s3; 3-seed mean nb_mean); NLLS-4 = existing maps.
Stages: infer (GPU) -> results/kim_compare/realdata/<sid>/kim{,_s2,_s3}_{cbf,att}.nii.gz + kim_mean_*; tables; figures.
Output (worktree): results/kim_compare/realdata/realdata.json, realdata.md, figures/<sid>_nb_kim_nlls4_slice20.png
(NIfTI maps are not committed). Usage: python code/kim_compare/realdata_kim.py [infer tables figures]"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "realdata" / "seg2"))
sys.path.insert(0, str(HERE.parent / "realdata"))
sys.path.insert(0, str(HERE))
import s2common as S  # noqa: E402,I001  (envguard first through rd_common)

import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import analysis as A  # noqa: E402
import figures as FG  # noqa: E402
import nb_seg2 as NS  # noqa: E402
import run_inference as RI  # noqa: E402
import eval_kim as EK  # noqa: E402

R = S.R
WT = HERE.parents[1]
OUT = WT / "results" / "kim_compare" / "realdata"
TAGS = ("kim", "kim_s2", "kim_s3")
Z = 20


def kim_runs():
    ds = json.loads((WT / "results" / "kim_compare" / "driver_state.json").read_text())
    return [ds["final"][f"{ds['chosen']}_s{k}"] for k in (1, 2, 3)]


def save(a, sub, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(a.astype(np.float32), sub["affine"]), str(p))


@torch.no_grad()
def st_infer():
    runs = kim_runs()
    nets = [EK.load(r) for r in runs]
    log = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        x = NS.inputs(sub, sid)
        C, Aa = [], []
        zc = za = 0
        br = sub["brain"]
        for tag, (net, pred) in zip(TAGS, nets):
            o = pred(x)
            c, a = RI.xyz(o["cbf"][0]), RI.xyz(o["att"][0])
            zc += float((c[br] == 0).mean()) / 3
            za += float((a[br] == 0).mean()) / 3
            c[~br], a[~br] = np.nan, np.nan
            save(c, sub, OUT / sid / f"{tag}_cbf.nii.gz")
            save(a, sub, OUT / sid / f"{tag}_att.nii.gz")
            C.append(c)
            Aa.append(a)
        save(np.mean(C, 0), sub, OUT / sid / "kim_mean_cbf.nii.gz")
        save(np.mean(Aa, 0), sub, OUT / sid / "kim_mean_att.nii.gz")
        log[sid] = dict(zero_share_brain_mean_over_seeds=dict(cbf=zc, att=za), runs=runs)
        print(sid, "Kim maps saved", log[sid], flush=True)
    (OUT / "infer_log.json").write_text(json.dumps(log, indent=1))


def regions(sid, sub):
    pv, bx, g, w = NS.regions(sid, sub)
    return pv, bx, g, w, bx & (pv[2] <= 0.5), bx & (pv[2] > 0.7)


def block(c, a, sub, g, w, bx, tis, csf, s25):
    t = A.tissue(c, a, g, w, bx)
    return dict(GM_cbf=t["GM"]["cbf_mean"], WM_cbf=t["WM"]["cbf_mean"], GM_att=t["GM"]["att_mean"], WM_att=t["WM"]["att_mean"],
                gm_wm_ratio=t["gm_wm_cbf_ratio"], cbf_gt100_tissue=float((c[tis] > 100).mean()), csf_cbf_median=float(np.median(c[csf])),
                heldout={k: A.heldout(c, a, sub, s, s25)["rmse_over_sigma"] for k, s in (("brain", bx), ("GM", g), ("WM", w))})


def st_tables():
    res = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        pv, bx, g, w, tis, csf = regions(sid, sub)
        s25 = json.loads((R.OUT / sid / "run.json").read_text())["sigma"][str(R.HELD_OUT)]
        src = {"LK2D-NB (3-seed mean)": S.OUT2 / sid / "nb_mean", "Kim H-CNN (3-seed mean)": OUT / sid / "kim_mean",
               "NLLS-4 (uses 2.525 s)": R.OUT / sid / "nlls4", "NLLS-3": R.OUT / sid / "nlls3"}
        rr = dict(n=dict(brain_x=int(bx.sum()), gm=int(g.sum()), wm=int(w.sum()), tissue=int(tis.sum()), csf=int(csf.sum())), models={})
        for nm, base in src.items():
            rr["models"][nm] = block(A.ld(f"{base}_cbf.nii.gz"), A.ld(f"{base}_att.nii.gz"), sub, g, w, bx, tis, csf, s25)
        for fam, tags, d in (("LK2D-NB", ("nb", "nb_s2", "nb_s3"), S.OUT2 / sid), ("Kim H-CNN", TAGS, OUT / sid)):
            per = {t: block(A.ld(d / f"{t}_cbf.nii.gz"), A.ld(d / f"{t}_att.nii.gz"), sub, g, w, bx, tis, csf, s25) for t in tags}
            rr["models"][f"{fam} (3-seed mean)"]["seed_sd"] = {
                k: float(np.std([p[k] for p in per.values()], ddof=1)) for k in ("GM_cbf", "WM_cbf", "GM_att", "WM_att", "gm_wm_ratio")}
            rr["models"][f"{fam} (3-seed mean)"]["seed_sd"]["heldout_brain"] = float(np.std([p["heldout"]["brain"] for p in per.values()], ddof=1))
        res[sid] = rr
    (OUT / "realdata.json").write_text(json.dumps(res, indent=1))
    L = ["# Real data (sub-15/16/17, seg2): LK2D-NB vs Kim H-CNN vs NLLS (consistency only, no ground truth)", "",
         "brain_x = brain & extracted brain; GM / WM = brain_x & pv > 0.7; tissue = brain_x & pv_CSF <= 0.5; CSF = brain_x & pv_CSF > 0.7. "
         "Held-out 2.525 s: RMSE of the Buxton re-synthesis from each method's CBF / ATT, in units of sigma_2525 (NLLS-4 used that PLD). "
         "NB and Kim: 3-seed mean maps (seed SD in brackets).", "",
         "| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT (s) | WM ATT (s) | CBF > 100 (tissue) | CSF CBF median | held-out brain | GM | WM |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for nm, m in r["models"].items():
            sd = m.get("seed_sd")
            e = (lambda k, d: f" ({sd[k]:.{d}f})") if sd else (lambda k, d: "")
            h = m["heldout"]
            L.append(f"| {sid} | {nm} | {m['GM_cbf']:.1f}{e('GM_cbf', 1)} | {m['WM_cbf']:.1f}{e('WM_cbf', 1)} | {m['gm_wm_ratio']:.2f}{e('gm_wm_ratio', 2)} | "
                     f"{m['GM_att']:.2f}{e('GM_att', 2)} | {m['WM_att']:.2f}{e('WM_att', 2)} | {m['cbf_gt100_tissue']:.4f} | {m['csf_cbf_median']:.1f} | "
                     f"{h['brain']:.2f}{e('heldout_brain', 2)} | {h['GM']:.2f} | {h['WM']:.2f} |")
    (OUT / "realdata.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


def panel(ax, vol, bx, csf, z, kind, title):
    """figures_seg2 style (jet, CBF 0-80, ATT 0.5-3.0, white outside the brain) with CSF voxels grey."""
    s = np.where(bx[:, :, z] & ~csf[:, :, z], vol[:, :, z], np.nan)
    v = s[np.isfinite(s)]
    lo, hi = (np.percentile(v, 1), np.percentile(v, 99)) if v.size else (np.nan, np.nan)
    grey = np.where(csf[:, :, z], 1.0, np.nan)
    ax.imshow(np.rot90(grey), cmap=matplotlib.colors.ListedColormap(["#9a9a9a"]), vmin=0, vmax=1)
    im = ax.imshow(np.rot90(s), cmap=FG.cmap(), vmin=0 if kind == "CBF" else 0.5, vmax=80 if kind == "CBF" else 3.0)
    unit, d = ("ml/100g/min", 1) if kind == "CBF" else ("s", 2)
    ax.set_title(f"{title}\n{kind} Slice {z} ({lo:.{d}f}-{hi:.{d}f} {unit})", fontsize=10)
    ax.axis("off")
    plt.colorbar(im, ax=ax)


def st_figures():
    fd = OUT / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    for sid in R.subjects():
        sub = R.load_subject(sid)
        pv, bx, g, w, tis, csf = regions(sid, sub)
        z = FG.slices_for(bx.shape[2])[0][1]
        cols = (("LK2D-NB, 3-seed mean", S.OUT2 / sid / "nb_mean"), ("Kim H-CNN, 3-seed mean", OUT / sid / "kim_mean"),
                ("NLLS (4 PLD)", R.OUT / sid / "nlls4"))
        fig, axg = plt.subplots(2, 3, figsize=(16, 10), facecolor="white")
        for j, (lab, base) in enumerate(cols):
            panel(axg[0, j], A.ld(f"{base}_cbf.nii.gz"), bx, csf, z, "CBF", lab)
            panel(axg[1, j], A.ld(f"{base}_att.nii.gz"), bx, csf, z, "ATT", lab)
        fig.suptitle(f"{sid} - LK2D-NB | Kim H-CNN | NLLS-4 (slice {z}; seg2; CSF pv > 0.7 grey)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        p = fd / f"{sid}_nb_kim_nlls4_slice{z}.png"
        fig.savefig(p, dpi=150, facecolor="white")
        plt.close(fig)
        print(p, flush=True)


STAGES = dict(infer=st_infer, tables=st_tables, figures=st_figures)

if __name__ == "__main__":
    for st in (sys.argv[1:] or list(STAGES)):
        STAGES[st]()
