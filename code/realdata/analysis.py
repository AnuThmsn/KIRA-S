"""Real-data consistency analysis (results/realdata/README.md section 4). No ground truth.
Per subject and method (LK2D, kira3_fix, NLLS-3, NLLS-4), inside brain = brain_mask & M0 > 500:
- tissue statistics: mean ± SD of CBF and ATT in GM (pv_GM > 0.7) and WM (pv_WM > 0.7); GM/WM CBF ratio; implausible fraction
  (CBF < 0 or > 150; ATT <= 0.11 or >= 3.99 s); native SNR = median GM dM(2.025) / sigma_2025;
- agreement with NLLS-4 (brain): CCC, mean difference, Bland-Altman limits (mean ± 1.96 SD), CBF and ATT;
- held-out 2.525 s check: dM_pred = buxton(CBF, ATT, 2.525 s) x voxel M0 (dM units) vs measured Perfusion_2525 / 100:
  RMSE, RMSE / sigma_2525, mean residual / sigma_2525 and Pearson r in GM, WM and brain (NLLS-4 used 2.525 s: not held out);
- LK2D sensitivity (sigma x 0.5, x 2, / 0.655; no-anatomy pv): GM/WM CBF and ATT and the held-out residual.
Output (local): results/realdata/analysis.json, results/realdata/tables.md.
Usage: python code/realdata/analysis.py"""
from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import torch

import rd_common as R
import physics as ph

MODELS = (("LK2D", "lk2d"), ("kira3_fix", "kira3_fix"), ("NLLS-3", "nlls3"), ("NLLS-4", "nlls4"))
SENS = (("σ × 0.5", "sigx0p5"), ("σ × 2", "sigx2"), ("σ / 0.655", "sigd0p655"), ("no-anatomy pv", "noanat"))


def ld(p):
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float64)


def ccc(a, b):
    ma, mb = a.mean(), b.mean()
    return float(2 * np.mean((a - ma) * (b - mb)) / (a.var() + b.var() + (ma - mb) ** 2))


def heldout(cbf, att, sub, sel, sig):
    c, a = torch.as_tensor(cbf[sel]), torch.as_tensor(att[sel])
    pred = ph.buxton(c, a, R.PLD_S[R.HELD_OUT]).numpy() * sub["m0"][sel]
    meas = sub["dm"][R.HELD_OUT][sel]
    r = pred - meas
    rmse = float(np.sqrt(np.mean(r ** 2)))
    return dict(rmse=rmse, rmse_over_sigma=rmse / sig, bias_over_sigma=float(r.mean() / sig), r=float(np.corrcoef(pred, meas)[0, 1]),
                mean_pred=float(pred.mean()), mean_meas=float(meas.mean()), n=int(sel.sum()))


def tissue(c, a, g, w, br):
    out = {}
    for nm, s in (("GM", g), ("WM", w)):
        out[nm] = dict(cbf_mean=float(c[s].mean()), cbf_sd=float(c[s].std()), att_mean=float(a[s].mean()), att_sd=float(a[s].std()), n=int(s.sum()))
    out["gm_wm_cbf_ratio"] = out["GM"]["cbf_mean"] / out["WM"]["cbf_mean"]
    out["implausible_cbf_frac"] = float(((c[br] < 0) | (c[br] > 150)).mean())
    out["implausible_att_frac"] = float(((a[br] <= 0.11) | (a[br] >= 3.99)).mean())
    return out


def main():
    res = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        d = R.OUT / sid
        run = json.loads((d / "run.json").read_text())
        sig = run["sigma"]
        pv = ld(d / "pv.nii.gz")
        br = sub["brain"]
        g, w = br & (pv[..., 0] > 0.7), br & (pv[..., 1] > 0.7)
        s25 = sig[str(R.HELD_OUT)]
        rr = dict(snr_native=float(np.median(sub["dm"][2025][g]) / sig["2025"]), sigma=sig, n_gm=int(g.sum()), n_wm=int(w.sum()),
                  n_brain=int(br.sum()), models={}, sens={}, timing=run["timing"], kira3_fix_mode=run.get("kira3_fix_mode"))
        maps = {}
        for nm, tag in MODELS:
            c, a = ld(d / f"{tag}_cbf.nii.gz"), ld(d / f"{tag}_att.nii.gz")
            maps[nm] = (c, a)
            m = tissue(c, a, g, w, br)
            m["heldout"] = {k: heldout(c, a, sub, s, s25) for k, s in (("GM", g), ("WM", w), ("brain", br))}
            m["flag_frac"] = float((ld(d / f"{tag}_flag.nii.gz")[br] > 0.5).mean())
            rr["models"][nm] = m
        c4, a4 = maps["NLLS-4"]
        for nm in ("LK2D", "kira3_fix", "NLLS-3"):
            c, a = maps[nm]
            ag = {}
            for t, x, y in (("CBF", c[br], c4[br]), ("ATT", a[br], a4[br])):
                dd = x - y
                ag[t] = dict(ccc=ccc(x, y), mean_diff=float(dd.mean()), loa=[float(dd.mean() - 1.96 * dd.std()), float(dd.mean() + 1.96 * dd.std())])
            rr["models"][nm]["agree_nlls4"] = ag
        for lab, tag in SENS:
            c, a = ld(d / "sens" / f"lk2d_{tag}_cbf.nii.gz"), ld(d / "sens" / f"lk2d_{tag}_att.nii.gz")
            m = tissue(c, a, g, w, br)
            m["heldout"] = {k: heldout(c, a, sub, s, s25) for k, s in (("GM", g), ("WM", w), ("brain", br))}
            rr["sens"][lab] = m
        res[sid] = rr
    (R.OUT / "analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    tables(res)


def tables(res):
    L = ["# Real-data tables (local only)", ""]
    L += ["## Timing (s; GPU GTX 1650, AMP fp16 for KIRA; CPU fp32)", "",
          "| Subject | brain voxels | load + preprocess | segmentation (one-off) | LK2D GPU (mean ± SD, 10 runs) | kira3_fix GPU | LK2D CPU | kira3_fix CPU | NLLS-3 GPU | NLLS-4 GPU | LK2D voxels/s (GPU) | peak VRAM LK2D / kira3_fix (GB) | total LK2D / kira3_fix / NLLS-3 / NLLS-4 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        t = r["timing"]
        lp, sg = t["load_preprocess_s"], t["segmentation_s"]
        g1, g2, c1, c2 = t["LK2D_gpu"], t["kira3_fix_gpu"], t["cpu"]["LK2D"], t["cpu"]["kira3_fix"]
        n3, n4 = t["NLLS-3_gpu"]["mean_s"], t["NLLS-4_gpu"]["mean_s"]
        L.append(f"| {sid} | {r['n_brain']:,} | {lp:.2f} | {sg:.0f} | {g1['mean_s']:.3f} ± {g1['sd_s']:.3f} | {g2['mean_s']:.3f} ± {g2['sd_s']:.3f} | "
                 f"{c1['mean_s']:.2f} ± {c1['sd_s']:.2f} ({c1['warmup']}+{c1['runs']}) | {c2['mean_s']:.2f} ± {c2['sd_s']:.2f} ({c2['warmup']}+{c2['runs']}) | "
                 f"{n3:.2f} | {n4:.2f} | {r['n_brain'] / g1['mean_s']:,.0f} | {g1['peak_vram_gb']:.2f} / {g2['peak_vram_gb']:.2f} | "
                 f"{lp + sg + g1['mean_s']:.1f} / {lp + sg + g2['mean_s']:.1f} / {lp + sg + n3:.1f} / {lp + sg + n4:.1f} |")
    L += ["", "## Tissue statistics (GM: pv_GM > 0.7, WM: pv_WM > 0.7; brain = mask & M0 > 500)", "",
          "| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT (s) | WM ATT (s) | CBF implausible | ATT at bounds | flag > 0.5 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for nm, m in r["models"].items():
            L.append(f"| {sid} | {nm} | {m['GM']['cbf_mean']:.1f} ± {m['GM']['cbf_sd']:.1f} | {m['WM']['cbf_mean']:.1f} ± {m['WM']['cbf_sd']:.1f} | "
                     f"{m['gm_wm_cbf_ratio']:.2f} | {m['GM']['att_mean']:.2f} ± {m['GM']['att_sd']:.2f} | {m['WM']['att_mean']:.2f} ± {m['WM']['att_sd']:.2f} | "
                     f"{m['implausible_cbf_frac']:.4f} | {m['implausible_att_frac']:.4f} | {m['flag_frac']:.3f} |")
    L += ["", "## Agreement with NLLS-4 (brain): CCC, mean difference, Bland–Altman 95 % limits", "",
          "| Subject | Method | CBF CCC | CBF mean diff | CBF LoA | ATT CCC | ATT mean diff (s) | ATT LoA (s) |", "|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for nm in ("LK2D", "kira3_fix", "NLLS-3"):
            a = r["models"][nm]["agree_nlls4"]
            L.append(f"| {sid} | {nm} | {a['CBF']['ccc']:.3f} | {a['CBF']['mean_diff']:+.2f} | [{a['CBF']['loa'][0]:.1f}, {a['CBF']['loa'][1]:.1f}] | "
                     f"{a['ATT']['ccc']:.3f} | {a['ATT']['mean_diff']:+.3f} | [{a['ATT']['loa'][0]:.2f}, {a['ATT']['loa'][1]:.2f}] |")
    L += ["", "## Held-out 2.525 s check (ΔM predicted from each method's CBF and ATT vs measured Perfusion_2525 / 100; residual in units of σ_2525)", "",
          "| Subject | Method | GM RMSE/σ | GM bias/σ | GM r | WM RMSE/σ | WM bias/σ | WM r | brain RMSE/σ | brain r |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for nm, m in r["models"].items():
            h = m["heldout"]
            tag = " (used 2.525 s)" if nm == "NLLS-4" else ""
            L.append(f"| {sid} | {nm}{tag} | {h['GM']['rmse_over_sigma']:.2f} | {h['GM']['bias_over_sigma']:+.2f} | {h['GM']['r']:.3f} | "
                     f"{h['WM']['rmse_over_sigma']:.2f} | {h['WM']['bias_over_sigma']:+.2f} | {h['WM']['r']:.3f} | {h['brain']['rmse_over_sigma']:.2f} | {h['brain']['r']:.3f} |")
    L += ["", "## LK2D sensitivity (σ̂ and tissue fractions)", "",
          "| Subject | LK2D run | GM CBF | WM CBF | GM ATT | WM ATT | held-out brain RMSE/σ | held-out GM bias/σ |", "|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        rows = [("baseline", r["models"]["LK2D"])] + list(r["sens"].items())
        for lab, m in rows:
            h = m["heldout"]
            L.append(f"| {sid} | {lab} | {m['GM']['cbf_mean']:.1f} | {m['WM']['cbf_mean']:.1f} | {m['GM']['att_mean']:.2f} | {m['WM']['att_mean']:.2f} | "
                     f"{h['brain']['rmse_over_sigma']:.2f} | {h['GM']['bias_over_sigma']:+.2f} |")
    L += ["", "Native SNR (median GM ΔM at 2.025 s / σ_2025): " + "; ".join(f"{s} {r['snr_native']:.1f}" for s, r in res.items()), ""]
    (R.OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
