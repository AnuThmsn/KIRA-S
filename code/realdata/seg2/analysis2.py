"""1d analysis (results/realdata/seg2/README.md): with the chosen seg2 fractions, per subject and method (LK2D, kira3_fix
re-run with seg2 pv; NLLS-3, NLLS-4 maps reused): tissue statistics (GM: brain & pv_GM > 0.7, WM: brain & pv_WM > 0.7),
GM/WM CBF ratio, implausible fractions, held-out 2.525 s residual, agreement with NLLS-4 (LK2D, kira3_fix, NLLS-3), and the
before/after table against results/realdata/analysis.json (old segmentation, old maps). Same functions as
code/realdata/analysis.py.
Output: results/realdata/seg2/analysis2.json, tables.md.
Usage: python code/realdata/seg2/analysis2.py"""
from __future__ import annotations

import json

import s2common as S  # noqa: I001

import analysis as A

R = S.R
NEW = (("LK2D", "lk2d", True), ("kira3_fix", "kira3_fix", True), ("NLLS-3", "nlls3", False), ("NLLS-4", "nlls4", False))


def maps(sid, tag, new):
    d = S.OUT2 / sid if new else R.OUT / sid
    return A.ld(d / f"{tag}_cbf.nii.gz"), A.ld(d / f"{tag}_att.nii.gz"), A.ld(d / f"{tag}_flag.nii.gz")


def main():
    old = json.loads((R.OUT / "analysis.json").read_text(encoding="utf-8"))
    res = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        sig = json.loads((R.OUT / sid / "run.json").read_text())["sigma"]
        s25 = sig[str(R.HELD_OUT)]
        pv = S.load_pv(S.OUT2 / sid / "pv.nii.gz")
        br = sub["brain"]
        g, w = br & (pv[0] > 0.7), br & (pv[1] > 0.7)
        rr = dict(n_gm=int(g.sum()), n_wm=int(w.sum()), n_brain=int(br.sum()),
                  n_gm_old=old[sid]["n_gm"], n_wm_old=old[sid]["n_wm"], snr_native_newgm=float(A.np.median(sub["dm"][2025][g]) / sig["2025"]), models={})
        mm = {}
        for nm, tag, new in NEW:
            c, a, f = maps(sid, tag, new)
            mm[nm] = (c, a)
            m = A.tissue(c, a, g, w, br)
            m["heldout"] = {k: A.heldout(c, a, sub, s, s25) for k, s in (("GM", g), ("WM", w), ("brain", br))}
            m["flag_frac"] = float((f[br] > 0.5).mean())
            m["maps"] = "seg2 re-run" if new else "reused (pv not an input)"
            o = old[sid]["models"][nm]
            m["before"] = dict(GM_cbf=o["GM"]["cbf_mean"], WM_cbf=o["WM"]["cbf_mean"], ratio=o["gm_wm_cbf_ratio"], GM_att=o["GM"]["att_mean"],
                               WM_att=o["WM"]["att_mean"], heldout_brain=o["heldout"]["brain"]["rmse_over_sigma"], heldout_gm=o["heldout"]["GM"]["rmse_over_sigma"])
            rr["models"][nm] = m
        c4, a4 = mm["NLLS-4"]
        for nm in ("LK2D", "kira3_fix", "NLLS-3"):
            c, a = mm[nm]
            ag = {}
            for t, x, y in (("CBF", c[br], c4[br]), ("ATT", a[br], a4[br])):
                dd = x - y
                ag[t] = dict(ccc=A.ccc(x, y), mean_diff=float(dd.mean()), loa=[float(dd.mean() - 1.96 * dd.std()), float(dd.mean() + 1.96 * dd.std())])
            rr["models"][nm]["agree_nlls4"] = ag
            rr["models"][nm]["agree_nlls4_before"] = old[sid]["models"][nm]["agree_nlls4"]
        res[sid] = rr
    (S.OUT2 / "analysis2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    tables(res)


def tables(res):
    L = ["# seg2 real-data tables (tissue fractions: Method A, ANTsPy)", "",
         "GM = brain & pv_GM > 0.7, WM = brain & pv_WM > 0.7 (brain = brain_mask & M0 > 500). LK2D (lite2d_3) and kira3_fix re-run "
         "with the seg2 fractions; NLLS-3 / NLLS-4 maps reused (pv is not an input). Held-out residual in units of σ_2525 (option A).", "",
         "## Voxel counts", "", "| Subject | GM voxels old → new | WM voxels old → new | native SNR (median GM ΔM(2.025) / σ), new GM |", "|---|---|---|---|"]
    for sid, r in res.items():
        L.append(f"| {sid} | {r['n_gm_old']:,} → {r['n_gm']:,} | {r['n_wm_old']:,} → {r['n_wm']:,} | {r['snr_native_newgm']:.1f} |")
    L += ["", "## Tissue statistics (new segmentation)", "",
          "| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT (s) | WM ATT (s) | CBF implausible | ATT at bounds | flag > 0.5 | held-out GM RMSE/σ (r) | WM RMSE/σ (r) | brain RMSE/σ (r) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for nm, m in r["models"].items():
            h = m["heldout"]
            tag = " (used 2.525 s)" if nm == "NLLS-4" else ""
            L.append(f"| {sid} | {nm} | {m['GM']['cbf_mean']:.1f} ± {m['GM']['cbf_sd']:.1f} | {m['WM']['cbf_mean']:.1f} ± {m['WM']['cbf_sd']:.1f} | "
                     f"{m['gm_wm_cbf_ratio']:.2f} | {m['GM']['att_mean']:.2f} ± {m['GM']['att_sd']:.2f} | {m['WM']['att_mean']:.2f} ± {m['WM']['att_sd']:.2f} | "
                     f"{m['implausible_cbf_frac']:.4f} | {m['implausible_att_frac']:.4f} | {m['flag_frac']:.3f} | "
                     f"{h['GM']['rmse_over_sigma']:.2f} ({h['GM']['r']:.3f}) | {h['WM']['rmse_over_sigma']:.2f} ({h['WM']['r']:.3f}) | {h['brain']['rmse_over_sigma']:.2f} ({h['brain']['r']:.3f}){tag} |")
    L += ["", "## Before / after (old 4-class GMM segmentation and old maps → seg2 Method A)", "",
          "| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT | WM ATT | held-out brain RMSE/σ | held-out GM RMSE/σ |", "|---|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for nm, m in r["models"].items():
            b = m["before"]
            L.append(f"| {sid} | {nm} | {b['GM_cbf']:.1f} → {m['GM']['cbf_mean']:.1f} | {b['WM_cbf']:.1f} → {m['WM']['cbf_mean']:.1f} | "
                     f"{b['ratio']:.2f} → **{m['gm_wm_cbf_ratio']:.2f}** | {b['GM_att']:.2f} → {m['GM']['att_mean']:.2f} | {b['WM_att']:.2f} → {m['WM']['att_mean']:.2f} | "
                     f"{b['heldout_brain']:.2f} → {m['heldout']['brain']['rmse_over_sigma']:.2f} | {b['heldout_gm']:.2f} → {m['heldout']['GM']['rmse_over_sigma']:.2f} |")
    L += ["", "## Agreement with NLLS-4 (brain): CCC, mean difference, Bland–Altman 95 % limits (before → after for the CCC)", "",
          "| Subject | Method | CBF CCC | CBF mean diff | CBF LoA | ATT CCC | ATT mean diff (s) | ATT LoA (s) |", "|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for nm in ("LK2D", "kira3_fix", "NLLS-3"):
            a, b = r["models"][nm]["agree_nlls4"], r["models"][nm]["agree_nlls4_before"]
            L.append(f"| {sid} | {nm} | {b['CBF']['ccc']:.3f} → {a['CBF']['ccc']:.3f} | {a['CBF']['mean_diff']:+.2f} | [{a['CBF']['loa'][0]:.1f}, {a['CBF']['loa'][1]:.1f}] | "
                     f"{b['ATT']['ccc']:.3f} → {a['ATT']['ccc']:.3f} | {a['ATT']['mean_diff']:+.3f} | [{a['ATT']['loa'][0]:.2f}, {a['ATT']['loa'][1]:.2f}] |")
    (S.OUT2 / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
