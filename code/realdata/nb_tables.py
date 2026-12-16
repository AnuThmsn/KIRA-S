"""Tables for the LK2D-NB real-data run (LOCAL ONLY): results/realdata/nb/nb.json -> results/realdata/nb/tables.md.
Usage: python code/realdata/nb_tables.py"""
import json

import rd_common as R

NB = R.OUT / "nb"
MOD = ("LK2D-NB", "lite2d_3", "NLLS-3", "NLLS-4")


def main():
    res = json.loads((NB / "nb.json").read_text(encoding="utf-8"))
    L = ["# LK2D-NB real-data tables (local only)", "",
         "## Timing (s per volume; GPU GTX 1650: 3 warm-ups + mean ± SD of 10 runs; CPU fp32: 3 + 10 if the first run < 20 s, else 1 + 3)", "",
         "| Subject | brain voxels | LK2D-NB GPU | lite2d_3 GPU | NLLS-3 GPU | LK2D-NB CPU | lite2d_3 CPU | NLLS-3 CPU | peak VRAM NB / lite (GB) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        g, c = r["timing"]["gpu"], r["timing"]["cpu"]
        fc = lambda q: (f"{q['mean_s']:.2f} ± {q['sd_s']:.2f} ({q['warmup']}+{q['runs']})" if "mean_s" in q else q.get("error", "?"))  # noqa: E731
        L.append(f"| {sid} | {r['brain_voxels']:,} | {g['LK2D-NB']['mean_s']:.3f} ± {g['LK2D-NB']['sd_s']:.3f} | {g['lite2d_3']['mean_s']:.3f} ± {g['lite2d_3']['sd_s']:.3f} | "
                 f"{g['NLLS-3']['mean_s']:.2f} ± {g['NLLS-3']['sd_s']:.2f} | {fc(c['LK2D-NB'])} | {fc(c['lite2d_3'])} | {fc(c['NLLS-3'])} | "
                 f"{g['LK2D-NB']['peak_vram_gb']:.2f} / {g['lite2d_3']['peak_vram_gb']:.2f} |")
    L += ["", "## Tissue statistics, implausible fraction, held-out 2.525 s (residual in units of σ_2525, option A)", "",
          "| Subject | Model | GM CBF | WM CBF | GM/WM | GM ATT | WM ATT | CBF impl. | ATT at bounds | flag > 0.5 | held-out GM RMSE/σ (r) | WM RMSE/σ (r) | brain RMSE/σ (r) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for nm in MOD:
            m = r["consistency"][nm]
            h = m["heldout"]
            tag = " (used 2.525 s)" if nm == "NLLS-4" else ""
            L.append(f"| {sid} | {nm} | {m['GM']['cbf_mean']:.1f} ± {m['GM']['cbf_sd']:.1f} | {m['WM']['cbf_mean']:.1f} ± {m['WM']['cbf_sd']:.1f} | "
                     f"{m['gm_wm_cbf_ratio']:.2f} | {m['GM']['att_mean']:.2f} ± {m['GM']['att_sd']:.2f} | {m['WM']['att_mean']:.2f} ± {m['WM']['att_sd']:.2f} | "
                     f"{m['implausible_cbf_frac']:.4f} | {m['implausible_att_frac']:.4f} | {m['flag_frac']:.3f} | "
                     f"{h['GM']['rmse_over_sigma']:.2f} ({h['GM']['r']:.3f}) | {h['WM']['rmse_over_sigma']:.2f} ({h['WM']['r']:.3f}) | "
                     f"{h['brain']['rmse_over_sigma']:.2f} ({h['brain']['r']:.3f}){tag} |")
    L += ["", "## Agreement with NLLS-4 (brain): CCC, mean difference (bias), Bland–Altman 95 % limits", "",
          "| Subject | Model | CBF CCC | CBF bias | CBF LoA | ATT CCC | ATT bias | ATT LoA |", "|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for nm in ("LK2D-NB", "lite2d_3", "NLLS-3"):
            a = r["consistency"][nm]["agree_nlls4"]
            L.append(f"| {sid} | {nm} | {a['CBF']['ccc']:.3f} | {a['CBF']['mean_diff']:+.2f} | [{a['CBF']['loa'][0]:.1f}, {a['CBF']['loa'][1]:.1f}] | "
                     f"{a['ATT']['ccc']:.3f} | {a['ATT']['mean_diff']:+.3f} | [{a['ATT']['loa'][0]:.2f}, {a['ATT']['loa'][1]:.2f}] |")
    L += ["", "## How far the maps move: lite2d_3 under σ̂ × 0.5 / × 2 / ÷ 0.655 (vs its option-A maps) and LK2D-NB", "",
          "| Subject | Change | brain CBF RMS change | brain ATT RMS change | GM CBF shift | WM CBF shift | GM ATT shift | WM ATT shift |", "|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        for lab, m in r["movement"].items():
            if "note" in m:
                L.append(f"| {sid} | {lab} | 0 (bit-identical) | 0 | 0 | 0 | 0 | 0 |")
                continue
            L.append(f"| {sid} | {lab} | {m['cbf_rms']:.2f} | {m['att_rms']:.3f} | {m['gm_cbf_shift']:+.2f} | {m['wm_cbf_shift']:+.2f} | "
                     f"{m['gm_att_shift']:+.3f} | {m['wm_att_shift']:+.3f} |")
    L += ["", "## SNR (b): noise injection (5 draws, mean ± SD; change vs each model's own native-SNR maps, brain)", "",
          "Same seeds and noise as code/realdata/snr.py; lite2d_3 and NLLS-3 rows from results/realdata/snr.json (lite2d_3 given σ_eff).", "",
          "| Subject | SNR | Model | CBF RMSE | CBF bias | ATT RMSE | ATT bias | GM CBF | WM CBF | GM ATT | WM ATT | held-out RMSE/σ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid, r in res.items():
        nb, old = r["snr_b"]["LK2D-NB"], r["snr_b"]["reused"]
        for ln in ("10", "20", "30", "40", "50"):
            v = nb["levels"][ln]
            if isinstance(v, str):
                L.append(f"| {sid} | {ln} | all | {v} | | | | | | | | |")
                continue
            for nm, m in (("LK2D-NB", v), ("lite2d_3", old["levels"][ln]["LK2D"]), ("NLLS-3", old["levels"][ln]["NLLS-3"])):
                g = lambda k, d=2: f"{m[k][0]:.{d}f} ± {m[k][1]:.{d}f}"   # noqa: E731
                L.append(f"| {sid} | {ln} | {nm} | {g('cbf_rmse')} | {g('cbf_bias')} | {g('att_rmse', 3)} | {g('att_bias', 3)} | {g('gm_cbf', 1)} | "
                         f"{g('wm_cbf', 1)} | {g('gm_att')} | {g('wm_att')} | {g('heldout_rmse_over_sigma')} |")
    L += ["", "## Figures", ""] + [f"- {p}" for r in res.values() for p in r["figures"]]
    (NB / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
