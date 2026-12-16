"""Thesis summary for LK2D-NB, 3 seeds (results/lite2d_nb_3seed/README.md "Summary").
Reads results/lite2d_nb_3seed/sim.json (analyze_nb.py), bh_timing_nb.json, results/realdata/seg2/nb_seg2.json (nb_seg2.py),
results/LITE2D_3SEED_SUMMARY.json, results/bench_h/timing.json and dnnh/train.json.
Output: results/LITE2D_NB_3SEED_SUMMARY.md / .json.  Usage: python code/lite2d_nb_3seed/summary_nb.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

ROOT = envguard.KIRA_ROOT
RES = ROOT / "results"
LEVELS = ["noise-free", "10", "20", "30", "40", "50"]
NAME = dict(dnnh="DNN-H", nlls3="NLLS-3", bayes="Bayes")


def j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def f(t, d=2, sign=True):
    s = "+" if sign else ""
    return f"{t[0]:{s}.{d}f} [{t[1]:{s}.{d}f}, {t[2]:{s}.{d}f}]"


def ms(x, d=2):
    return f"{x[0]:.{d}f} ± {x[1]:.{d}f}" if x[1] is not None else f"{x[0]:.{d}f}"


def nbv(v):
    return v.replace("LK2D", "NB")


def main():
    sim = j(RES / "lite2d_nb_3seed" / "sim.json")
    rd = j(RES / "realdata" / "seg2" / "nb_seg2.json")
    l3 = j(RES / "LITE2D_3SEED_SUMMARY.json")
    bt = j(RES / "bench_h" / "timing.json")
    nt = j(RES / "lite2d_nb_3seed" / "bh_timing_nb.json")
    dn = j(RES / "bench_h" / "dnnh" / "train.json")
    ep_nb = [v["mean_min"] for v in sim["epochs"].values()]
    ep_l3 = [v["mean"] for v in l3["epoch_minutes"].values()]
    mt = sim["main_table"]
    rows = [("LK2D-NB (3 seeds)", mt["full"]["NB"], f"{sim['params']:,}", f"{sum(ep_nb) / 3:.2f}", nt["LK2D-NB"]["s_per_volume"], "**no**"),
            ("lite2d_3 (3 seeds)", mt["full"]["lite2d_3"], "36,116", f"{sum(ep_l3) / 3:.2f}", bt["lk2d"]["s_per_volume"], "yes"),
            ("kira3_fix (1 run)", mt["full"]["kira3_fix"], f"{nt['kira3_fix']['params']:,}", "22.6", nt["kira3_fix"]["s_per_volume"], "yes"),
            ("DNN-H", mt["full"]["DNNH"], f"{dn['params']:,}", f"{dn['train_seconds'] / 60:.1f} total", bt["dnnh"]["s_per_volume"], "no"),
            ("NLLS-3", mt["full"]["NLLS3"], "0", "–", bt["nlls3"]["s_per_volume"], "no (point fit; σ only for its CR SDs)"),
            ("Bayes (SA-Bayes)", mt["subset"]["Bayes"], "0", "–", bt["bayes"]["s_per_volume"], "yes (likelihood)")]
    L = ["# LK2D-NB (KIRA-Lite-2D without a noise input), 3 seeds: thesis summary", "",
         "LK2D-NB = lite2d_nb_3 (seed 1234), lite2d_nb_3_s2 (4321), lite2d_nb_3_s3 (5678); identical apart from the seed, each tested once. "
         "lite2d_3 = its 3 seeds (results/LITE2D_3SEED_SUMMARY.md). Rules written before results: results/lite2d_nb_3seed/README.md. "
         "Paired differences: 3-seed mean − reference, one shared patch bootstrap (2,000 resamples), 95 % CI.", "",
         "## 1. Main table (test_main, 300 patches; 3-seed mean ± SD where available)", "",
         "| Model | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE (s) | ATT MAE (s) | ATT CCC | parameters | training min / epoch | inference s / volume | needs σ̂? |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for nm, r, par, tr, inf, sg in rows:
        c, a = r["CBF"], r["ATT"]
        L.append(f"| {nm} | {ms(c['rmse'])} | {ms(c['mae'])} | {ms(c['ccc'], 4)} | {ms(a['rmse'], 3)} | {ms(a['mae'], 3)} | {ms(a['ccc'], 4)} | {par} | {tr} | {inf:.3f} | {sg} |")
    L += ["", "Accuracy: every base voxel (stratum `all`) except Bayes, which exists only on the Bench-H voxel subset (300,000 voxels; MAE from the posterior "
          f"median). On that subset NB is {ms(mt['subset']['NB']['CBF']['rmse'])} / {ms(mt['subset']['NB']['ATT']['rmse'], 3)} and lite2d_3 "
          f"{ms(mt['subset']['lite2d_3']['CBF']['rmse'])} / {ms(mt['subset']['lite2d_3']['ATT']['rmse'], 3)} (CBF / ATT RMSE). Inference: Bench-H protocol "
          "(one 24 × 64 × 64 test volume, every brain voxel, GTX 1650; NB and kira3_fix timed with the same code, results/lite2d_nb_3seed/bh_timing_nb.json, 2026-12-17; "
          "lite2d_3, DNN-H, NLLS-3 and Bayes from results/bench_h/timing.json, 2026-12-16). The NB vs lite2d_3 inference gap comes from two separate "
          "timing runs and is not a measured model difference: timed in the same run on the real volumes the two take the same time (GPU 0.47–0.49 vs "
          "0.48–0.50 s per volume; results/realdata/seg2/nb_tables.md). DNN-H training: total for its two networks (47 epochs).", "",
          "## 2. SNR table (Bench-H voxel subset, test_snr_slab; RMSE)", "",
          "| SNR | CBF NB | CBF lite2d_3 | DNN-H | NLLS-3 | Bayes | ATT NB | ATT lite2d_3 | DNN-H | NLLS-3 | Bayes |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    bh = sim["bench_h"]
    for s in ["main"] + [f"slab{lv}" for lv in LEVELS]:
        q = bh[s]
        sn = "test_main" if s == "main" else s[4:]
        c, a = q["lite2d_3"]["CBF"]["rmse"], q["lite2d_3"]["ATT"]["rmse"]
        L.append(f"| {sn} | {ms(c['cand'])} | {ms(c['ref'])} | " + " | ".join(f"{q[R]['CBF']['rmse']['ref']:.2f}" for R in NAME)
                 + f" | {ms(a['cand'], 3)} | {ms(a['ref'], 3)} | " + " | ".join(f"{q[R]['ATT']['rmse']['ref']:.3f}" for R in NAME) + " |")
    L += ["", "## 3. Verdicts", "", "### 3a. NB − DNN-H / NLLS-3 / Bayes (Bench-H subset; Bench-H rule: better if hi < 0, worse if lo > 0, else inconclusive)", "",
          "| Set | Reference | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |", "|---|---|---|---|---|---|"]
    for s in ["main"] + [f"slab{lv}" for lv in LEVELS]:
        sn = "test_main" if s == "main" else f"SNR {s[4:]}"
        for R in NAME:
            cells = [f"{f(bh[s][R][tg][k]['diff'], 3 if tg == 'ATT' else 2)} {nbv(bh[s][R][tg][k]['verdict'])}" for tg in ("CBF", "ATT") for k in ("rmse", "mae")]
            L.append(f"| {sn} | {NAME[R]} | " + " | ".join(cells) + " |")
    nr, kr = sim["nb_rule"], sim["kira3_fix_rule"]
    tm = sim["test_main"]
    L += ["", "### 3b. NB − lite2d_3 (3 seeds vs 3 seeds)", "",
          f"NB's rule (usable without σ̂ if CBF RMSE upper CI ≤ +5 % and ATT RMSE upper CI ≤ +10 % of lite2d_3): CBF upper {nr['cbf_upper']:+.3f} "
          f"(= {nr['cbf_upper_pct']:+.1f} %): **{'met' if nr['cbf_ok'] else 'NOT met'}**; ATT upper {nr['att_upper']:+.4f} (= {nr['att_upper_pct']:+.1f} %): "
          f"**{'met' if nr['att_ok'] else 'NOT met'}** → **NB {'is' if nr['usable_without_sigma'] else 'is NOT'} usable without σ̂ by its rule.**", "",
          "| Set | CBF NB | CBF lite2d_3 | Δ CBF RMSE | ATT NB | ATT lite2d_3 | Δ ATT RMSE |", "|---|---|---|---|---|---|---|"]
    a = tm["vs_lite2d_3"]["all"]
    L.append(f"| test_main (all) | {ms(a['CBF']['rmse']['cand'])} | {ms(a['CBF']['rmse']['ref'])} | {f(a['CBF']['rmse']['diff'])} | "
             f"{ms(a['ATT']['rmse']['cand'], 3)} | {ms(a['ATT']['rmse']['ref'], 3)} | {f(a['ATT']['rmse']['diff'], 4)} |")
    for lv, q in tm["by_snr"].items():
        L.append(f"| test_main SNR {lv} ({q['n_patches']} patches) | {ms(q['CBF']['rmse']['cand'])} | {ms(q['CBF']['rmse']['ref'])} | {f(q['CBF']['rmse']['diff'])} | "
                 f"{ms(q['ATT']['rmse']['cand'], 3)} | {ms(q['ATT']['rmse']['ref'], 3)} | {f(q['ATT']['rmse']['diff'], 4)} |")
    for lv in LEVELS:
        q = sim["snr_slab"][lv]
        c, t = q["CBF"]["vs_lite2d_3"]["rmse"], q["ATT"]["vs_lite2d_3"]["rmse"]
        L.append(f"| test_snr_slab {lv} | {ms(c['cand'])} | {ms(c['ref'])} | {f(c['diff'])} | {ms(t['cand'], 3)} | {ms(t['ref'], 3)} | {f(t['diff'], 4)} |")
    L += ["", "### 3c. NB − kira3_fix (lite2d_3's original pass rule: CBF upper CI ≤ +0.22, ATT upper CI ≤ +0.007 s)", "",
          f"CBF upper {kr['cbf_upper']:+.3f}: **{'met' if kr['cbf_ok'] else 'NOT met'}**; ATT upper {kr['att_upper']:+.4f}: **{'met' if kr['att_ok'] else 'NOT met'}** → "
          f"**NB {'PASSES' if kr['passes'] else 'FAILS'} lite2d_3's rule against kira3_fix.**", "",
          "| Set | CBF NB | CBF kira3_fix | Δ CBF RMSE | ATT NB | ATT kira3_fix | Δ ATT RMSE |", "|---|---|---|---|---|---|---|"]
    for s in ("all", "gm", "wm"):
        q = tm["vs_kira3_fix"][s]
        L.append(f"| test_main {s} | {ms(q['CBF']['rmse']['cand'])} | {q['CBF']['rmse']['ref']:.2f} | {f(q['CBF']['rmse']['diff'], 3)} | "
                 f"{ms(q['ATT']['rmse']['cand'], 3)} | {q['ATT']['rmse']['ref']:.3f} | {f(q['ATT']['rmse']['diff'], 4)} |")
    for lv in LEVELS:
        q = sim["snr_slab"][lv]
        c, t = q["CBF"]["vs_kira3_fix"]["rmse"], q["ATT"]["vs_kira3_fix"]["rmse"]
        L.append(f"| test_snr_slab {lv} | {ms(c['cand'])} | {c['ref']:.2f} | {f(c['diff'], 3)} | {ms(t['cand'], 3)} | {t['ref']:.3f} | {f(t['diff'], 4)} |")
    T = rd["tables"]
    L += ["", "## 4. Real data (sub-15/16/17; seg2 Method A tissue fractions; GM / WM = pv > 0.7 inside the extracted brain)", "",
          "NB and lite2d_3: 3-seed mean maps (NB per-seed SD in brackets). Held-out: RMSE/σ of the predicted 2.525 s signal (not used by NB, lite2d_3 or NLLS-3) "
          "over the extracted brain; NLLS-4 used 2.525 s, so its value is not a held-out check.", "",
          "| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT (s) | WM ATT (s) | held-out RMSE/σ |", "|---|---|---|---|---|---|---|---|"]
    for sid, r in T.items():
        for nm in ("LK2D-NB", "lite2d_3", "NLLS-3", "NLLS-4"):
            m = r["models"][nm]
            sd = m.get("seeds", {}).get("sd") if nm == "LK2D-NB" else None
            ex = (lambda k, d=2: f" ({sd[k]:.{d}f})") if sd else (lambda k, d=2: "")
            L.append(f"| {sid} | {nm} | {m['GM']['cbf_mean']:.1f}{ex('GM_cbf')} | {m['WM']['cbf_mean']:.1f}{ex('WM_cbf')} | {m['gm_wm_cbf_ratio']:.2f}{ex('ratio', 3)} | "
                     f"{m['GM']['att_mean']:.2f}{ex('GM_att', 3)} | {m['WM']['att_mean']:.2f}{ex('WM_att', 3)} | "
                     f"{m['heldout']['brain_x']['rmse_over_sigma']:.2f}{ex('heldout_brain_x', 3)}{' (used)' if nm == 'NLLS-4' else ''} |")
    L += ["", "Full real-data tables (agreement with NLLS-4, held-out by tissue, seed variability, timing, SNR (b)): results/realdata/seg2/nb_tables.md.", "",
          "## 5. Limitations", "",
          "- **Absolute CBF is low for every method** (GM about 22–31 ml/100 g/min, NLLS included): the scan's background suppression, M0 scaling and "
          "labelling efficiency are not known, so the fixed model constants (α 0.85, λ 0.9, T1b 1.65 s, ΔM = Perfusion / 100) may not match the acquisition.",
          "- **GM/WM CBF ratio below the expected 2–3** (about 1.2–1.5 with the seg2 segmentation, every method): partial volume in 1.72 × 1.72 × 4 mm voxels "
          "and the point-spread of the readout mix GM and WM even at pv > 0.7; no partial-volume correction is applied.",
          "- **No ground truth on real data**: agreement with NLLS-4 and the held-out 2.525 s residual are consistency checks, not accuracy.",
          "- **Noise-free performance depends on the seed for lite2d_3** (CBF RMSE 5.12 ± 0.96, ATT 0.275 ± 0.050 on the Bench-H subset; worse than "
          "DNN-H, NLLS-3 and Bayes there). NB is stable at noise-free (0.80 ± 0.08 / 0.086 ± 0.000) and better than lite2d_3 and DNN-H, but its CBF is "
          "worse than NLLS-3 (CI lower end +0.00) and not distinguishable from Bayes. Both models are trained on noisy data only.",
          "- Real-data noise (σ) for the held-out residual and SNR (b) comes from background statistics (option A); NB itself does not use it.", ""]
    txt = "\n".join(L)
    (RES / "LITE2D_NB_3SEED_SUMMARY.md").write_text(txt, encoding="utf-8")
    out = dict(main_table=[dict(model=n, accuracy=r, params=p, train_min_per_epoch=t, s_per_volume=i, needs_sigma=s) for n, r, p, t, i, s in rows],
               nb_rule=nr, kira3_fix_rule=kr, bench_h=bh, real_data=T, sources=["results/lite2d_nb_3seed/sim.json", "results/realdata/seg2/nb_seg2.json"])
    (RES / "LITE2D_NB_3SEED_SUMMARY.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(txt.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
