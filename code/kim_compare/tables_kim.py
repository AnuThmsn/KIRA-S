"""Markdown tables from results/kim_compare/analysis.json (8-epoch DEVELOPMENT comparison).

Usage: python code/kim_compare/tables_kim.py  -> results/kim_compare/DEV_8EPOCH_TABLES.md
Reads only; makes no decision. Test sets used here (test_main, test_snr_slab, Bench-H subset) are development sets.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: F401,E402

WT = Path(__file__).resolve().parents[2]
R = WT / "results" / "kim_compare"


def f(x, d=3):
    return f"{x:.{d}f}"


def ms(v, d=3):
    return f"{v[0]:.{d}f} ± {v[1]:.{d}f}"


def ci(v, d=3):
    return f"{v[0]:+.{d}f} [{v[1]:+.{d}f}, {v[2]:+.{d}f}]"


def main():
    a = json.loads((R / "analysis.json").read_text())
    tm = json.loads((R / "timing.json").read_text())["models"]
    tr = a["train"]
    L = ["# Kim H-CNN vs LK2D-NB: 8-epoch development comparison (tables)", "",
         "All test sets here (test_main, test_snr_slab, Bench-H subset) are DEVELOPMENT sets: they were used earlier in the "
         "project. Headline claims are reserved for the final sets of PREREG.md. NB = LK2D-NB (lite2d_nb_3, 3 seeds); "
         f"Kim = {a['chosen_variant']} (3 seeds, chosen on validation); Kim-raw = kim_paper3_s1 (seed 1234 only, sensitivity). "
         "Δ = RMSE(NB or lite2d_3) − RMSE(Kim), 95 % CI from the shared patch bootstrap (2,000, seed 0). Equivalence margin ±5 % of Kim RMSE.", ""]

    # main table
    S = a["summary"]

    def tmean(prefix):
        v = [m["s_per_volume"] for k, m in tm.items() if k.startswith(prefix)]
        return sum(v) / len(v)

    def trmean(runs):
        return sum(tr[r]["min_per_epoch"] for r in runs) / len(runs)
    rows = [("LK2D-NB", "NB", 36044, trmean(["lite2d_nb_3", "lite2d_nb_3_s2", "lite2d_nb_3_s3"]), tmean("NB:"), "yes"),
            ("Kim H-CNN (scaled)", "Kim", 14132, trmean([f"{a['chosen_variant']}_s{k}" for k in (1, 2, 3)]),
             tmean("Kim:kim_paper3_scaled"), "no"),
            ("Kim H-CNN (raw, 1 seed)", "Kim_other", 14132, tr["kim_paper3_s1"]["min_per_epoch"],
             tm["Kim:kim_paper3_s1"]["s_per_volume"], "no"),
            ("lite2d_3 (uses σ̂)", "lite2d_3", 36116, trmean(["lite2d_3", "lite2d_3_s2", "lite2d_3_s3"]), tmean("lite2d_3:"), "yes")]
    L += ["## 1. Main table (test_main, all base voxels, 3-seed mean ± SD)", "",
          "| Model | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE (s) | ATT MAE (s) | ATT CCC | Params | min/epoch | ms/volume | Uncertainty |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, key, p, mpe, spv, u in rows:
        c, t = S[key]["CBF"], S[key]["ATT"]
        L.append(f"| {name} | {ms(c['rmse'])} | {ms(c['mae'])} | {ms(c['ccc'],4)} | {ms(t['rmse'],4)} | {ms(t['mae'],4)} | "
                 f"{ms(t['ccc'],4)} | {p:,} | {mpe:.2f} | {spv*1000:.1f} | {u} |")
    B = a["bench_h_rows"]["subset"]
    for k, name in (("dnnh", "DNN-H (from BENCH_H_SUMMARY, subset)"), ("nlls3", "NLLS-3 (from BENCH_H_SUMMARY, subset)"),
                    ("bayes", "Bayes (from BENCH_H_SUMMARY, subset)")):
        c, t = B[k]["CBF"], B[k]["ATT"]
        L.append(f"| {name} | {f(c['rmse'][0])} | {f(c['mae'][0])} | {f(c['ccc'][0],4)} | {f(t['rmse'][0],4)} | "
                 f"{f(t['mae'][0],4)} | {f(t['ccc'][0],4)} | — | — | — | — |")
    L += ["", "Bench-H rows are point estimates [bootstrap CI not shown] on the Bench-H subset, not test_main; listed for context only. "
          "Timing: shared session " + json.loads((R / "timing.json").read_text())["when"] + ", 20 volumes 24×64×64, AMP.", ""]

    # verdicts
    L += ["## 2. Verdicts (test_main overall RMSE)", "", "| Comparison | Target | Δ RMSE [95 % CI] | Verdict |", "|---|---|---|---|"]
    for lab, key in (("NB vs Kim (main, 3 seeds)", "main"), ("NB s1 vs Kim-raw s1 (sensitivity)", "sensitivity_other_variant"),
                     ("lite2d_3 vs Kim (secondary, 3 seeds)", "secondary_lite2d_3_vs_kim")):
        for tg, d in (("CBF", 3), ("ATT", 4)):
            r = a[key]["all"][tg]
            v = r['verdict_rmse'].replace("NB", "lite2d_3") if key.startswith("secondary") else r['verdict_rmse']
            L.append(f"| {lab} | {tg} | {ci(r['rmse']['diff'], d)} | {v} |")
    L.append("")
    L += ["Secondary metrics (main, NB − Kim): " + "; ".join(
        f"{tg} MAE {ci(a['main']['all'][tg]['mae']['diff'], 4)}, CCC {ci(a['main']['all'][tg]['ccc']['diff'], 4)}" for tg in ("CBF", "ATT")), ""]

    # SNR
    M = a["main"]
    L += ["## 3. By SNR (NB vs Kim, 3 seeds)", "",
          "| Set | SNR | NB CBF RMSE | Kim CBF RMSE | Δ CBF [CI] | verdict | NB ATT RMSE | Kim ATT RMSE | Δ ATT [CI] | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for setname, block in (("test_main", "snr"), ("test_snr_slab", "slab")):
        for s, r in M[block].items():
            c, t = r["CBF"], r["ATT"]
            L.append(f"| {setname} | {s} | {ms(c['rmse']['nb'])} | {ms(c['rmse']['ref'])} | {ci(c['rmse']['diff'])} | {c['verdict_rmse']} | "
                     f"{ms(t['rmse']['nb'],4)} | {ms(t['rmse']['ref'],4)} | {ci(t['rmse']['diff'],4)} | {t['verdict_rmse']} |")
    L += ["", "test_snr_slab inputs are floored like the other methods' evaluation; 'noise-free' = no added noise.", ""]

    # strata
    L += ["## 4. Strata (test_main, NB vs Kim, 3 seeds)", "",
          "| Stratum | NB CBF | Kim CBF | Δ CBF [CI] | verdict | NB ATT | Kim ATT | Δ ATT [CI] | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for s, r in M["strata"].items():
        c, t = r["CBF"], r["ATT"]
        L.append(f"| {s} | {f(c['rmse']['nb'][0])} | {f(c['rmse']['ref'][0])} | {ci(c['rmse']['diff'])} | {c['verdict_rmse']} | "
                 f"{f(t['rmse']['nb'][0],4)} | {f(t['rmse']['ref'][0],4)} | {ci(t['rmse']['diff'],4)} | {t['verdict_rmse']} |")
    L += ["", "Bands (project definition, compare_fix.py): A = true ATT < 1.525 s, B = 1.525–2.525 s, C > 2.525 s. edge = brain-edge voxels.", ""]

    # training
    L += ["## 5. Training and timing", "", "| Run | Epochs | Best epoch | Stop | min/epoch | Total min | Peak VRAM (GB) | ms/volume |",
          "|---|---|---|---|---|---|---|---|"]
    tkey = {r: k for k in tm for r in [k.split(":", 1)[1]]}
    for r, v in tr.items():
        spv = tm.get(tkey.get(r, ""), {}).get("s_per_volume")
        L.append(f"| {r} | {v['epochs']} | {v['best_epoch']} | {v['stop']} | {v['min_per_epoch']:.2f} | {v['total_min']:.1f} | "
                 f"{v['peak_vram_gb']:.2f} | {spv*1000:.1f} |" if spv else
                 f"| {r} | {v['epochs']} | {v['best_epoch']} | {v['stop']} | {v['min_per_epoch']:.2f} | {v['total_min']:.1f} | {v['peak_vram_gb']:.2f} | — |")
    L.append("")

    # zero outputs
    L += ["## 6. Exactly-zero outputs on test_main (Kim, brain voxels)", "", "| Run | CBF = 0 share | ATT = 0 share | n brain voxels |",
          "|---|---|---|---|"]
    for r, v in a["kim_eval"].items():
        z = v["zero_outputs_test_main"]
        L.append(f"| {r} | {z['cbf']:.2e} | {z['att']:.2e} | {z['n_brain_voxels']:,} |")
    L += ["", f"Dead-ReLU / stall checks: all runs 'ok', no restarts ({a['restarts'] or 'none'}).", ""]

    rd = R / "realdata" / "realdata.md"
    if rd.exists():
        L += ["## 7. Real data (sub-15/16/17, seg2)", "", rd.read_text().split("\n", 1)[1].strip(), ""]
    (R / "DEV_8EPOCH_TABLES.md").write_text("\n".join(L), encoding="utf-8")
    print(R / "DEV_8EPOCH_TABLES.md")


if __name__ == "__main__":
    main()
