"""STAGE_BC_SUMMARY: one table per PLD set (Bayes / old KIRA-S / E70b_ref / E78 / E79 / MLP), CBF and ATT RMSE / MAE,
overall and per SNR bin on the E06 test_signal subset (first 100,000), plus the SNR-level sets; the gap closure; and the
Stage-B changes (val screen + test). Rows for experiments are read from their results.json (evaluated once by
e7_eval); Bayes / old KIRA-S / MLP are recomputed on the same signals (deterministic).
Usage: python experiments/e7code/e7_summary.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7lib as E  # noqa: E402,I001

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import sig_common as sc  # noqa: E402
import sig_model as SM  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
BINS = ["all"] + [b[0] for b in E.SNR_BINS]
STAGE_B = ["E71a2_sigma_pool", "E71b_m2_equal_w", "E71c_pool_feat", "E72a_lin_cbf005", "E72b_lin_cbf002", "E73_cbf_mix",
           "E73m_cbf_mix_median", "E74_wide", "E75_data2x"]
ROWS = {3: ["E70b_ref", "E78_combined", "E78_s2", "E78_s3", "E79_ensemble"], 6: ["E78_pld6"]}
SEEDS = ["E78_combined", "E78_s2", "E78_s3"]
LEVEL_SETS = ["test_signal", "snr10", "snr20", "snr30", "snr40", "snr50", "noise_free", "test_voxels"]


@torch.no_grad()
def baseline(run, kind, k, d):
    net = (SM.KiraS() if kind == "kiras" else SM.MLP(k)).cuda().eval()
    common.load_weights(net, sc.CKPT / run / "best.pt")
    w = torch.tensor(sc.plds_of(k), device="cuda")
    cb, at = [], []
    for i in range(0, d["cbf"].numel(), 50_000):
        y, s = sc.inputs(d["ybar6"][i:i + 50_000], d["sig6"][i:i + 50_000], k, med_frac=0.1)
        o = net(y, s, w)
        cb.append(o["cbf"].float())
        at.append(o["att"].float())
    return torch.cat(cb).double().cpu().numpy(), torch.cat(at).double().cpu().numpy()


def main():
    sets = E.load_e06_sets()
    d = sets["test_signal"]
    tc, ta, snr = (d[x].double().cpu().numpy() for x in ("cbf", "att", "snr"))
    st = E.strata(tc, ta, snr)
    L = ["# CBF-gap job — Stage B/C summary (KIRA's own signal benchmark)", "",
         "Test sets evaluated once per experiment (e7_eval). test_signal = E06 subset (first 100,000, SNR log-U 2–60); "
         "Bayes = E06 posterior mean (RMSE) / median (MAE), same information as the networks (ȳ + σ̂, N = 4, SNR not given). "
         "Closure = (gap_old − gap) / gap_old with old = the original KIRA-S checkpoint (E70b_ref is bit-identical to it at PLD3).", ""]
    for k in (3, 6):
        bp = E.e06_preds("test_signal", k)
        rows = {"Bayes (mean / median)": (bp["mc"], bp["ma"], bp["dc"], bp["da"])}
        oc, oa = baseline("kiras3" if k == 3 else "kiras6", "kiras", k, d)
        rows[f"old KIRA-S{k}"] = (oc, oa, oc, oa)
        mc, ma = baseline("mlp3" if k == 3 else "mlp6", "mlp", k, d)
        rows[f"MLP-{k}"] = (mc, ma, mc, ma)
        L += [f"## PLD{k}: test_signal, CBF RMSE / MAE and ATT RMSE / MAE per SNR bin", "",
              "| Model | " + " | ".join(BINS) + " |", "|---|" + "---|" * len(BINS)]
        for nm, (c1, a1, c2, a2) in rows.items():
            for tgt, t, p1, p2, nd in (("CBF", tc, c1, c2, 3), ("ATT", ta, a1, a2, 4)):
                cells = [f"{E.metrics(t[st[b]], p1[st[b]])['RMSE']:.{nd}f} / {E.metrics(t[st[b]], p2[st[b]])['MAE']:.{nd}f}" for b in BINS]
                L.append(f"| {nm} {tgt} | " + " | ".join(cells) + " |")
        for ex in ROWS[k]:
            p = E.EXP / ex / "results.json"
            if not p.exists():
                L.append(f"| {ex} | (not evaluated) |" + " |" * (len(BINS) - 1))
                continue
            r = json.loads(p.read_text())["sets"]["test_signal"]
            for tgt, nd in (("CBF", 3), ("ATT", 4)):
                cells = [f"{r[b][tgt]['run']['RMSE'][0]:.{nd}f} / {r[b][tgt]['run']['MAE'][0]:.{nd}f}" for b in BINS]
                L.append(f"| {ex} {tgt} | " + " | ".join(cells) + " |")
        L += ["", f"### PLD{k}: gap to Bayes on test_signal (all) and closure vs the old KIRA-S{k}", "",
              "| Model | CBF RMSE gap | closure | CBF MAE gap | closure | ATT RMSE gap | closure | ATT MAE gap | closure |", "|---|---|---|---|---|---|---|---|---|"]
        for ex in ROWS[k]:
            p = E.EXP / ex / "results.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())["sets"]["test_signal"]["all"]
            cells = []
            for tgt, nd in (("CBF", 3), ("ATT", 4)):
                for x in ("RMSE", "MAE"):
                    cells += [E.fmt_ci(r[tgt]["gap"][x], nd, True), f"{100 * r[tgt]['closure_vs_old'][x]:+.0f} %"]
            L.append(f"| {ex} | " + " | ".join(cells) + " |")
        if k == 3:
            rs = [json.loads((E.EXP / ex / "results.json").read_text())["sets"]["test_signal"] for ex in SEEDS
                  if (E.EXP / ex / "results.json").exists()]
            if len(rs) == len(SEEDS):
                L += ["", "Single-seed mean ± SD (E78_combined, E78_s2, E78_s3), test_signal:", "",
                      "| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |", "|---|---|---|---|---|"]
                for b in BINS:
                    cells = []
                    for tgt, x, nd in (("CBF", "RMSE", 3), ("CBF", "MAE", 3), ("ATT", "RMSE", 4), ("ATT", "MAE", 4)):
                        v = np.array([r[b][tgt]["run"][x][0] for r in rs])
                        cells.append(f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}")
                    L.append(f"| {b} | " + " | ".join(cells) + " |")
        L += ["", f"### PLD{k}: all test sets, overall CBF RMSE / MAE and ATT RMSE / MAE (old KIRA-S{k} from each results.json)", "",
              "| Model | " + " | ".join(LEVEL_SETS) + " |", "|---|" + "---|" * len(LEVEL_SETS)]
        first = True
        for ex in ROWS[k]:
            p = E.EXP / ex / "results.json"
            if not p.exists():
                continue
            R = json.loads(p.read_text())["sets"]
            todo = ([("old KIRA-S%d" % k, "old_metrics")] if first else []) + [(ex, "run")]
            first = False
            for nm, key in todo:
                for tgt, nd in (("CBF", 3), ("ATT", 4)):
                    def v(sn, x):
                        q = R[sn]["all"][tgt][key][x]
                        return q[0] if isinstance(q, list) else q
                    cells = [f"{v(sn, 'RMSE'):.{nd}f} / {v(sn, 'MAE'):.{nd}f}" if sn in R else "–" for sn in LEVEL_SETS]
                    L.append(f"| {nm} {tgt} | " + " | ".join(cells) + " |")
        L.append("")
    # Stage-B changes
    L += ["## Stage-B changes (one change each vs E70b_ref; val screen STAGE_B_val_screen.md, test = e7_eval once if kept)", "",
          "| Change | Val: CBF RMSE all | Val: CBF RMSE SNR 2–5 | Val: ATT RMSE all | Keep | Test: CBF RMSE (paired vs ref) | Test: CBF MAE | Test: ATT RMSE | Test closure CBF RMSE / MAE |",
          "|---|---|---|---|---|---|---|---|---|"]
    scr = json.loads((E.EXP / "STAGE_B_val_screen.json").read_text())["cands"]
    for ex in STAGE_B:
        v = scr.get(ex)
        vc = (E.fmt_ci(v["diff"]["all"]["CBF_RMSE"], 3, True), E.fmt_ci(v["diff"]["snr2-5"]["CBF_RMSE"], 3, True),
              E.fmt_ci(v["diff"]["all"]["ATT_RMSE"], 4, True), "yes" if v["keep"] else "no") if v else ("–", "–", "–", "see README")
        p = E.EXP / ex / "results.json"
        if p.exists():
            r = json.loads(p.read_text())["sets"]["test_signal"]["all"]
            tcell = (E.fmt_ci(r["CBF"]["vs_ref"]["RMSE"], 3, True), E.fmt_ci(r["CBF"]["vs_ref"]["MAE"], 3, True),
                     E.fmt_ci(r["ATT"]["vs_ref"]["RMSE"], 4, True),
                     f"{100 * r['CBF']['closure_vs_ref']['RMSE']:+.0f} % / {100 * r['CBF']['closure_vs_ref']['MAE']:+.0f} %")
        else:
            tcell = ("–", "–", "–", "–")
        L.append(f"| {ex} | " + " | ".join(vc) + " | " + " | ".join(tcell) + " |")
    (E.EXP / "STAGE_BC_SUMMARY_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
