"""Amendment 4: apply the PREREG Amendment 1 A2 (Kim-pv) and B (Kim-long) rules on val RMSE of the best-val checkpoints.

Trigger: RMSE_candidate < 0.95 * RMSE_kim_f20_s1 for CBF or for ATT (val, brain voxels, results/kim_compare/health/<run>.json).
Writes results/kim_compare/a4_decisions.json and prints a markdown summary.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import json  # noqa: E402

WT = Path(__file__).resolve().parents[2]
H = WT / "results" / "kim_compare" / "health"
SNRS = ["noise_free", "3", "5", "10", "15", "20", "30"]


def J(r):
    return json.loads((H / f"{r}.json").read_text())


def rm(x, s="val", g="all"):
    return {t: x[s]["groups"][g][t]["rmse"] for t in ("cbf", "att")}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    base = J("kim_f20_s1")
    b = rm(base)
    res = dict(baseline=dict(run="kim_f20_s1", **b))
    for key, run in (("A2_kim_pv", "kim_pv_f20_s1"), ("B_kim_long", "kim_long_s1")):
        c = rm(J(run))
        ratio = {t: c[t] / b[t] for t in c}
        res[key] = dict(run=run, **c, ratio_cbf=ratio["cbf"], ratio_att=ratio["att"],
                        triggered=bool(ratio["cbf"] < 0.95 or ratio["att"] < 0.95))
    a2, bb = res["A2_kim_pv"]["triggered"], res["B_kim_long"]["triggered"]
    if a2 and bb:
        plan = "primary comparator Kim-pv at 40 epochs: train kim_pv_long_s1 + kim_pv_long_s2/s3; Kim (40 ep) secondary"
    elif a2:
        plan = "primary comparator Kim-pv (20 epochs): train kim_pv_f20_s2/s3; Kim (kim_f20_s1..s3) secondary"
    elif bb:
        plan = "Kim final budget 40 epochs: Kim-long = seed 1234; train kim_long_s2/s3"
    else:
        plan = "primary comparator Kim (kim_f20_s1..s3); Kim-pv and Kim-long are sensitivity rows"
    res["plan"] = plan
    (WT / "results" / "kim_compare" / "a4_decisions.json").write_text(json.dumps(res, indent=1))
    L = ["| Run | val CBF RMSE | ratio vs kim_f20_s1 | val ATT RMSE | ratio | > 5 % better? |", "|---|---|---|---|---|---|",
         f"| kim_f20_s1 | {b['cbf']:.4f} | 1 | {b['att']:.5f} | 1 | — |"]
    for k in ("A2_kim_pv", "B_kim_long"):
        r = res[k]
        L.append(f"| {r['run']} | {r['cbf']:.4f} | {r['ratio_cbf']:.4f} | {r['att']:.5f} | {r['ratio_att']:.4f} | "
                 f"{'**yes**' if r['triggered'] else 'no'} |")
    L += ["", "Per-SNR val_snr RMSE (CBF / ATT):", "", "| Run | " + " | ".join(SNRS) + " |", "|---|" + "---|" * len(SNRS)]
    for run in ("kim_f20_s1", "kim_pv_f20_s1", "kim_long_s1"):
        x = J(run)
        L.append(f"| {run} | " + " | ".join(f"{x['val_snr'][s]['groups']['all']['cbf']['rmse']:.3f} / "
                                            f"{x['val_snr'][s]['groups']['all']['att']['rmse']:.4f}" for s in SNRS) + " |")
    L += ["", "| Run | band A | band B | band C | val_shift | val_ood |", "|---|---|---|---|---|---|"]
    for run in ("kim_f20_s1", "kim_pv_f20_s1", "kim_long_s1"):
        x = J(run)
        g = x["val"]["groups"]
        L.append(f"| {run} | " + " | ".join(f"{g[bd]['cbf']['rmse']:.3f} / {g[bd]['att']['rmse']:.4f}" for bd in ("bandA", "bandB", "bandC"))
                 + " | " + " | ".join(f"{x[s]['groups']['all']['cbf']['rmse']:.2f} / {x[s]['groups']['all']['att']['rmse']:.3f}"
                                      for s in ("val_shift", "val_ood")) + " |")
    L += ["", f"**Plan:** {plan}"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
