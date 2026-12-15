"""Validation check for the median sigma_hat floor (0.1 x the signal's median sigma_hat over PLDs), no retraining.
KIRA-S3/S6 on the val set (200,000 signals, N = 4, SNR 2-60) with and without the floor.
Decision rule (user, 2026-12-14): apply the floor only if val MAE is not worse (CBF and ATT, both models; point estimates).
Writes results/signal/floor_check.json and .md. Usage: python signal/sig_floor_check.py"""
import sig_common as sc  # noqa: I001

import json

import torch

import common
import metrics as MX
import sig_model as SM

FRAC = 0.1


@torch.no_grad()
def run(net, val, k, frac):
    w = torch.tensor(sc.plds_of(k), device="cuda")
    cb, at = [], []
    for a in range(0, val["cbf"].numel(), 50_000):
        y, s = sc.inputs(val["ybar6"][a:a + 50_000], val["sig6"][a:a + 50_000], k, med_frac=frac)
        o = net(y, s, w)
        cb.append(o["cbf"].float())
        at.append(o["att"].float())
    cb, at = torch.cat(cb), torch.cat(at)
    m = torch.ones_like(cb, dtype=torch.bool)
    rc = MX.from_suff(MX.suff(cb, val["cbf"], m))
    ra = MX.from_suff(MX.suff(at, val["att"], m))
    return dict(cbf_mae=float(rc["mae"]), cbf_rmse=float(rc["rmse"]), cbf_ccc=float(rc["ccc"]), cbf_max=float(cb.max()),
                att_mae=float(ra["mae"]), att_rmse=float(ra["rmse"]), att_ccc=float(ra["ccc"]))


def main() -> None:
    val = sc.load_signal_set("val")
    out, ok = {}, True
    for run_name, nm, k in (("kiras3", "KIRA-S3", 3), ("kiras6", "KIRA-S6", 6)):
        net = SM.KiraS().cuda().eval()
        common.load_weights(net, sc.CKPT / run_name / "best.pt")
        a, b = run(net, val, k, 0.0), run(net, val, k, FRAC)
        out[nm] = dict(no_floor=a, median_floor=b)
        ok &= b["cbf_mae"] <= a["cbf_mae"] and b["att_mae"] <= a["att_mae"]
    out["decision"] = dict(apply_floor=bool(ok), frac=FRAC,
                           rule="apply only if val MAE (CBF and ATT, KIRA-S3 and KIRA-S6) with the floor <= without")
    sc.RES.mkdir(parents=True, exist_ok=True)
    (sc.RES / "floor_check.json").write_text(json.dumps(out, indent=1))
    L = ["# Median sigma_hat floor — validation check (no retraining)", "",
         f"Floor: sigma_hat >= {FRAC} x the signal's median sigma_hat over its PLDs (in addition to 1e-4 ||y||).",
         "Val set: 200,000 signals, N = 4, SNR log-uniform 2-60.", "",
         "| Model | Floor | CBF MAE | CBF RMSE | CBF CCC | max CBF pred | ATT MAE (s) | ATT RMSE (s) | ATT CCC |",
         "|---|---|---|---|---|---|---|---|---|"]
    for nm in ("KIRA-S3", "KIRA-S6"):
        for key, lab in (("no_floor", "1e-4 ||y|| only"), ("median_floor", f"+ {FRAC} x median")):
            r = out[nm][key]
            L.append(f"| {nm} | {lab} | {r['cbf_mae']:.4f} | {r['cbf_rmse']:.4f} | {r['cbf_ccc']:.5f} | {r['cbf_max']:.1f} | "
                     f"{r['att_mae']:.5f} | {r['att_rmse']:.5f} | {r['att_ccc']:.5f} |")
    L += ["", f"Decision: {'apply the floor' if ok else 'do NOT apply the floor'} ({out['decision']['rule']})."]
    (sc.RES / "floor_check.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
