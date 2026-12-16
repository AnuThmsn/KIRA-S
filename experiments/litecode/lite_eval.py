"""KIRA-Lite test evaluation (once per finished model). Same protocol as E78's test evaluation (e7code/e7_eval.py):
test_signal = the E06 subset (first 100,000; SNR log-U 2-60; strata incl. SNR bins 2-5 ... 40-60), test_snr_signal
levels 10-50 (E06 subsets, 50,000 each) and noise-free (first 50,000), test_voxels (frozen test_main base voxels; blocks
= patches). Reference = the E78 run with the same seed (4321 E78_combined, 1234 E78_s2, 5678 E78_s3), 'old' = the old
KIRA-S3 checkpoint; gap to the E06 Bayes optimum and closure vs old KIRA-S3. Adds calibration (SD of the standardised
errors: log(CBF + 1) with the model's log1p moments, ATT with the mixture variance) and 90 % coverage of the
Gaussian intervals from the raw variances, per set and SNR bin. Saves per-signal predictions (test_preds.npz: this
model, the matched E78 run, old KIRA-S3; E06 sets and noise-free, not test_voxels) for the 3-seed summary.
Targets (brief): test_signal CBF RMSE <= 5.05 (stretch <= 4.95), ATT RMSE / MAE not worse than old KIRA-S3 beyond the CI
half-width, <= 25k parameters.
Usage: python experiments/litecode/lite_eval.py E120_lite [--force]"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

sys.path.insert(0, str(HERE.parent / "e7code"))
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import e7_eval as EV  # noqa: E402
import e7lib as E  # noqa: E402
import sig_common as sc  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
REF_BY_SEED = {4321: "E78_combined", 1234: "E78_s2", 5678: "E78_s3"}
TARGET = dict(CBF_RMSE=5.05, CBF_RMSE_stretch=4.95, params=25_000)
Z90 = 1.6448536269514722


def lite_predictor(d, cfg):
    net = LM.KiraLite(**cfg.get("model", {})).cuda().eval()
    common.load_weights(net, d / "ckpt" / "best.pt")
    w = torch.tensor(sc.plds_of(3), device="cuda")
    last = {}

    @torch.no_grad()
    def f(dd):
        out = {x: [] for x in ("cbf", "att", "lc_mu", "lc_var", "att_var")}
        for i in range(0, dd["cbf"].numel(), 50_000):
            y, s = sc.inputs(dd["ybar6"][i:i + 50_000], dd["sig6"][i:i + 50_000], 3, med_frac=cfg.get("eval_med_floor", 0.1))
            o = net(y, s, w)
            for x in out:
                out[x].append(o[x].float())
        r = {x: torch.cat(v).double().cpu().numpy() for x, v in out.items()}
        last.clear()
        last.update(r)
        return r["cbf"], r["att"]
    return f, net, last


def calib(t, full, masks):
    zc = (np.log1p(np.maximum(t["CBF"], 0)) - full["lc_mu"]) / np.sqrt(full["lc_var"])
    za = (t["ATT"] - full["att"]) / np.sqrt(full["att_var"])
    return {sn: dict(n=int(m.sum()), sdz_CBF=float(zc[m].std()), sdz_ATT=float(za[m].std()),
                     cov90_CBF=float((np.abs(zc[m]) <= Z90).mean()), cov90_ATT=float((np.abs(za[m]) <= Z90).mean()))
            for sn, m in masks.items() if m.sum() >= 1000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = (E.EXP / a.exp).resolve()
    if (d / "results.json").exists() and not a.force:
        print("results.json exists: the test sets are evaluated once per model")
        return
    if not ((d / "ckpt" / "FINISHED").exists() or (d / "FAILED").exists()):     # FAILED (rule v3): best epoch kept
        raise SystemExit("not finished")
    cfg = E.load_cfg(d)
    rd = E.EXP / REF_BY_SEED[cfg["seed"]]
    t0 = time.time()
    f_run, net, full = lite_predictor(d, cfg)
    P = dict(run=f_run, ref=E.predictor(rd)[0], old=EV.old_predictor(3))
    meta = json.loads((d / "ckpt" / "meta.json").read_text())
    rep = LM.param_report(net)
    res = dict(id=cfg["id"], name=cfg["name"], exp=d.name, ref=rd.name, config=cfg, k=3, sets={}, calib={},
               params=rep["inference"], params_total_incl_aux=rep["total"], param_report=rep,
               train_time_s=meta.get("train_time_s"), epochs=[(meta.get("epochs_run"), meta.get("best_epoch"), meta.get("stop"))])
    save = {}

    def run_set(sname, dd, bayes, has_bins, snr=None, levels=None, groups=None, t=None):
        if t is None:
            t = dict(CBF=dd["cbf"].double().cpu().numpy(), ATT=dd["att"].double().cpu().numpy())
        preds = {nm: dict(zip(("CBF", "ATT"), f(dd))) for nm, f in P.items()}
        preds["run"] = dict(CBF=full["cbf"], ATT=full["att"])
        res["sets"][sname] = EV.evaluate_set(sname, t, preds, bayes, has_bins, snr)
        st = E.strata(t["CBF"], t["ATT"], snr if has_bins else None)
        res["calib"][sname] = calib(t, full, {k: v for k, v in st.items() if k == "all" or k.startswith("snr")})
        for nm in preds:
            for tg in ("CBF", "ATT"):
                save[f"{sname}__{nm}__{tg}"] = preds[nm][tg].astype(np.float32)
        for x in ("lc_mu", "lc_var", "att_var"):
            save[f"{sname}__run__{x}"] = full[x].astype(np.float32)
        save[f"{sname}__truth__CBF"], save[f"{sname}__truth__ATT"] = t["CBF"].astype(np.float32), t["ATT"].astype(np.float32)
        if snr is not None:
            save[f"{sname}__truth__snr"] = np.asarray(snr, np.float32)

    sets = E.load_e06_sets()
    for sname, dd in sets.items():
        bp = E.e06_preds(sname, 3)
        run_set(sname, dd, dict(CBF=(bp["mc"], bp["dc"]), ATT=(bp["ma"], bp["da"])), sname == "test_signal",
                dd["snr"].double().cpu().numpy())
        if sname == "test_signal":
            for x in ("mc", "dc", "ma", "da"):
                save[f"test_signal__bayes__{x}"] = bp[x].astype(np.float32)
    tsn = sc.load_signal_set("test_snr_signal")
    sel = torch.nonzero(tsn["level"].round().long() == 0)[:50_000, 0]
    dd = {x: tsn[x][sel] for x in ("ybar6", "sig6", "cbf", "att")}
    del tsn
    run_set("noise_free", dd, None, False)
    # test_voxels (per test_main file; concatenated, as e7_eval)
    acc = {nm: dict(CBF=[], ATT=[]) for nm in P}
    accf = {x: [] for x in ("cbf", "att", "lc_mu", "lc_var", "att_var")}
    tv = dict(CBF=[], ATT=[], snr=[], patch=[])
    for ip, vx in enumerate(EV.voxel_set()):
        b = vx["base"].cpu().numpy()
        for nm, f in P.items():
            c, a_ = f(vx)
            acc[nm]["CBF"].append(c[b])
            acc[nm]["ATT"].append(a_[b])
            if nm == "run":
                for x in accf:
                    accf[x].append(full[x][b])
        tv["CBF"].append(vx["cbf"].double().cpu().numpy()[b])
        tv["ATT"].append(vx["att"].double().cpu().numpy()[b])
        tv["snr"].append(vx["snr"].double().cpu().numpy()[b])
        tv["patch"].append(np.full(int(b.sum()), ip))
    tv = {x: np.concatenate(v) for x, v in tv.items()}
    preds = {nm: {x: np.concatenate(v) for x, v in dd_.items()} for nm, dd_ in acc.items()}
    fullv = {x: np.concatenate(v) for x, v in accf.items()}
    res["sets"]["test_voxels"] = EV.evaluate_set("test_voxels", tv, preds, None, False, tv["snr"], EV.VOX_SNR, groups=tv["patch"])
    res["calib"]["test_voxels"] = calib(tv, fullv, {"all": np.ones(tv["CBF"].size, bool),
                                                     **{f"snr{v:g}": np.abs(tv["snr"] - v) < 1e-3 for v in EV.VOX_SNR}})
    # test_voxels per-voxel predictions are not saved (20M voxels; the paired CIs are in results.json)
    # inference time (5 x the 100k test_signal subset, as e7_eval)
    X = sets["test_signal"]
    torch.cuda.synchronize()
    t1 = time.time()
    for _ in range(5):
        f_run(X)
    torch.cuda.synchronize()
    res["infer_s_per_1M"] = (time.time() - t1) / (5 * X["cbf"].numel()) * 1e6
    ts = res["sets"]["test_signal"]["all"]
    att_ok = all(ts["ATT"]["vs_old"][x][0] <= (ts["ATT"]["vs_old"][x][2] - ts["ATT"]["vs_old"][x][1]) / 2 for x in ("RMSE", "MAE"))
    c_rmse = ts["CBF"]["run"]["RMSE"][0]
    res["targets"] = dict(cbf_rmse=c_rmse, cbf_met=bool(c_rmse <= TARGET["CBF_RMSE"]), stretch_met=bool(c_rmse <= TARGET["CBF_RMSE_stretch"]),
                          att_not_worse_than_old=bool(att_ok), params_met=bool(rep["inference"] <= TARGET["params"]), thresholds=TARGET)
    res["eval_time_s"] = time.time() - t0
    np.savez_compressed(d / "test_preds.npz", **save)
    (d / "results.json").write_text(json.dumps(res, indent=1))
    md = EV.report(res).replace("(reference", "(paired reference")
    L = ["", "## Calibration (SD of standardised errors; 1 = calibrated) and 90 % coverage of the Gaussian intervals", "",
         "| Set | Stratum | n | SD z CBF (log(CBF+1)) | SD z ATT | cover90 CBF | cover90 ATT |", "|---|---|---|---|---|---|---|"]
    for sn, rs in res["calib"].items():
        for st, r in rs.items():
            L.append(f"| {sn} | {st} | {r['n']} | {r['sdz_CBF']:.3f} | {r['sdz_ATT']:.3f} | {r['cov90_CBF']:.3f} | {r['cov90_ATT']:.3f} |")
    tg = res["targets"]
    L += ["", f"**Targets**: test_signal CBF RMSE {c_rmse:.3f} (≤ 5.05: {'met' if tg['cbf_met'] else 'not met'}; stretch ≤ 4.95: "
          f"{'met' if tg['stretch_met'] else 'not met'}); ATT not worse than old KIRA-S3 beyond CI: {'yes' if att_ok else 'no'}; "
          f"params {rep['inference']:,} (+ {rep['aux_train_only']} training-only aux) ≤ 25k: {'yes' if tg['params_met'] else 'no'}.", ""]
    (d / "results.md").write_text(md + "\n".join(L) + "\n", encoding="utf-8")
    print(md + "\n".join(L))


if __name__ == "__main__":
    main()
