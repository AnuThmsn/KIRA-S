"""Validation screening for the Stage-1 candidates (pre-registered rule, brief Stage 1):
keep a candidate if it lowers val CBF MAE or val ATT MAE by more than its CI half-width at SNR 10 or 15, without
making any other of the four MAE/RMSE numbers (CBF/ATT x MAE/RMSE) at SNR 10 or 15 worse by more than 2 %.
CI = 95 % block bootstrap (2,000 resamples, blocks of 1,000 signals) of the paired difference candidate - reference.

Usage: python experiments/bmcode/bm_valcmp.py REF_DIR CAND_DIR [CAND_DIR ...]   -> experiments/STAGE1_val_screen.{md,json}
Validation predictions are cached per experiment in <exp>/val_preds.npz (validation data only; no test data used)."""
import bmlib as BL  # noqa: I001

import json
import sys

import numpy as np

import bm_eval as BE

sys.stdout.reconfigure(encoding="utf-8")


def val_preds(d):
    p = d / "val_preds.npz"
    if p.exists():
        with np.load(p) as z:
            return z["cbf"], z["att"]
    cfgs = ens_members(d)
    v = BL.load_set("val", "cpu")
    X, snr = v["X"].numpy(), v["snr"].numpy()
    pcs, pas = [], []
    for md, cfg in cfgs:
        f, _ = BE.kira_predictor(md, cfg)
        pc, pa = f(X, snr)
        pcs.append(pc)
        pas.append(pa)
    pc, pa = np.mean(pcs, 0), np.mean(pas, 0)
    np.savez(p, cbf=pc, att=pa)
    return pc, pa


def ens_members(d):
    """[(dir whose ckpt is used, config)]: an ensemble config lists members; ckpt_from re-uses another run's weights."""
    cfg = BL.load_cfg(d / "config.yaml")
    if "ensemble" in cfg:
        out = []
        for m in cfg["ensemble"]:
            md = BL.EXP / m
            mc = BL.load_cfg(md / "config.yaml")
            if "point_cbf" in cfg:
                mc["point_cbf"] = cfg["point_cbf"]
            out.append((md, mc))
        return out
    return [(d, cfg)]


def boot_diff(t, a, b, fn, seed):
    nb = int(np.ceil(t.size / BL_BLOCK))
    parts = np.array_split(np.arange(t.size), nb)
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(2000):
        idx = np.concatenate([parts[i] for i in rng.integers(0, nb, nb)])
        ds.append(fn(t[idx], a[idx]) - fn(t[idx], b[idx]))
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


BL_BLOCK = 1000
MAE = lambda t, p: float(np.mean(np.abs(p - t)))  # noqa: E731
RMSE = lambda t, p: float(np.sqrt(np.mean((p - t) ** 2)))  # noqa: E731


def val_bayes(snr, tc_unused=None):
    """E05 Bayes posterior mean / median on the val SNR-10 and SNR-15 subsets (cached in E05_bayes_mmse/)."""
    p = BL.EXP / "E05_bayes_mmse" / "val_bayes.npz"
    if not p.exists():
        sys.path.insert(0, str(BL.EXP / "E05_bayes_mmse"))
        import bayes_mmse as BM
        v = BL.load_set("val", "cpu")
        m = np.isin(v["snr"].numpy(), [10.0, 15.0])
        md = BM.level_models()
        tc, ta, S = BM.theta_grid()
        pc, pa = BM.mmse(v["X"].numpy()[m], md, tc, ta, S)
        full = {k: np.full(m.size, np.nan, np.float32) for k in ("mc", "ma", "dc", "da")}
        full["mc"][m], full["ma"][m], full["dc"][m], full["da"][m] = pc, pa, BM.MED["cbf"], BM.MED["att"]
        np.savez(p, **full)
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def main():
    tag = ""
    args = sys.argv[1:]
    if args[0].startswith("--tag="):
        tag, args = "_" + args[0][6:], args[1:]
    ref = BL.Path(args[0]).resolve()
    cands = [BL.Path(c).resolve() for c in args[1:]]
    bay = val_bayes(None)
    v = BL.load_set("val", "cpu")
    snr, tc, ta = v["snr"].numpy(), v["cbf"].numpy(), v["att"].numpy()
    rc, ra = val_preds(ref)
    out_p = BL.EXP / f"STAGE1_val_screen{tag}.json"
    allres = json.loads(out_p.read_text()) if out_p.exists() else {}
    allres["_ref"] = ref.name
    for c in cands:
        cc, ca = val_preds(c)
        r = {}
        for s in (10, 15):
            m = snr == s
            for tgt, t, a_, b_ in (("CBF", tc, cc, rc), ("ATT", ta, ca, ra)):
                for name, fn in (("MAE", MAE), ("RMSE", RMSE)):
                    lo, hi = boot_diff(t[m], a_[m], b_[m], fn, seed=s)
                    r[f"{tgt}_{name}_{s}"] = dict(cand=fn(t[m], a_[m]), ref=fn(t[m], b_[m]), diff=fn(t[m], a_[m]) - fn(t[m], b_[m]),
                                                  ci=[lo, hi], half=(hi - lo) / 2)
        for s in (10, 15):                # gap to the Bayes optimum: RMSE vs posterior mean, MAE vs posterior median
            m = snr == s
            for tgt, t, a_, km, kd in (("CBF", tc, cc, "mc", "dc"), ("ATT", ta, ca, "ma", "da")):
                r[f"{tgt}_RMSE_{s}"]["bayes"] = RMSE(t[m], bay[km][m])
                r[f"{tgt}_MAE_{s}"]["bayes"] = MAE(t[m], bay[kd][m])
        gain = [k for k in r if "MAE" in k and r[k]["diff"] < -r[k]["half"]]
        worse = [k for k in r if r[k]["cand"] > 1.02 * r[k]["ref"]]
        r["_gain"], r["_worse_2pct"] = gain, worse
        r["_keep"] = bool(gain) and not worse
        allres[c.name] = r
    out_p.write_text(json.dumps(allres, indent=1))
    L = [f"# Stage 1 validation screen (reference {allres['_ref']}; paired 95 % block-bootstrap CIs, val SNR 10 / 15 subsets)", "",
         "Rule: keep if CBF or ATT MAE at SNR 10 or 15 drops by more than its CI half-width and no CBF/ATT MAE/RMSE at SNR 10 or 15 "
         "is worse by > 2 %.", "",
         "| Candidate | CBF MAE 10 | CBF MAE 15 | ATT MAE 10 | ATT MAE 15 | CBF RMSE 10 | CBF RMSE 15 | ATT RMSE 10 | ATT RMSE 15 | Keep |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    keys = ["CBF_MAE_10", "CBF_MAE_15", "ATT_MAE_10", "ATT_MAE_15", "CBF_RMSE_10", "CBF_RMSE_15", "ATT_RMSE_10", "ATT_RMSE_15"]
    for name, r in allres.items():
        if name.startswith("_"):
            continue
        cells = [f"{r[k]['cand']:.4f} ({r[k]['diff']:+.4f} [{r[k]['ci'][0]:+.4f}, {r[k]['ci'][1]:+.4f}])" for k in keys]
        L.append(f"| {name} | " + " | ".join(cells) + f" | {'**yes**' if r['_keep'] else 'no'} |")
    r0 = next(iter(v for k, v in allres.items() if not k.startswith("_")), None)
    if r0:
        L += ["", "Reference values: " + ", ".join(f"{k} {r0[k]['ref']:.4f}" for k in keys)]
    if r0 and "bayes" in r0["CBF_MAE_10"]:
        L += ["", "Bayes optimum on the same val signals (RMSE: posterior mean; MAE: posterior median): "
              + ", ".join(f"{k} {r0[k]['bayes']:.4f}" for k in keys),
              "", "| Candidate | " + " | ".join(f"gap {k}" for k in keys) + " |", "|---|" + "---|" * len(keys)]
        L.append("| reference | " + " | ".join(f"{r0[k]['ref'] - r0[k]['bayes']:+.4f}" for k in keys) + " |")
        for name, r in allres.items():
            if not name.startswith("_"):
                L.append(f"| {name} | " + " | ".join(f"{r[k]['cand'] - r[k]['bayes']:+.4f}" for k in keys) + " |")
    (BL.EXP / f"STAGE1_val_screen{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
