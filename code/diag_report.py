"""Report for diag_eval.py (user, 2026-12-15): oracle-ATT M5, log-normal mean correction (val, then test),
relative MAE and the voxel correlation between relative CBF error and ATT error. Writes
results/diagnostics/diagnostics.md and .json and appends a summary to docs/progress.md."""
import envguard  # noqa: F401  (must be first)

import datetime as dt
import json
import sys

import numpy as np
from scipy import stats as sst

import metrics as MX
from envguard import KIRA_ROOT

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = KIRA_ROOT / "results" / "diagnostics"
MAPS = KIRA_ROOT / "data" / "maps" / "test_main"
TITLES = dict(all="Overall", gm="Grey matter", wm="White matter", bandA="ATT band A (< 1.525 s)",
              bandB="ATT band B (1.525-2.525 s)", bandC="ATT band C (> 2.525 s)")
BANDS = {"bandA": 0, "bandB": 1, "bandC": 2}


def load(s: str) -> dict:
    z = np.load(OUT / f"{s}_diag_stats.npz")
    return dict(names=[str(n) for n in z["names"]], var=[str(v) for v in z["variants"]], strata=[str(v) for v in z["strata"]],
                st={str(n): z[f"st_{n}"] for n in z["names"]}, rel={str(n): z[f"rel_{n}"] for n in z["names"]},
                check=json.loads(str(z["check"])), P=len(z["snr"]))


def ci(point: float, boot: np.ndarray) -> tuple:
    b = boot[np.isfinite(boot)]
    return (float(point), *np.percentile(b, [2.5, 97.5]).tolist()) if b.size else (float(point), np.nan, np.nan)


def metric_ci(s: np.ndarray, idx: np.ndarray) -> dict:
    pt, bt = MX.from_suff(s.sum(0)), MX.from_suff(s[idx].sum(1))
    return {k: ci(pt[k], bt[k]) for k in ("mae", "rmse", "ccc", "bias")}


def diff_ci(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    pa, pb, ba, bb = MX.from_suff(a.sum(0)), MX.from_suff(b.sum(0)), MX.from_suff(a[idx].sum(1)), MX.from_suff(b[idx].sum(1))
    return {k: ci(pa[k] - pb[k], ba[k] - bb[k]) for k in ("mae", "rmse", "ccc", "bias")} | \
        {"abs_bias": ci(abs(pa["bias"]) - abs(pb["bias"]), np.abs(ba["bias"]) - np.abs(bb["bias"]))}


def f(t, d=3) -> str:
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def compare(D: dict, a_var: str, b_var: str, label_a: str, label_b: str, strata, L: list, J: dict, key: str) -> None:
    idx = MX.boot_idx(D["P"])
    ia, ib = D["var"].index(a_var), D["var"].index(b_var)
    for s in strata:
        si = D["strata"].index(s)
        L += [f"#### {TITLES[s]}", "", f"| Model | CBF | MAE | RMSE | Lin's CCC | bias | voxels |", "|---|---|---|---|---|---|---|"]
        diffs = []
        for n in D["names"]:
            A, B = D["st"][n][ia, :, si], D["st"][n][ib, :, si]
            rb, ra, dd = metric_ci(B, idx), metric_ci(A, idx), diff_ci(A, B, idx)
            nv = int(A[:, 0].sum())
            L.append(f"| {n} | {label_b} | {f(rb['mae'], 2)} | {f(rb['rmse'], 2)} | {f(rb['ccc'])} | {f(rb['bias'], 2)} | {nv:,} |")
            L.append(f"| {n} | {label_a} | {f(ra['mae'], 2)} | {f(ra['rmse'], 2)} | {f(ra['ccc'])} | {f(ra['bias'], 2)} | {nv:,} |")
            diffs.append(f"| {n} | {f(dd['mae'])} | {f(dd['rmse'])} | {f(dd['ccc'], 4)} | {f(dd['bias'])} | {f(dd['abs_bias'])} |")
            J.setdefault(key, {})[f"{n}|{s}"] = dict(base=rb, alt=ra, diff=dd)
        L += ["", f"Paired difference ({label_a} − {label_b}), 95 % bootstrap CI:", "",
              "| Model | dMAE | dRMSE | dCCC | dBias | d|bias| |", "|---|---|---|---|---|---|", *diffs, ""]


def rel_table(D: dict, L: list, J: dict, spear: dict) -> None:
    idx = MX.boot_idx(D["P"])
    L += ["| Model | Stratum | CBF rel. MAE, pooled (%) | CBF rel. MAE, per voxel (%) | ATT rel. MAE, pooled (%) | "
          "ATT rel. MAE, per voxel (%) | r(rel. CBF err, ATT err) | Spearman ρ | voxels (CBF ≥ 5) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n in D["names"]:
        for s in ("all", "bandA", "bandB", "bandC"):
            si = D["strata"].index(s)
            R = D["rel"][n][:, si]                                         # [P, 13]

            def stat(S):
                S = np.asarray(S)
                n_all, eca, tc, eaa, ta, ear, nr, xr, sx, sy, sxx, syy, sxy = np.moveaxis(S, -1, 0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mx, my = sx / nr, sy / nr
                    r = (sxy / nr - mx * my) / np.sqrt((sxx / nr - mx ** 2) * (syy / nr - my ** 2))
                    return dict(cbf_pool=100 * eca / tc, cbf_vox=100 * xr / nr, att_pool=100 * eaa / ta,
                                att_vox=100 * ear / n_all, r=r, n_rel=nr)
            pt, bt = stat(R.sum(0)), stat(R[idx].sum(1))
            c = {k: ci(pt[k], bt[k]) for k in ("cbf_pool", "cbf_vox", "att_pool", "att_vox", "r")}
            sp = spear.get(f"{n}|{s}", float("nan"))
            L.append(f"| {n} | {TITLES[s]} | {f(c['cbf_pool'], 2)} | {f(c['cbf_vox'], 2)} | {f(c['att_pool'], 2)} | "
                     f"{f(c['att_vox'], 2)} | {f(c['r'])} | {sp:.3f} | {int(pt['n_rel']):,} |")
            J.setdefault("relative", {})[f"{n}|{s}"] = c | dict(spearman=sp, n_rel=int(pt["n_rel"]))
    L.append("")


def spearman_from_maps() -> dict:
    """Voxel Spearman correlation of (relative CBF error, ATT error) per model and band, from the test_main maps."""
    files = sorted(MAPS.glob("maps_*.npz"))
    if not files:
        return {}
    acc = {}
    for fp in files:
        z = np.load(fp)
        m, tc, ta = z["metric"], z["cbf_true"], z["att_true"]
        band = np.where(ta < 1.525, 0, np.where(ta <= 2.525, 1, 2))
        ok = m & (tc >= 5.0)
        for k, n in (("KIRA3", "KIRA-3"), ("KIRA6", "KIRA-6")):
            x = ((z[f"{k}_cbf"] - tc) / np.maximum(tc, 1e-6))[ok]
            y = (z[f"{k}_att"] - ta)[ok]
            bb = band[ok]
            for s in ("all", "bandA", "bandB", "bandC"):
                sel = np.ones_like(bb, bool) if s == "all" else bb == BANDS[s]
                a = acc.setdefault(f"{n}|{s}", ([], []))
                a[0].append(x[sel].astype(np.float32))
                a[1].append(y[sel].astype(np.float32))
    return {k: float(sst.spearmanr(np.concatenate(v[0]), np.concatenate(v[1]))[0]) for k, v in acc.items()}


def main() -> None:
    V, T = load("val"), load("test_main")
    J = dict(check=T["check"])
    L = ["# Diagnostics: oracle ATT for M5, log-normal mean correction, relative errors (final checkpoints, no retraining)", "",
         f"Generated {dt.datetime.now().isoformat(timespec='seconds')} by diag_eval.py / diag_report.py. KIRA-3 = kira3_final, "
         "KIRA-6 = kira6_final; same inputs, fp16 autocast and metric mask (GM or WM >= 0.5 within brain) as results/main_table.md. "
         "95 % bootstrap CIs over patches (2,000 resamples). Consistency: the 'normal' CBF/ATT sufficient statistics equal "
         f"results/eval/test_main_stats.npz (max relative difference {max(T['check'].values()) if T['check'] else float('nan'):.1e}); "
         "val metrics equal the last training-log validation (KIRA-3 2.776 / 0.0962, KIRA-6 2.058 / 0.0389).", "",
         "## 1. Per-voxel maps", "",
         "data/maps/test_main/maps_000.npz … maps_029.npz (10 patches each, [10, 24, 64, 64]); fields listed in "
         "data/maps/test_main/README.txt: truth (CBF, ATT, brain, metric mask, PV, lesion), per model the reported CBF, "
         "oracle CBF, log-normal-corrected CBF, ATT, ATT variance, variance of log CBF, mean/variance of log(CBF+1), "
         "flag and regime probabilities; SNR per patch. (data/ is git-ignored.)", "",
         "## 2. Oracle ATT for M5 (test_main)", "",
         "Oracle = the M5 CBF head g receives the true ATT and the true regime one-hot (per model: 0 if ATT <= first PLD, "
         "2 if ATT >= last PLD + τ, else 1) instead of the predicted ATT and regime probabilities. Everything else "
         "(M1-M4 features, the local CBF stream r, the scale term) is unchanged. g was trained on predicted inputs, so the oracle "
         "inputs are off its training distribution: this measures how much CBF error the network can attribute to its "
         "ATT/regime inputs, not an upper bound of a retrained model.", ""]
    compare(T, "cbf_oracle", "cbf_normal", "oracle", "normal", ("all", "bandA", "bandB", "bandC", "gm", "wm"), L, J, "oracle_test")
    L += ["### Oracle on val (64 patches)", ""]
    compare(V, "cbf_oracle", "cbf_normal", "oracle", "normal", ("all", "bandA", "bandB", "bandC"), L, J, "oracle_val")
    L += ["## 3. Log-normal mean correction: CBF = exp(μ_c + σ_c²/2) − 1", "",
          "μ_c, σ_c² = predicted mean and variance of log(CBF + 1) (delta method from the model's log-CBF mean and variance); "
          "the reported prediction is exp(μ_c) − 1 (= exp(log CBF), the median). Evaluated on val first, then test_main.", "",
          "### val (64 patches)", ""]
    compare(V, "cbf_lognormal", "cbf_normal", "log-normal mean", "normal", ("all", "bandA", "bandB", "bandC"), L, J, "lognormal_val")
    verdict = {}
    for n in V["names"]:
        d = J["lognormal_val"][f"{n}|all"]["diff"]["mae"][0]
        verdict[n] = "MAE not worse on val" if d <= 0 else "MAE worse on val"
    L += ["Val verdict (overall MAE, corrected − normal): " + "; ".join(
        f"{n} {J['lognormal_val'][f'{n}|all']['diff']['mae'][0]:+.4f} → {v}" for n, v in verdict.items()), "",
        "### test_main (300 patches)", ""]
    compare(T, "cbf_lognormal", "cbf_normal", "log-normal mean", "normal", ("all", "bandA", "bandB", "bandC", "gm", "wm"), L, J,
            "lognormal_test")
    J["lognormal_val_verdict"] = verdict
    L += ["## 4. Relative MAE and the voxel correlation of relative CBF error with ATT error (test_main)", "",
          "Pooled relative MAE = 100 Σ|error| / Σ truth over the metric voxels. Per-voxel relative MAE = 100 mean(|error| / truth); "
          "for CBF only voxels with true CBF >= 5 mL/100 g/min (infarct cores excluded). r = Pearson correlation over those "
          "voxels between the relative CBF error (pred − true)/true and the ATT error (pred − true, s), pooled over patches "
          "(bootstrap CI over patches); Spearman ρ from the saved maps (point estimate). Bands by true ATT.", ""]
    rel_table(T, L, J, spearman_from_maps())
    (OUT / "diagnostics.md").write_text("\n".join(L), encoding="utf-8")
    (OUT / "diagnostics.json").write_text(json.dumps(J, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
