"""Stage S1 report: applies the PREREG.md section 6 thresholds to results/kim_compare/health/*.json and the training logs.

python code/kim_compare/health_report.py  -> results/kim_compare/HEALTH_TABLES.md, health/summary.json, health/figures/*.png
(The narrative HEALTH.md is written by hand from these tables.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import json  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

ROOT = envguard.KIRA_ROOT
WT = Path(__file__).resolve().parents[2]
H = WT / "results" / "kim_compare" / "health"
FIG = H / "figures"
LOGS = ROOT / "logs"
FAM = {"KIRA-NB": ["lite2d_nb_3", "lite2d_nb_3_s2", "lite2d_nb_3_s3"], "KIRA-σ": ["lite2d_3", "lite2d_3_s2", "lite2d_3_s3"],
       "Kim": ["kim_paper3_scaled_s1", "kim_paper3_scaled_s2", "kim_paper3_scaled_s3"], "Kim-raw": ["kim_paper3_s1"],
       "KIRA-σ-e20": ["lite2d_3_e20"]}
RUNS = [r for v in FAM.values() for r in v]
COL = {"KIRA-NB": "#2a6fdb", "KIRA-σ": "#1b9e77", "Kim": "#d95f02", "Kim-raw": "#e7a35c", "KIRA-σ-e20": "#7570b3"}
SNRS = ["noise_free", "3", "5", "10", "15", "20", "30"]


KV = re.compile(r"(\w+)=([-0-9.e+]+|nan|inf)")


def curves(run):
    rows, early = [], False
    for line in (LOGS / f"{run}.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if " EPOCH epoch=" in line:
            kv = dict(KV.findall(line.split(" EPOCH ", 1)[1]))
            e = int(kv["epoch"])
            rows = [r for r in rows if r["epoch"] < e]          # a resumed run re-logs from its checkpoint
            rows.append(dict(epoch=e, patches=int(kv["patches"]), train_loss=float(kv["train_loss"]), val_loss=float(kv["val_loss"]),
                             val_mae_cbf=float(kv["val_mae_cbf"]), val_mae_att=float(kv["val_mae_att"])))
        if "early stop at" in line:
            early = True
    L = [r["val_loss"] for r in rows]
    imp = [(L[i - 1] - L[i]) / abs(L[i - 1]) for i in range(len(L) - 3, len(L))] if len(L) >= 4 else []
    conv = early or (len(imp) == 3 and all(x < 0.005 for x in imp))
    return dict(rows=rows, last3_rel_improvement=imp, early_stop=early, converged=bool(conv))


def load():
    return {r: json.loads((H / f"{r}.json").read_text()) for r in RUNS if (H / f"{r}.json").exists()}


def g(res, s, grp="all", tg="cbf", k="rmse"):
    return res[s]["groups"][grp][tg].get(k, float("nan"))


def ms(v, d=3):
    v = np.asarray(v, float)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}"


def main():
    R = load()
    C = {r: curves(r) for r in RUNS}
    S, L = {}, ["# S1 health tables (validation data only; thresholds from PREREG.md §6)", ""]

    # 4.1a convergence
    L += ["## 4.1a Convergence (relative val-loss improvement of the last 3 epochs; converged if all < 0.5 % or early stop)", "",
          "| Run | Epochs | Last-3 improvements | Early stop | Verdict |", "|---|---|---|---|---|"]
    for r in RUNS:
        c = C[r]
        L.append(f"| {r} | {len(c['rows'])} | {', '.join(f'{x * 100:+.2f} %' for x in c['last3_rel_improvement'])} | "
                 f"{'yes' if c['early_stop'] else 'no'} | {'converged' if c['converged'] else '**not converged**'} |")
    S["convergence"] = {r: dict(converged=C[r]["converged"], last3=C[r]["last3_rel_improvement"]) for r in RUNS}

    # 4.1b capacity
    L += ["", "## 4.1b Capacity (one fixed batch of 8 slabs, 500 steps from a fresh init)", "",
          "| Architecture (run) | L0 | L500 | L_ref (trained) | Rule | Criterion | Verdict |", "|---|---|---|---|---|---|---|"]
    S["capacity"] = {}
    for p in sorted(H.glob("capacity_*.json")):
        c = json.loads(p.read_text())
        S["capacity"][c["run"]] = c
        L.append(f"| {c['run']} | {c['L0']:.4f} | {c['L_end']:.4f} | {c['L_ref_trained']:.4f} | {c['rule']} | {c['criterion']:.3f} | "
                 f"{'pass' if c['passed'] else '**FAIL**'} |")

    # main val metrics
    L += ["", "## Validation accuracy (val, 64 patches, base voxels)", "",
          "| Family | n | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE | val_shift CBF / ATT RMSE | val_ood CBF / ATT RMSE |", "|---|---|---|---|---|---|---|---|"]
    for f, runs in FAM.items():
        rr = [R[r] for r in runs if r in R]
        if not rr:
            continue
        L.append(f"| {f} | {len(rr)} | {ms([g(x, 'val') for x in rr])} | {ms([g(x, 'val', k='mae') for x in rr])} | "
                 f"{ms([g(x, 'val', tg='att') for x in rr], 4)} | {ms([g(x, 'val', tg='att', k='mae') for x in rr], 4)} | "
                 f"{ms([g(x, 'val_shift') for x in rr], 2)} / {ms([g(x, 'val_shift', tg='att') for x in rr], 3)} | "
                 f"{ms([g(x, 'val_ood') for x in rr], 2)} / {ms([g(x, 'val_ood', tg='att') for x in rr], 3)} |")

    # 4.2a degradation ratios
    L += ["", "## 4.2a Simulator overfitting: degradation ratio RMSE_set / RMSE_val (family mean); flag if > 1.25 × partner's", "",
          "| Family | shift CBF | shift ATT | ood CBF | ood ATT |", "|---|---|---|---|---|"]
    DR = {}
    for f, runs in FAM.items():
        rr = [R[r] for r in runs if r in R]
        if rr:
            DR[f] = {f"{s}_{tg}": float(np.mean([g(x, f'val_{s}', tg=tg) / g(x, 'val', tg=tg) for x in rr]))
                     for s in ("shift", "ood") for tg in ("cbf", "att")}
            L.append(f"| {f} | " + " | ".join(f"{DR[f][k]:.2f}" for k in ("shift_cbf", "shift_att", "ood_cbf", "ood_att")) + " |")
    flags = []
    for a in ("KIRA-NB", "KIRA-σ"):
        if a in DR and "Kim" in DR:
            for k in DR[a]:
                q = DR[a][k] / DR["Kim"][k]
                if q > 1.25:
                    flags.append(f"{a} simulator-overfitted on {k} (ratio {q:.2f} × Kim's)")
                if 1 / q > 1.25:
                    flags.append(f"Kim simulator-overfitted on {k} relative to {a} (ratio {1 / q:.2f} × {a}'s)")
    L += ["", "Flags: " + ("; ".join(flags) if flags else "none"), ""]
    S["degradation"] = dict(ratios=DR, flags=flags)

    # 4.2b seed stability
    L += ["## 4.2b Seed stability (SD across 3 seeds > 10 % of the mean is flagged)", "",
          "| Family | Endpoint | mean ± SD | SD / mean | Flag |", "|---|---|---|---|---|"]
    SS = []
    for f in ("KIRA-NB", "KIRA-σ", "Kim"):
        rr = [R[r] for r in FAM[f] if r in R]
        if len(rr) < 3:
            continue
        eps = {f"val {tg.upper()} RMSE": [g(x, "val", tg=tg) for x in rr] for tg in ("cbf", "att")}
        eps.update({f"val {tg.upper()} MAE": [g(x, "val", tg=tg, k="mae") for x in rr] for tg in ("cbf", "att")})
        for s in SNRS:
            for tg in ("cbf", "att"):
                eps[f"SNR {s} {tg.upper()} RMSE"] = [x["val_snr"][s]["groups"]["all"][tg]["rmse"] for x in rr]
        for s in ("val_shift", "val_ood"):
            for tg in ("cbf", "att"):
                eps[f"{s} {tg.upper()} RMSE"] = [g(x, s, tg=tg) for x in rr]
        for k, v in eps.items():
            v = np.asarray(v)
            cv = v.std(ddof=1) / abs(v.mean())
            SS.append(dict(family=f, endpoint=k, mean=float(v.mean()), sd=float(v.std(ddof=1)), cv=float(cv), flag=bool(cv > 0.10)))
            if cv > 0.10 or "val " in k[:4]:
                L.append(f"| {f} | {k} | {v.mean():.4g} ± {v.std(ddof=1):.3g} | {cv * 100:.1f} % | {'**flag**' if cv > 0.10 else ''} |")
    L += ["", f"Rows shown: overall val endpoints and every flagged endpoint ({sum(s['flag'] for s in SS)} flagged of {len(SS)}).", ""]
    S["seed_stability"] = SS

    # 4.3 collapse
    L += ["## 4.3a–d Collapse and degenerate solutions (val; per-SNR from the val SNR probe)", "",
          "| Run | SD ratio CBF / ATT (val) | min SD ratio over SNR CBF / ATT | slope CBF / ATT (val) | slope range over SNR CBF | slope range over SNR ATT | saturation | non-finite | Verdict |",
          "|---|---|---|---|---|---|---|---|---|"]
    S["collapse"] = {}
    for r in RUNS:
        if r not in R:
            continue
        x = R[r]
        sd = [g(x, "val", tg=t, k="sd_ratio") for t in ("cbf", "att")]
        sl = [g(x, "val", tg=t, k="slope") for t in ("cbf", "att")]
        sds = {t: [x["val_snr"][s]["groups"]["all"][t]["sd_ratio"] for s in SNRS] for t in ("cbf", "att")}
        sls = {t: [x["val_snr"][s]["groups"]["all"][t]["slope"] for s in SNRS] for t in ("cbf", "att")}
        sat = max(x["val"]["saturation"].values())
        fail = min(sd + sds["cbf"] + sds["att"]) < 0.5 or x["val"]["nonfinite"] > 0
        fl = [f"slope {t} {v:.2f}" for t, v in zip(("CBF", "ATT"), sl) if not 0.8 <= v <= 1.1]
        fl += [f"slope {t} SNR {s} {v:.2f}" for t in ("cbf", "att") for s, v in zip(SNRS, sls[t]) if not 0.8 <= v <= 1.1]
        if sat > 0.01:
            fl.append(f"saturation {sat:.3f}")
        S["collapse"][r] = dict(sd_ratio=sd, min_sd_ratio_snr={t: min(v) for t, v in sds.items()}, slope=sl, slope_snr=sls,
                                saturation=x["val"]["saturation"], nonfinite=x["val"]["nonfinite"], fail=fail, flags=fl)
        L.append(f"| {r} | {sd[0]:.3f} / {sd[1]:.3f} | {min(sds['cbf']):.3f} / {min(sds['att']):.3f} | {sl[0]:.3f} / {sl[1]:.3f} | "
                 f"{min(sls['cbf']):.2f}–{max(sls['cbf']):.2f} | {min(sls['att']):.2f}–{max(sls['att']):.2f} | {sat:.2e} | {x['val']['nonfinite']} | "
                 f"{'**FAIL**' if fail else ('flag: ' + '; '.join(fl) if fl else 'pass')} |")

    # 4.3e-h KIRA internals
    L += ["", "## 4.3e–h KIRA internals (val)", "",
          "| Run | mean π (A band) | mean π (B band) | mean π (C band) | share max π > 0.99 A / B / C | router acc early / normal / late | late-regime voxels | log-var at floor ATT / CBF | attention entropy (heads) | FiLM |γ−1| / |β| |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    S["kira"] = {}
    for r in RUNS:
        if r not in R or "kira" not in R[r]["val"]:
            continue
        k = R[r]["val"]["kira"]
        pim = lambda b: "/".join(f"{v:.2f}" for v in k[b]["pi_mean"])  # noqa: E731
        collapsed = any(all(k[b]["pi_mean"][c] > 0.95 for b in ("bandA", "bandB", "bandC")) for c in range(3))
        late = sum(k["router_confusion"][2])
        acc = "/".join("—" if v is None else f"{v:.3f}" for v in k["router_acc_per_true_regime"])
        ent = k["attention_entropy_per_head"]
        S["kira"][r] = dict(mixture_collapsed=collapsed, late_voxels=late, attention_collapsed_heads=[i for i, e in enumerate(ent) if e < 0.05],
                            lv_floor=[k["lv_att_floor_share"], k["lv_cbf_floor_share"]], film=k["film"],
                            film_unused=k["film"]["mean_abs_gamma_minus_1"] < 1e-3 and k["film"]["mean_abs_beta"] < 1e-3)
        L.append(f"| {r} | {pim('bandA')} | {pim('bandB')} | {pim('bandC')} | "
                 f"{k['bandA']['share_max_pi_gt_099']:.2f} / {k['bandB']['share_max_pi_gt_099']:.2f} / {k['bandC']['share_max_pi_gt_099']:.2f} | "
                 f"{acc} | {late} | {k['lv_att_floor_share']:.3f} / {k['lv_cbf_floor_share']:.3f} | {', '.join(f'{e:.2f}' for e in ent)} | "
                 f"{k['film']['mean_abs_gamma_minus_1']:.3f} / {k['film']['mean_abs_beta']:.3f} |")
    L += ["", "Mixture components: 0 = early (ATT ≤ 1.525 s), 1 = normal, 2 = late (ATT ≥ max PLD + τ = 4.825 s). "
          "Collapse flag (one component mean π > 0.95 in every band): " +
          ", ".join(f"{r}: {'yes' if v['mixture_collapsed'] else 'no'}" for r, v in S["kira"].items()), ""]

    # 4.3i Kim dead units
    L += ["## 4.3i Kim dead units (share of hidden ReLU units never active on any val brain voxel)", "", "| Run | c1 | c2 | c3 | c4 | c5 | c6 | Flag (> 50 % in a layer) |",
          "|---|---|---|---|---|---|---|---|"]
    S["kim_dead"] = {}
    for r in RUNS:
        if r in R and "kim_dead_units" in R[r]["val"]:
            d = R[r]["val"]["kim_dead_units"]
            S["kim_dead"][r] = d
            L.append(f"| {r} | " + " | ".join(f"{d[k]:.3f}" for k in ("c1", "c2", "c3", "c4", "c5", "c6")) +
                     f" | {'**flag**' if max(d.values()) > 0.5 else 'no'} |")

    # 4.4 invariance / physics
    L += ["", "## 4.4 Shortcut, invariance and physics tests", "",
          "| Run | M0×10: CBF ratio (median) / median rel err / p99 rel err / ATT p99 |Δ| s | PLD order max rel Δ | pv uniform ΔRMSE CBF / ATT | pv shuffle ΔRMSE CBF / ATT | shift max rel Δ | flip max rel Δ (RMSE flipped vs normal, CBF) | CBF monotone | physics recovery max |rel err| | no-signal median CBF (SNR 3/10/30) | flag (SNR 10) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    S["invariance"] = {}
    for r in RUNS:
        if r not in R:
            continue
        x = R[r]
        iv, phy, ns = x["invariance"], x["physics"], x["no_signal"]
        m0 = iv["m0"]
        kira = x["kind"].startswith("kira")
        m0_ok = m0["median_rel_err"] < 1e-3 and m0["p99_rel_err"] < 1e-2 and m0["att_p99_abs"] < 0.01
        pr = x["val"].get("pv_reliance")
        base = (g(x, "val"), g(x, "val", tg="att"))
        pvs = {}
        if pr:
            for k in ("pv_uniform", "pv_shuffle"):
                pvs[k] = ((pr[k]["cbf"]["rmse"] - base[0]) / base[0], (pr[k]["att"]["rmse"] - base[1]) / base[1])
        rec_ok = phy["physics_recovery"]["max_abs_rel_err"] < 0.01
        ns_fail = any(v["cbf_median"] > 10 for v in ns.values())
        S["invariance"][r] = dict(m0=m0, m0_pass=m0_ok if kira else None, perm=iv.get("perm_maxrel"),
                                  perm_pass=(iv.get("perm_maxrel", 1) < 1e-5) if kira else None, pv=pvs,
                                  pv_heavy=any(abs(v) > 0.2 for t in pvs.values() for v in t) if pvs else None,
                                  shift=iv["shift_maxrel"], shift_pass=iv["shift_maxrel"] < 1e-4, flip=iv["flip_maxrel"],
                                  flip_pass=iv["flip_maxrel"] < 1e-4, flip_rmse=iv["flip_rmse"],
                                  monotone=phy["cbf_sweep"]["strictly_increasing"], recovery=phy["physics_recovery"]["max_abs_rel_err"],
                                  recovery_pass=rec_ok if kira else None, no_signal=ns, no_signal_fail=ns_fail)
        perm_txt = (f"{iv['perm_maxrel']:.1e}" + (" (pass)" if iv["perm_maxrel"] < 1e-5 else " (**fail**)")) if kira else "n/a"
        pvt = lambda k: f"{pvs[k][0] * 100:+.1f} % / {pvs[k][1] * 100:+.1f} %" if k in pvs else "n/a"  # noqa: E731
        L.append(f"| {r} | {m0['cbf_ratio_median']:.5f} / {m0['median_rel_err']:.1e} / {m0['p99_rel_err']:.1e} / {m0['att_p99_abs']:.1e}"
                 f"{(' (pass)' if m0_ok else ' (**fail**)') if kira else ' (reported)'} | "
                 f"{perm_txt} | "
                 f"{pvt('pv_uniform')} | {pvt('pv_shuffle')} | {iv['shift_maxrel']:.1e}{' (pass)' if iv['shift_maxrel'] < 1e-4 else ' (**fail**)'} | "
                 f"{iv['flip_maxrel']:.2f} ({iv['flip_rmse']['cbf_flipped']:.3f} vs {iv['flip_rmse']['cbf_normal']:.3f}) | "
                 f"{'yes' if phy['cbf_sweep']['strictly_increasing'] else '**no**'} | {phy['physics_recovery']['max_abs_rel_err']:.4f}"
                 f"{(' (pass)' if rec_ok else ' (**fail**)') if kira else ''} | "
                 f"{ns['3.0']['cbf_median']:.2f} / {ns['10.0']['cbf_median']:.2f} / {ns['30.0']['cbf_median']:.2f}{' (**fail**)' if ns_fail else ' (pass)'} | "
                 f"{ns['10.0'].get('flag_median', float('nan')):.2f} |")
    L += ["", "ATT sweep (noise-free GM probes, CBF 60): predicted ATT at true 0.5 / 1.0 / 1.5 / 2.0 / 2.5 / 3.0 / 3.5 s", ""]
    for r in RUNS:
        if r in R:
            a = R[r]["physics"]["att_sweep"]
            pick = [a["pred_att"][a["true"].index(t)] for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)]
            L.append(f"- {r}: " + " / ".join(f"{v:.2f}" for v in pick))
    x0 = R.get("lite2d_nb_3") or next(iter(R.values()))
    lm = {r: R[r]["loss_mask"] for r in ("lite2d_nb_3", "kim_paper3_scaled_s1") if r in R}
    L += ["", "Training loss mask (one training batch, seed 9301): " + "; ".join(
        f"{r}: {v['mask']}, CSF-dominant voxels (pv_CSF > 0.7) in the mask {v['csf_dominant_in_mask']} "
        f"({v['csf_share_of_mask'] * 100:.1f} % of brain), their target CBF median {v['csf_target_cbf_median']:.1f}; background never in the mask; "
        f"router regime counts early/normal/late {v['regime_counts']}" for r, v in lm.items()), ""]

    # 4.5 failure map (family means)
    def fam_mean(f, s, grp, tg):
        v = [R[r][s]["groups"][grp][tg].get("rmse", np.nan) for r in FAM[f] if r in R]
        return float(np.mean(v)) if v else np.nan
    GR = [("Overall", "all"), ("GM", "gm"), ("WM", "wm"), ("edge", "edge"), ("interior", "interior"), ("band A", "bandA"), ("band B", "bandB"),
          ("band C", "bandC"), ("stenosis", "les_stenosis"), ("infarct", "les_infarct"), ("hyper", "les_hyper"),
          ("independent", "les_independent"), ("no lesion", "les_none"), ("dist 0", "dist_d0"), ("dist 1", "dist_d1"), ("dist 2", "dist_d2"),
          ("dist 3–5", "dist_d3_5"), ("dist > 5", "dist_d6p")] + [(f"CBF decile {i}", f"dec{i}") for i in range(1, 11)]
    fams = [f for f in ("KIRA-NB", "KIRA-σ", "Kim", "Kim-raw", "KIRA-σ-e20") if any(r in R for r in FAM[f])]
    L += ["## 4.5 Failure map (val, family mean RMSE; CBF | ATT s)", "", "| Group | n voxels | " + " | ".join(f"{f} CBF" for f in fams) + " | " +
          " | ".join(f"{f} ATT" for f in fams) + " |", "|---|---|" + "---|" * (2 * len(fams))]
    FM = {}
    for lab, grp in GR:
        n = x0["val"]["groups"][grp]["cbf"].get("n", 0)
        FM[grp] = {f: (fam_mean(f, "val", grp, "cbf"), fam_mean(f, "val", grp, "att")) for f in fams}
        L.append(f"| {lab} | {n:,} | " + " | ".join(f"{FM[grp][f][0]:.2f}" for f in fams) + " | " + " | ".join(f"{FM[grp][f][1]:.3f}" for f in fams) + " |")
    dec = json.loads((H / "cbf_decile_edges.json").read_text())["edges"]
    L += ["", "CBF decile edges (val true CBF): " + ", ".join(f"{e:.1f}" for e in dec), "",
          "| SNR (val probe) | " + " | ".join(f"{f} CBF" for f in fams) + " | " + " | ".join(f"{f} ATT" for f in fams) + " |", "|---|" + "---|" * (2 * len(fams))]
    for s in SNRS:
        vals = {f: (np.mean([R[r]["val_snr"][s]["groups"]["all"]["cbf"]["rmse"] for r in FAM[f] if r in R]),
                    np.mean([R[r]["val_snr"][s]["groups"]["all"]["att"]["rmse"] for r in FAM[f] if r in R])) for f in fams}
        FM[f"snr_{s}"] = vals
        L.append(f"| {s} | " + " | ".join(f"{vals[f][0]:.2f}" for f in fams) + " | " + " | ".join(f"{vals[f][1]:.3f}" for f in fams) + " |")
    S["failure_map"] = {k: {f: list(v) for f, v in d.items()} for k, d in FM.items()}
    bias = {f: {grp: (np.mean([R[r]["val"]["groups"][grp]["cbf"].get("bias", np.nan) for r in FAM[f] if r in R]),
                      np.mean([R[r]["val"]["groups"][grp]["att"].get("bias", np.nan) for r in FAM[f] if r in R]))
                for _, grp in GR} for f in fams}
    S["failure_bias"] = {f: {k: list(v) for k, v in d.items()} for f, d in bias.items()}
    L += ["", "Bias (pred − true) by group, family mean, CBF | ATT:", "", "| Group | " + " | ".join(f"{f} CBF" for f in fams) + " | " +
          " | ".join(f"{f} ATT" for f in fams) + " |", "|---|" + "---|" * (2 * len(fams))]
    for lab, grp in GR:
        L.append(f"| {lab} | " + " | ".join(f"{bias[f][grp][0]:+.2f}" for f in fams) + " | " + " | ".join(f"{bias[f][grp][1]:+.3f}" for f in fams) + " |")

    (WT / "results" / "kim_compare" / "HEALTH_TABLES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    S["curves"] = {r: C[r]["rows"] for r in RUNS}
    (H / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    figures(R, C, fams)
    print("written HEALTH_TABLES.md, summary.json, figures")


def figures(R, C, fams):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    # learning curves
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for f, runs in FAM.items():
        for i, r in enumerate(runs):
            rows = C[r]["rows"]
            if not rows:
                continue
            p = [x["patches"] / 1000 for x in rows]
            kw = dict(color=COL[f], lw=1.6, alpha=0.9, label=f if i == 0 else None, ls="-" if i == 0 else ("--" if i == 1 else ":"))
            ax[0].plot(p, [x["val_mae_cbf"] for x in rows], **kw)
            ax[1].plot(p, [x["val_mae_att"] for x in rows], **kw)
            if f.startswith("KIRA"):
                ax[2].plot(p, [x["val_loss"] for x in rows], **kw)
    ax[0].set_ylabel("val CBF MAE (ml/100 g/min)"), ax[1].set_ylabel("val ATT MAE (s)"), ax[2].set_ylabel("val loss (KIRA NLL)")
    for a in ax:
        a.set_xlabel("training slabs (thousands)")
        a.grid(alpha=0.3)
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_ylim(2.3, 4.5), ax[1].set_ylim(0.08, 0.22), ax[2].set_ylim(-1.2, 2.0)
    fig.suptitle("Learning curves (seed 1 solid, seed 2 dashed, seed 3 dotted); Kim's loss is on another scale (val MAE shown)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves.png", dpi=110)
    plt.close(fig)
    # Kim val loss separately
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for f in ("Kim",):
        for i, r in enumerate(FAM[f]):
            rows = C[r]["rows"]
            ax.plot([x["patches"] / 1000 for x in rows], [x["val_loss"] for x in rows], color=COL[f], ls=["-", "--", ":"][i], label=r)
    ax.set_xlabel("training slabs (thousands)"), ax.set_ylabel("val loss (Kim, scaled RMSE sum)"), ax.grid(alpha=0.3), ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves_kim.png", dpi=110)
    plt.close(fig)
    # RMSE vs SNR with seed band
    xs = np.arange(len(SNRS))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for f in fams:
        rr = [R[r] for r in FAM[f] if r in R]
        for k, tg in enumerate(("cbf", "att")):
            v = np.array([[x["val_snr"][s]["groups"]["all"][tg]["rmse"] for s in SNRS] for x in rr])
            m = v.mean(0)
            ax[k].plot(xs, m, "-o", color=COL[f], label=f, ms=4)
            if len(rr) > 1:
                ax[k].fill_between(xs, v.min(0), v.max(0), color=COL[f], alpha=0.18)
    for k, lab in enumerate(("CBF RMSE (ml/100 g/min)", "ATT RMSE (s)")):
        ax[k].set_xticks(xs, ["noise-free", "3", "5", "10", "15", "20", "30"]), ax[k].set_xlabel("SNR (validation probe)")
        ax[k].set_ylabel(lab), ax[k].grid(alpha=0.3)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Validation RMSE vs SNR (band = seed range)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "rmse_vs_snr.png", dpi=110)
    plt.close(fig)
    # error by ATT band
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    w = 0.8 / len(fams)
    for i, f in enumerate(fams):
        rr = [R[r] for r in FAM[f] if r in R]
        for k, tg in enumerate(("cbf", "att")):
            v = np.array([[x["val"]["groups"][b][tg]["rmse"] for b in ("bandA", "bandB", "bandC")] for x in rr])
            ax[k].bar(np.arange(3) + i * w, v.mean(0), w * 0.92, color=COL[f], label=f,
                      yerr=v.std(0, ddof=1) if len(rr) > 1 else None, capsize=2)
    for k, lab in enumerate(("CBF RMSE", "ATT RMSE (s)")):
        ax[k].set_xticks(np.arange(3) + 0.4 - w / 2, ["A (< 1.525 s)", "B", "C (> 2.525 s)"]), ax[k].set_ylabel(lab), ax[k].grid(alpha=0.3, axis="y")
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Validation RMSE by true-ATT band (error bar = seed SD)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "rmse_by_att_band.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
