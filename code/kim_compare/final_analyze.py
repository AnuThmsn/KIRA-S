"""S3 analysis of the single final test (PREREG §4, Amendments 1-4). Reads results/kim_compare/final/<run>/*.npz and
results/kim_compare/final_runs.json (frozen family -> runs map, written at the freeze). Writes results/kim_compare/final_analysis.json
and FINAL_TABLES.md.

Primary Holm family: kira_families (final_runs.json; Amendment 6: KIRA-NB only -> 2 tests) vs the primary comparator × {CBF, ATT} RMSE on final_main (stratum 'all').
Statistic: 3-seed mean difference, shared patch bootstrap (2,000, seed 0, mean over seeds inside each resample); two-sided
p = min(1, 2·min(#(Δ*≥0)+1, #(Δ*≤0)+1)/(B+1)); Holm step-down. Verdict: better / worse / equivalent (±5 % of the comparator's
RMSE) / inconclusive. Claim "improves on H-CNN" only if better and Holm p < 0.05.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

import metrics as MX  # noqa: E402

ROOT = envguard.KIRA_ROOT
WT = Path(__file__).resolve().parents[2]
RES = WT / "results" / "kim_compare"
FIN = Path(os.environ["KIM_FINAL_DIR"]) if os.environ.get("KIM_FINAL_DIR") else RES / "final"   # override: dry-run tests only
OUT = FIN if os.environ.get("KIM_FINAL_DIR") else RES
TG = ("cbf", "att")
LEVELS = ["noise_free", "10", "20", "30", "40", "50"]
B = 2000


def load(run, name):
    z = np.load(FIN / run / f"{name}.npz")
    return dict(stats=z["stats"], strata=[str(s) for s in z["strata"]], snr=z["snr"],
                calib={k[6:]: z[k] for k in z.files if k.startswith("calib_")})


def met(s):
    """summed suff [..., 9] -> dict of arrays incl. slope / intercept / sd_ratio."""
    m = MX.from_suff(s)
    n = s[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        mp, mt = s[..., 4] / n, s[..., 5] / n
        vp, vt = s[..., 6] / n - mp ** 2, s[..., 7] / n - mt ** 2
        cov = s[..., 8] / n - mp * mt
        m["slope"] = cov / vt
        m["intercept"] = mp - m["slope"] * mt
        m["sd_ratio"] = np.sqrt(np.clip(vp, 0, None) / vt)
    return m


def boot(A, Bs, ti, si, sel=None, idx=None, key="rmse"):
    """A, Bs: lists of stats arrays [2, P, S, 9] (same patch order). -> point diff, CI, p, per-model means / SDs."""
    a = [x[ti, :, si] for x in A]
    b = [x[ti, :, si] for x in Bs]
    if sel is not None:
        a, b = [x[sel] for x in a], [x[sel] for x in b]
    P = a[0].shape[0]
    if idx is None or idx.shape[1] != P:
        idx = MX.boot_idx(P, B, 0)
    f = np.abs if key == "bias" else (lambda v: v)
    va = np.array([f(met(x.sum(0))[key]) for x in a], float)
    vb = np.array([f(met(x.sum(0))[key]) for x in b], float)
    da = np.mean([f(met(x[idx].sum(1))[key]) for x in a], 0)
    db = np.mean([f(met(x[idx].sum(1))[key]) for x in b], 0)
    d = (da - db)[np.isfinite(da - db)]
    pt = float(va.mean() - vb.mean())
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d >= 0).sum() + 1, (d <= 0).sum() + 1) / (len(d) + 1))
    sd = lambda v: float(v.std(ddof=1)) if len(v) > 1 else 0.0  # noqa: E731
    return dict(a=[float(va.mean()), sd(va)], a_per_seed=va.tolist(), b=[float(vb.mean()), sd(vb)], b_per_seed=vb.tolist(),
                diff=[pt, float(lo), float(hi)], p=float(p))


def verdict(diff, ref):
    pt, lo, hi = diff
    if hi < 0:
        return "better"
    if lo > 0:
        return "worse"
    if lo >= -0.05 * ref and hi <= 0.05 * ref:
        return "equivalent"
    return "inconclusive"


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj.tolist()


def epoch_minutes(run):
    rows = [ln for ln in (ROOT / "logs" / f"{run}.log").read_text(encoding="utf-8", errors="replace").splitlines() if " EPOCH epoch=" in ln]
    t = {}
    for ln in rows:
        e = int(re.search(r"epoch=(\d+)", ln).group(1))
        t[e] = float(re.search(r" time_s=([0-9.]+)", ln).group(1))
    v = list(t.values())
    return dict(epochs=len(v), min_per_epoch=sum(v) / len(v) / 60 if v else float("nan"), total_min=sum(v) / 60)


def main():
    FR = json.loads((OUT / "final_runs.json").read_text(encoding="utf-8"))
    FR["families"] = {k: v for k, v in FR["families"].items() if k not in FR.get("appendix_only", [])}  # Amendment 5: never analysed
    fam = FR["families"]                  # name -> list of runs
    prim = FR["primary_comparator"]       # family name of the Kim comparator
    pairs = [(k, prim) for k in FR["kira_families"]]
    S = {f: {nm: [load(r, nm) for r in runs] for nm in ["final_main", "final_shift", "final_ood"] + [f"final_snr_{lv}" for lv in LEVELS]}
         for f, runs in fam.items()}
    pvu = f"{FR['pvu_family']}-pvU" if FR.get("pvu_family") else None   # "KIRA-NB-pvU" when pvu_family is KIRA-NB (Amendment 7: the primary model)
    if pvu:
        S[pvu] = {"final_main": [load(r, "final_main_pvu") for r in fam[FR["pvu_family"]]]}
    st = lambda f, nm: [x["stats"] for x in S[f][nm]]  # noqa: E731
    strata = S[prim]["final_main"][0]["strata"]
    si_all = strata.index("all")
    idx = MX.boot_idx(S[prim]["final_main"][0]["stats"].shape[1], B, 0)
    out = dict(final_runs=FR, primary={}, secondary={}, per_snr={}, strata={}, shift_ood={}, table1={}, calibration={})
    # primary family + Holm
    tests, keys = [], []
    for a, b in pairs:
        for ti, tg in enumerate(TG):
            r = boot(st(a, "final_main"), st(b, "final_main"), ti, si_all, idx=idx)
            r["verdict"] = verdict(r["diff"], r["b"][0])
            tests.append(r)
            keys.append(f"{a} vs {b} | {tg.upper()}")
    adj = holm([t["p"] for t in tests])
    for k, t, h in zip(keys, tests, adj):
        t["p_holm"] = h
        t["claim_improves"] = bool(t["verdict"] == "better" and h < 0.05)
        out["primary"][k] = t
    # secondary comparisons (not in the Holm family)
    sec = ([(x, prim) for x in FR.get("secondary_families", [])] + [(a, x) for a in FR["kira_families"] for x in FR.get("other_comparators", [])]
           + [(x, prim) for x in FR.get("sensitivity_families", [])])
    if pvu:
        sec.append((pvu, prim))
    for a, b in sec:
        for ti, tg in enumerate(TG):
            r = boot(st(a, "final_main"), st(b, "final_main"), ti, si_all, idx=idx)
            r["verdict"] = verdict(r["diff"], r["b"][0])
            out["secondary"][f"{a} vs {b} | {tg.upper()}"] = r
    # per SNR (final_main SNR levels; final_snr levels), strata, shift / ood
    for a, b in pairs:
        A, Bb = st(a, "final_main"), st(b, "final_main")
        snr = S[prim]["final_main"][0]["snr"]
        for lv in sorted(set(snr.tolist())):
            sel = snr == lv
            for ti, tg in enumerate(TG):
                r = boot(A, Bb, ti, si_all, sel=sel)
                r["verdict"] = verdict(r["diff"], r["b"][0])
                out["per_snr"][f"{a} vs {b} | final_main SNR {lv:g} | {tg.upper()}"] = r
        for lv in LEVELS:
            for ti, tg in enumerate(TG):
                r = boot(st(a, f"final_snr_{lv}"), st(b, f"final_snr_{lv}"), ti, si_all)
                r["verdict"] = verdict(r["diff"], r["b"][0])
                out["per_snr"][f"{a} vs {b} | final_snr {lv} | {tg.upper()}"] = r
        for sn in ("gm", "wm", "edge", "interior", "bandA", "bandB", "bandC", "les_stenosis", "les_infarct", "les_hyper",
                   "les_independent", "les_none"):
            for ti, tg in enumerate(TG):
                r = boot(A, Bb, ti, strata.index(sn), idx=idx)
                r["verdict"] = verdict(r["diff"], r["b"][0])
                out["strata"][f"{a} vs {b} | {sn} | {tg.upper()}"] = r
        for nm in ("final_shift", "final_ood"):
            for ti, tg in enumerate(TG):
                r = boot(st(a, nm), st(b, nm), ti, si_all)
                r["verdict"] = verdict(r["diff"], r["b"][0])
                out["shift_ood"][f"{a} vs {b} | {nm} | {tg.upper()}"] = r
    # Table 1 + degradation ratios + secondary metrics per family
    timing = json.loads((RES / "final" / "timing.json").read_text()) if (RES / "final" / "timing.json").exists() else {}
    for f in [x for x in S if "final_shift" in S[x]]:
        row = {}
        for nm in ("final_main", "final_shift", "final_ood"):
            for ti, tg in enumerate(TG):
                ms = [met(x["stats"][ti, :, si_all].sum(0)) for x in S[f][nm]]
                row[f"{nm}|{tg}"] = {k: [float(np.mean([m[k] for m in ms])), float(np.std([m[k] for m in ms], ddof=1)) if len(ms) > 1 else 0.0]
                                     for k in ("rmse", "mae", "ccc", "bias", "slope", "intercept", "sd_ratio")}
        for tg in TG:
            for nm in ("final_shift", "final_ood"):
                row[f"degradation|{nm}|{tg}"] = float(np.mean([met(a["stats"][TG.index(tg), :, si_all].sum(0))["rmse"] /
                                                                met(m["stats"][TG.index(tg), :, si_all].sum(0))["rmse"]
                                                                for a, m in zip(S[f][nm], S[f]["final_main"])]))
        tr = [epoch_minutes(r) for r in fam[f]]
        row["train"] = dict(epochs=[t["epochs"] for t in tr], min_per_epoch=float(np.mean([t["min_per_epoch"] for t in tr])),
                            total_min=[t["total_min"] for t in tr])
        row["timing"] = timing.get(f)
        pr = [v["params"] for k, v in timing.get("per_run", {}).items() if k.startswith(f + "|")]
        row["params"] = pr[0] if pr else None
        cal = [x["calib"] for x in S[f]["final_main"]]
        if cal and cal[0]:
            row["calibration"] = {tg: dict(cov68=float(np.mean([c[tg][1] / c[tg][0] for c in cal])),
                                           cov95=float(np.mean([c[tg][2] / c[tg][0] for c in cal])),
                                           z_sd=float(np.mean([np.sqrt(c[tg][4] / c[tg][0] - (c[tg][3] / c[tg][0]) ** 2) for c in cal])))
                                  for tg in TG}
        out["table1"][f] = row
    (OUT / "final_analysis.json").write_text(json.dumps(out, indent=1))
    tables(out, FR)


def tables(out, FR):
    L = ["# Final test (single evaluation of the frozen final models)", "",
         f"Families: " + "; ".join(f"{k} = {', '.join(v)}" for k, v in FR["families"].items()) + f". Primary comparator: {FR['primary_comparator']}.",
         *(FR.get("wording") or ["KIRA-NB and Kim see the same ASL data; KIRA additionally uses tissue-fraction maps."]),
         ("KIRA-σ additionally uses σ̂ estimated from the same data. " if "KIRA-σ" in FR["kira_families"] else "")
         + "Fixed, equal training budget (20 epochs, 89,920 slabs, early stopping allowed after 56,250).", ""]
    if FR.get("set_aside"):
        L += ["Set aside (not compared, not claimed): " + ", ".join(FR["set_aside"]) + " (PREREG Amendment 6).", ""]
    if FR.get("labels"):
        L += ["Labels: " + "; ".join(f"{k} = {v}" for k, v in FR["labels"].items()) + ".", ""]
    if FR.get("final_shift_label"):
        L += [f"final_shift: {FR['final_shift_label']}.", ""]
    L += ["## Table 1. final_main (300 patches), 3-seed mean ± SD", "",
          "| Model | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE (s) | ATT MAE | ATT CCC | ATT bias | params | train min/epoch | ms/volume fp32 / AMP | uncertainty |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    pm = lambda v, d=3: f"{v[0]:.{d}f} ± {v[1]:.{d}f}"  # noqa: E731
    for f, r in out["table1"].items():
        c, a = r["final_main|cbf"], r["final_main|att"]
        L.append(f"| {f} | {pm(c['rmse'])} | {pm(c['mae'])} | {pm(c['ccc'], 4)} | {pm(c['bias'], 2)} | {pm(a['rmse'], 4)} | {pm(a['mae'], 4)} | "
                 f"{pm(a['ccc'], 4)} | {pm(a['bias'], 3)} | {r.get('params') or '—'} | {r['train']['min_per_epoch']:.2f} | "
                 f"{(str(round(r['timing']['fp32']['s_per_volume'] * 1e3, 1)) + ' / ' + str(round(r['timing']['amp']['s_per_volume'] * 1e3, 1))) if r.get('timing') else '—'} | "
                 f"{'yes' if 'calibration' in r else 'no'} |")
    L += ["", f"## Table 2. Verdicts (primary family of {len(out['primary'])}, Holm-corrected)", "",
          "| Comparison | Target | Δ RMSE [95 % CI] | p (raw) | p (Holm) | Verdict | 'Improves on H-CNN' allowed |", "|---|---|---|---|---|---|---|"]
    for k, t in out["primary"].items():
        cmp_, tg = k.split(" | ")
        d = 3 if tg == "CBF" else 4
        L.append(f"| {cmp_} | {tg} | {t['diff'][0]:+.{d}f} [{t['diff'][1]:+.{d}f}, {t['diff'][2]:+.{d}f}] | {t['p']:.4f} | {t['p_holm']:.4f} | "
                 f"{t['verdict']} | {'yes' if t['claim_improves'] else 'no'} |")
    if out["secondary"]:
        L += ["", "Secondary comparisons (not in the Holm family):", "", "| Comparison | Target | Δ RMSE [95 % CI] | p (raw) | Verdict |", "|---|---|---|---|---|"]
        for k, t in out["secondary"].items():
            cmp_, tg = k.split(" | ")
            d = 3 if tg == "CBF" else 4
            L.append(f"| {cmp_} | {tg} | {t['diff'][0]:+.{d}f} [{t['diff'][1]:+.{d}f}, {t['diff'][2]:+.{d}f}] | {t['p']:.4f} | {t['verdict']} |")
    for title, blk in (("Table 3a. Per SNR", "per_snr"), ("Table 3b. Strata (final_main)", "strata"), ("Table 3c. final_shift / final_ood", "shift_ood")):
        L += ["", f"## {title}", "", "| Comparison | Row | Target | KIRA | Kim | Δ [95 % CI] | Verdict |", "|---|---|---|---|---|---|---|"]
        for k, t in out[blk].items():
            cmp_, row, tg = k.split(" | ")
            d = 3 if tg == "CBF" else 4
            L.append(f"| {cmp_} | {row} | {tg} | {t['a'][0]:.{d}f} | {t['b'][0]:.{d}f} | {t['diff'][0]:+.{d}f} [{t['diff'][1]:+.{d}f}, {t['diff'][2]:+.{d}f}] | {t['verdict']} |")
    L += ["", "## Degradation ratios (RMSE_set / RMSE_final_main, family mean) and secondary metrics", "",
          "| Model | shift CBF | shift ATT | ood CBF | ood ATT | CBF slope / SD ratio | ATT slope / SD ratio | calibration CBF cov68/95, z SD | calibration ATT cov68/95, z SD |",
          "|---|---|---|---|---|---|---|---|---|"]
    for f, r in out["table1"].items():
        cal = r.get("calibration")
        ct = (lambda tg: f"{cal[tg]['cov68']:.2f}/{cal[tg]['cov95']:.2f}, {cal[tg]['z_sd']:.2f}") if cal else (lambda tg: "—")
        L.append(f"| {f} | {r['degradation|final_shift|cbf']:.2f} | {r['degradation|final_shift|att']:.2f} | {r['degradation|final_ood|cbf']:.2f} | "
                 f"{r['degradation|final_ood|att']:.2f} | {r['final_main|cbf']['slope'][0]:.3f} / {r['final_main|cbf']['sd_ratio'][0]:.3f} | "
                 f"{r['final_main|att']['slope'][0]:.3f} / {r['final_main|att']['sd_ratio'][0]:.3f} | {ct('cbf')} | {ct('att')} |")
    (OUT / "FINAL_TABLES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
