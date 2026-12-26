"""PREREG Amendment 7 decisions (validation only) from results/kim_compare/health/<run>.json (per-patch n and squared-error sums).

python code/kim_compare/s7_decide.py screen            -> simplify/S7_SCREENING.md, simplify/screen.json
python code/kim_compare/s7_decide.py greedy            -> simplify/S7_GREEDY.md, simplify/greedy.json (steps found so far)
python code/kim_compare/s7_decide.py final             -> simplify/S7_FINAL.md, simplify/final.json (KIRA-NB-min vs KIRA-NB, 3 seeds)

Rule (Amendment 7, practical equivalence, TOST-style): ACCEPTED if the 95 % paired patch-bootstrap CI (2,000 resamples,
metrics.boot_idx seed 0, pooled RMSE per resample) of delta val RMSE (candidate - baseline) lies inside +-margin for BOTH CBF and
ATT, even if it excludes 0. margin = max(2 x seed SD, 1 % of the baseline val RMSE). A significant loss inside the margin (CI
lower bound > 0) is reported with its size. Per-SNR (val_snr) and per-ATT-band rows are reported, not deciding.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import json  # noqa: E402

import numpy as np  # noqa: E402

import metrics as MX  # noqa: E402

WT = Path(__file__).resolve().parents[2]
H = WT / "results" / "kim_compare" / "health"
OUT = WT / "results" / "kim_compare" / "simplify"
BASE = "kira_nb_c3_s1"
SEED_SD_RUNS = ["lite2d_nb_3", "lite2d_nb_3_s2", "lite2d_nb_3_s3"]     # only 3-seed 8-epoch val set (PREREG Amendment 7)
ORDER = ["S3", "S1", "S7", "S4", "S2", "S5", "S6", "S8"]
SNRS = ["noise_free", "3", "5", "10", "15", "20", "30"]
TG = ("cbf", "att")


def J(r):
    p = H / f"{r}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pp(x):
    q = x["val"]["per_patch"]
    if "n" not in q[0]:
        raise SystemExit(f"{x['run']}: per-patch n / sse missing (re-run health.py eval with the Amendment 7 health.py)")
    return np.array([[r["n"], r["cbf_sse"], r["att_sse"]] for r in q])


def rmse_boot(P, idx):
    n = P[idx, 0].sum(1)
    return np.stack([np.sqrt(P[idx, 1].sum(1) / n), np.sqrt(P[idx, 2].sum(1) / n)], 1)      # [B, 2]


def margins(runs, base_rmse):
    sd = {t: float(np.std([J(r)["val"]["groups"]["all"][t]["rmse"] for r in runs], ddof=1)) for t in TG}
    return {t: dict(seed_sd=sd[t], two_sd=2 * sd[t], one_pct=0.01 * base_rmse[t], margin=max(2 * sd[t], 0.01 * base_rmse[t])) for t in TG}


def compare(cands, bases, mg, idx):
    """cands / bases: lists of run names (seed means when > 1); paired patch bootstrap of the seed-mean pooled RMSE."""
    A = np.mean([rmse_boot(pp(J(r)), idx) for r in cands], 0)
    Bb = np.mean([rmse_boot(pp(J(r)), idx) for r in bases], 0)
    pa = np.mean([[J(r)["val"]["groups"]["all"][t]["rmse"] for t in TG] for r in cands], 0)
    pb = np.mean([[J(r)["val"]["groups"]["all"][t]["rmse"] for t in TG] for r in bases], 0)
    out = {}
    for i, t in enumerate(TG):
        d = A[:, i] - Bb[:, i]
        lo, hi = np.percentile(d, [2.5, 97.5])
        m = mg[t]["margin"]
        out[t] = dict(cand=float(pa[i]), base=float(pb[i]), diff=float(pa[i] - pb[i]), ci=[float(lo), float(hi)], margin=m,
                      inside=bool(-m <= lo and hi <= m), sig_loss=bool(lo > 0), sig_gain=bool(hi < 0))
    out["accepted"] = bool(out["cbf"]["inside"] and out["att"]["inside"])
    return out


def support(cands, bases):
    rows = {}
    for s in SNRS:
        rows[f"val_snr {s}"] = {t: float(np.mean([J(r)["val_snr"][s]["groups"]["all"][t]["rmse"] for r in cands])
                                     - np.mean([J(r)["val_snr"][s]["groups"]["all"][t]["rmse"] for r in bases])) for t in TG}
    for b in ("bandA", "bandB", "bandC"):
        rows[f"val {b}"] = {t: float(np.mean([J(r)["val"]["groups"][b][t]["rmse"] for r in cands])
                                     - np.mean([J(r)["val"]["groups"][b][t]["rmse"] for r in bases])) for t in TG}
    for s in ("val_shift", "val_ood"):
        rows[s] = {t: float(np.mean([J(r)[s]["groups"]["all"][t]["rmse"] for r in cands])
                            - np.mean([J(r)[s]["groups"]["all"][t]["rmse"] for r in bases])) for t in TG}
    return rows


def fmt(r, t):
    d = 3 if t == "cbf" else 5
    x = r[t]
    note = " (significant loss inside the margin)" if x["sig_loss"] and x["inside"] else (" (significant gain)" if x["sig_gain"] else "")
    return f"{x['cand']:.{d}f} | {x['diff']:+.{d}f} [{x['ci'][0]:+.{d}f}, {x['ci'][1]:+.{d}f}]{note}"


def table(title, res, mg):
    L = [f"## {title}", "", f"Margins: CBF ±{mg['cbf']['margin']:.4f} (2 × seed SD {mg['cbf']['two_sd']:.4f}, 1 % {mg['cbf']['one_pct']:.4f}); "
         f"ATT ±{mg['att']['margin']:.5f} s (2 × seed SD {mg['att']['two_sd']:.5f}, 1 % {mg['att']['one_pct']:.5f}).", "",
         "| Candidate | params | val CBF RMSE | Δ CBF [95 % CI] | val ATT RMSE | Δ ATT [95 % CI] | Decision |", "|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        L.append(f"| {k} | {r.get('params', '—')} | {fmt(r['cmp'], 'cbf')} | {fmt(r['cmp'], 'att')} | {'**ACCEPTED**' if r['cmp']['accepted'] else 'rejected'} |")
    L += ["", "Supporting rows (Δ RMSE vs baseline; not deciding), CBF / ATT:", "",
          "| Candidate | " + " | ".join(next(iter(res.values()))["support"].keys()) + " |", "|---|" + "---|" * len(next(iter(res.values()))["support"])]
    for k, r in res.items():
        L.append(f"| {k} | " + " | ".join(f"{v['cbf']:+.3f} / {v['att']:+.4f}" for v in r["support"].values()) + " |")
    return L


def screen():
    b = J(BASE)
    P = len(b["val"]["per_patch"])
    idx = MX.boot_idx(P, 2000, 0)
    mg = margins(SEED_SD_RUNS, {t: b["val"]["groups"]["all"][t]["rmse"] for t in TG})
    res = {}
    for k in ORDER:
        r = f"nbs_{k}_s1"
        x = J(r)
        if x is None:
            continue
        res[k] = dict(run=r, params=x["params"], cmp=compare([r], [BASE], mg, idx), support=support([r], [BASE]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "screen.json").write_text(json.dumps(dict(baseline=BASE, margins=mg, results=res), indent=1))
    L = ["# Amendment 7 simplification screening (validation only; single seed 1234, 8 epochs, SNR 2–30)", "",
         f"Baseline {BASE} (params {b['params']}): val CBF RMSE {b['val']['groups']['all']['cbf']['rmse']:.4f}, "
         f"ATT {b['val']['groups']['all']['att']['rmse']:.5f} s; {P} val patches."]
    L += [""] + table("Single changes", res, mg)
    L += ["", "Accepted (greedy order): " + (", ".join(k for k in ORDER if k in res and res[k]["cmp"]["accepted"]) or "none")]
    (OUT / "S7_SCREENING.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def greedy():
    """Steps are runs nbs_G{n}_s1 listed in simplify/greedy_plan.json (written as the greedy proceeds); each vs the baseline."""
    sc = json.loads((OUT / "screen.json").read_text())
    acc = [k for k in ORDER if k in sc["results"] and sc["results"][k]["cmp"]["accepted"]]
    plan = json.loads((OUT / "greedy_plan.json").read_text()) if (OUT / "greedy_plan.json").exists() else {"steps": []}
    b = J(BASE)
    idx = MX.boot_idx(len(b["val"]["per_patch"]), 2000, 0)
    mg = sc["margins"]
    res = {}
    for st in plan["steps"]:
        x = J(st["run"])
        if x is None:
            continue
        res[st["run"]] = dict(keys=st["keys"], params=x["params"], cmp=compare([st["run"]], [BASE], mg, idx), support=support([st["run"]], [BASE]))
    (OUT / "greedy.json").write_text(json.dumps(dict(accepted_singles=acc, steps=res), indent=1))
    L = ["# Amendment 7 greedy combination (validation only; each step vs the baseline kira_nb_c3_s1)", "",
         "Accepted single changes in greedy order: " + (", ".join(acc) or "none"), ""]
    if res:
        L += table("Greedy steps", {f"{k} ({'+'.join(v['keys'])})": v for k, v in res.items()}, mg)
    (OUT / "S7_GREEDY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def final():
    full = [f"kira_nb_f20_s{s}" for s in (1, 2, 3)]
    mn = [f"kira_nbmin_f20_s{s}" for s in (1, 2, 3)]
    idx = MX.boot_idx(len(J(full[0])["val"]["per_patch"]), 2000, 0)
    base_rmse = {t: float(np.mean([J(r)["val"]["groups"]["all"][t]["rmse"] for r in full])) for t in TG}
    mg = margins(full, base_rmse)
    res = {"KIRA-NB-min vs KIRA-NB (3 seeds)": dict(params=J(mn[0])["params"], cmp=compare(mn, full, mg, idx), support=support(mn, full))}
    prim = "KIRA-NB-min" if res["KIRA-NB-min vs KIRA-NB (3 seeds)"]["cmp"]["accepted"] else "KIRA-NB"
    (OUT / "final.json").write_text(json.dumps(dict(margins=mg, results=res, primary_model=prim), indent=1))
    L = ["# Amendment 7 item 4: KIRA-NB-min vs KIRA-NB (validation only, 3-seed means, S3 budget)", ""] + table("Decision", res, mg)
    L += ["", f"**Primary model: {prim}**" + (" (KIRA-NB reported as the full model)" if prim == "KIRA-NB-min" else " (KIRA-NB-min is a secondary row)")]
    (OUT / "S7_FINAL.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"screen": screen, "greedy": greedy, "final": final}[sys.argv[1]]()
