"""S2 decisions (PREREG Amendment 2) from results/kim_compare/health/*.json -> results/kim_compare/S2_SCREENING.md + s2_decisions.json.

C1b: lite2d_3 x3 with vs without the sigma floor. C2 / C3 (and the combination, if present): KIRA-NB seed 1234 screening runs vs
lite2d_nb_3 (seed 1234). Per-SNR (val_snr) and per-ATT-band val RMSE reported for every candidate (Amendment 1 D).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import json  # noqa: E402

import numpy as np  # noqa: E402

WT = Path(__file__).resolve().parents[2]
H = WT / "results" / "kim_compare" / "health"
SNRS = ["noise_free", "3", "5", "10", "15", "20", "30"]
BASE = "lite2d_nb_3"
LIM = dict(cbf=4.970868354215897 * 1.01, att=0.17905980785908251 * 1.01)
CAND = {"C2": dict(run="kira_nb_c2_s1", metric=("val_shift", "all", "cbf"), base=40.91798391705044, thr=2 * 0.1151,
                   label="val_shift CBF RMSE"),
        "C3": dict(run="kira_nb_c3_s1", metric=("val_snr/3", "all", "cbf"), base=9.419524146052964, thr=2 * 0.0049,
                   label="val_snr SNR 3 CBF RMSE")}


def J(r):
    p = H / f"{r}.json"
    return json.loads(p.read_text()) if p.exists() else None


def get(x, path):
    s, grp, tg = path
    if s.startswith("val_snr/"):
        return x["val_snr"][s.split("/")[1]]["groups"][grp][tg]["rmse"]
    return x[s]["groups"][grp][tg]["rmse"]


def c1b():
    rows, ok = [], dict(i=True, ii=True, iii=True)
    ch = {}
    for r in ("lite2d_3", "lite2d_3_s2", "lite2d_3_s3"):
        a, b = J(r), J(f"{r}__c1b")
        sd = b["val_snr"]["noise_free"]["groups"]["all"]["att"]["sd_ratio"]
        rec = b["physics"]["physics_recovery"]["max_abs_rel_err"]
        ok["i"] &= bool(sd >= 0.5)
        ok["ii"] &= bool(rec < 0.02)
        rows.append(dict(run=r, nf_att_sd_ratio=[sd, a["val_snr"]["noise_free"]["groups"]["all"]["att"]["sd_ratio"]],
                         recovery=[rec, a["physics"]["physics_recovery"]["max_abs_rel_err"]],
                         nf_cbf=[b["val_snr"]["noise_free"]["groups"]["all"]["cbf"]["rmse"], a["val_snr"]["noise_free"]["groups"]["all"]["cbf"]["rmse"]],
                         nf_att=[b["val_snr"]["noise_free"]["groups"]["all"]["att"]["rmse"], a["val_snr"]["noise_free"]["groups"]["all"]["att"]["rmse"]]))
    for lvl in ["val"] + SNRS[1:]:
        for tg in ("cbf", "att"):
            path = ("val", "all", tg) if lvl == "val" else (f"val_snr/{lvl}", "all", tg)
            off = np.mean([get(J(r), path) for r in ("lite2d_3", "lite2d_3_s2", "lite2d_3_s3")])
            on = np.mean([get(J(f"{r}__c1b"), path) for r in ("lite2d_3", "lite2d_3_s2", "lite2d_3_s3")])
            ch[f"{lvl}|{tg}"] = [float(off), float(on), float(on / off - 1)]
            ok["iii"] &= bool(on / off - 1 <= 0.01)
    e = J("lite2d_3_e20__c1b")
    return dict(kept=all(ok.values()), conditions=ok, seeds=rows, rmse_change=ch,
                e20=dict(nf_att_sd_ratio=e["val_snr"]["noise_free"]["groups"]["all"]["att"]["sd_ratio"],
                         recovery=e["physics"]["physics_recovery"]["max_abs_rel_err"],
                         nf_cbf=e["val_snr"]["noise_free"]["groups"]["all"]["cbf"]["rmse"],
                         nf_att=e["val_snr"]["noise_free"]["groups"]["all"]["att"]["rmse"]) if e else None)


def screen(name, c):
    x = J(c["run"])
    if x is None:
        return None
    v = get(x, c["metric"])
    imp = c["base"] - v
    vc, va = x["val"]["groups"]["all"]["cbf"]["rmse"], x["val"]["groups"]["all"]["att"]["rmse"]
    keep = imp > c["thr"] and vc <= LIM["cbf"] and va <= LIM["att"]
    return dict(run=c["run"], targeted=c["label"], value=v, baseline=c["base"], improvement=imp, threshold=c["thr"],
                val_cbf=vc, val_att=va, val_cbf_limit=LIM["cbf"], val_att_limit=LIM["att"], kept=bool(keep))


def per_snr_band(runs):
    L = ["| Run | " + " | ".join(f"SNR {s} CBF" for s in SNRS) + " | " + " | ".join(f"SNR {s} ATT" for s in SNRS) + " |",
         "|---|" + "---|" * (2 * len(SNRS))]
    for r in runs:
        x = J(r)
        if x is None:
            continue
        L.append(f"| {r} | " + " | ".join(f"{x['val_snr'][s]['groups']['all']['cbf']['rmse']:.3f}" for s in SNRS) + " | " +
                 " | ".join(f"{x['val_snr'][s]['groups']['all']['att']['rmse']:.4f}" for s in SNRS) + " |")
    L += ["", "| Run | val CBF | val ATT | band A CBF / ATT | band B CBF / ATT | band C CBF / ATT | val_shift CBF / ATT | val_ood CBF / ATT |",
          "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        x = J(r)
        if x is None:
            continue
        g = x["val"]["groups"]
        L.append(f"| {r} | {g['all']['cbf']['rmse']:.3f} | {g['all']['att']['rmse']:.4f} | " +
                 " | ".join(f"{g[b]['cbf']['rmse']:.3f} / {g[b]['att']['rmse']:.4f}" for b in ("bandA", "bandB", "bandC")) +
                 f" | {x['val_shift']['groups']['all']['cbf']['rmse']:.2f} / {x['val_shift']['groups']['all']['att']['rmse']:.3f}"
                 f" | {x['val_ood']['groups']['all']['cbf']['rmse']:.2f} / {x['val_ood']['groups']['all']['att']['rmse']:.3f} |")
    return L


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = dict(C1b=c1b(), **{k: screen(k, c) for k, c in CAND.items()})
    comb = J("kira_nb_c23_s1")
    if comb is not None:
        best = None
        kept = [k for k in ("C2", "C3") if res[k] and res[k]["kept"]]
        cr = {}
        for k in kept:
            cr[k] = get(comb, CAND[k]["metric"])
        vc, va = comb["val"]["groups"]["all"]["cbf"]["rmse"], comb["val"]["groups"]["all"]["att"]["rmse"]
        # not worse than the best single kept candidate: on each kept candidate's targeted metric and val RMSEs (+1 % tolerance)
        best = min(kept, key=lambda k: res[k]["val_cbf"] / LIM["cbf"] + res[k]["val_att"] / LIM["att"])
        ok = all(cr[k] <= res[k]["value"] * 1.01 for k in kept) and vc <= res[best]["val_cbf"] * 1.01 and va <= res[best]["val_att"] * 1.01
        res["combination"] = dict(run="kira_nb_c23_s1", targeted=cr, val_cbf=vc, val_att=va, best_single=best, used=bool(ok))
    (WT / "results" / "kim_compare" / "s2_decisions.json").write_text(json.dumps(res, indent=1))
    c = res["C1b"]
    L = ["# S2 screening (validation only; PREREG Amendment 2)", "",
         f"## C1b sigma floor (KIRA-σ, inference only): **{'KEPT' if c['kept'] else 'not kept'}**", "",
         "| Seed | noise-free ATT SD ratio on / off | physics recovery max |rel err| on / off | noise-free CBF RMSE on / off | noise-free ATT RMSE on / off |",
         "|---|---|---|---|---|"]
    for s in c["seeds"]:
        L.append(f"| {s['run']} | {s['nf_att_sd_ratio'][0]:.3f} / {s['nf_att_sd_ratio'][1]:.3f} | {s['recovery'][0] * 100:.2f} % / {s['recovery'][1] * 100:.2f} % | "
                 f"{s['nf_cbf'][0]:.3f} / {s['nf_cbf'][1]:.3f} | {s['nf_att'][0]:.4f} / {s['nf_att'][1]:.4f} |")
    if c["e20"]:
        e = c["e20"]
        L.append(f"| lite2d_3_e20 (reported) | {e['nf_att_sd_ratio']:.3f} | {e['recovery'] * 100:.2f} % | {e['nf_cbf']:.3f} | {e['nf_att']:.4f} |")
    L += ["", "3-seed mean RMSE off → on (rule iii: each ≤ +1 %): " + "; ".join(f"{k} {v[0]:.4g} → {v[1]:.4g} ({v[2] * 100:+.2f} %)"
                                                                              for k, v in c["rmse_change"].items()),
          "", f"Conditions: (i) {c['conditions']['i']}, (ii) {c['conditions']['ii']}, (iii) {c['conditions']['iii']}.", ""]
    for k in ("C2", "C3"):
        r = res[k]
        if r is None:
            L += [f"## {k}: not yet evaluated", ""]
            continue
        L += [f"## {k} ({r['run']}): **{'KEPT' if r['kept'] else 'not kept'}**", "",
              f"Targeted {r['targeted']}: {r['value']:.4f} vs baseline {r['baseline']:.4f} (improvement {r['improvement']:+.4f}; needed > {r['threshold']:.4f}). "
              f"Guard: val CBF RMSE {r['val_cbf']:.4f} (≤ {r['val_cbf_limit']:.4f}), val ATT RMSE {r['val_att']:.5f} (≤ {r['val_att_limit']:.5f}).", ""]
    if "combination" in res:
        cb = res["combination"]
        L += [f"## Combination ({cb['run']}): **{'used' if cb['used'] else 'not used; best single = ' + cb['best_single']}**", "",
              f"Targeted metrics {json.dumps({k: round(v, 4) for k, v in cb['targeted'].items()})}; val CBF {cb['val_cbf']:.4f}, val ATT {cb['val_att']:.5f}.", ""]
    L += ["## Per-SNR and per-band validation RMSE (Amendment 1 D)", ""] + per_snr_band([BASE, "kira_nb_c2_s1", "kira_nb_c3_s1", "kira_nb_c23_s1"])
    (WT / "results" / "kim_compare" / "S2_SCREENING.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
