"""Diagnostics on the final KIRA checkpoints (user, 2026-12-15). No retraining.

Per patch and model (kira3_final, kira6_final; same inputs and fp16 autocast as evaluate.py):
  normal    CBF = exp(log CBF)                     (the reported prediction)
  oracle    CBF with M5 (head g) fed the TRUE ATT and the TRUE regime one-hot instead of the predicted ATT / regime
            probabilities (regime defined per model as in training: 0 if ATT <= first PLD, 2 if ATT >= last PLD + tau)
  lognormal CBF = exp(mu_c + sigma_c^2 / 2) - 1    (mu_c, sigma_c^2 = mean / variance of log(CBF + 1))
Writes
  results/diagnostics/<set>_diag_stats.npz : per-patch sufficient statistics (CBF normal / oracle / lognormal, ATT),
      relative-error sums and error-correlation moments, per stratum
  data/maps/<set>/maps_XXX.npz (test_main only; 10 patches per file): per-voxel truth, predictions and variances.

Usage: python diag_eval.py val|test_main [--no-maps]
"""
import envguard  # noqa: F401  (must be first)

import json
import sys

import numpy as np
import torch

import config
import eval_sets as es
import evaluate as EV
import losses as L
import methods as MT
import metrics as MX
import physics as ph
from envguard import KIRA_ROOT

OUT = KIRA_ROOT / "results" / "diagnostics"
MAPS = KIRA_ROOT / "data" / "maps"
RUNS = [("KIRA-3", "kira3_final.yaml", "kira3_final/best.pt"), ("KIRA-6", "kira6_final.yaml", "kira6_final/best.pt")]
STRATA = ("all", "gm", "wm", "bandA", "bandB", "bandC")
VARIANTS = ("cbf_normal", "cbf_oracle", "cbf_lognormal", "att")
REL_CBF_MIN = 5.0          # per-voxel relative CBF error only where true CBF >= 5 mL/100 g/min
# relative-error sums per (patch, stratum): n_all, sum|ec|, sum tc, sum|ea|, sum ta, sum|ea|/ta,
#   n_rel, sum|ec|/tc, then error-correlation moments over the n_rel voxels: sum x, sum y, sum xx, sum yy, sum xy
#   with x = (pc - tc) / tc (relative CBF error), y = pa - ta (ATT error, s)
NREL = 13


def true_regime_onehot(att: torch.Tensor, plds: list[float]) -> torch.Tensor:
    reg = torch.ones_like(att, dtype=torch.long)
    reg = torch.where(att <= min(plds), 0, reg)
    reg = torch.where(att >= max(plds) + ph.TAU, 2, reg)
    return torch.nn.functional.one_hot(reg, 3).permute(0, 4, 1, 2, 3).float()


def rel_sums(pc, tc, pa, ta, m) -> np.ndarray:
    pc, tc, pa, ta = (v[m].double() for v in (pc, tc, pa, ta))
    ec, ea = pc - tc, pa - ta
    r = tc >= REL_CBF_MIN
    x, y = ec[r] / tc[r], ea[r]
    vals = [float(m.sum()), ec.abs().sum(), tc.sum(), ea.abs().sum(), ta.sum(), (ea.abs() / ta).sum(),
            float(r.sum()), x.abs().sum(), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()]
    return np.array([float(v) for v in vals])


def main() -> None:
    set_name = sys.argv[1]
    save_maps = set_name == "test_main" and "--no-maps" not in sys.argv
    cfg = config.load()
    OUT.mkdir(parents=True, exist_ok=True)
    meths = [MT._kira(*r) for r in RUNS]
    man = json.loads((es.set_dir(cfg, set_name) / "manifest.json").read_text())
    P = man["n"]
    plds3 = list(ph.PHYS["pld3"])
    st = {m.name: np.zeros((len(VARIANTS), P, len(STRATA), MX.NSTAT)) for m in meths}
    rel = {m.name: np.zeros((P, len(STRATA), NREL)) for m in meths}
    snr = np.zeros(P)
    mdir = MAPS / set_name
    if save_maps:
        mdir.mkdir(parents=True, exist_ok=True)
    p = 0
    check = {}
    for ci, d in enumerate(es.iter_chunks(cfg, set_name)):
        Bc = d["cbf"].shape[0]
        buf = {}
        for b in range(Bc):
            db = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}
            S = EV.strata(db, plds3)
            snr[p] = float(db["snr"])
            rec = dict(cbf_true=db["cbf"][0].float(), att_true=db["att"][0].float(), brain=db["brain"][0],
                       metric=S["all"][0], pv=db["pv"][0].half(), lesion=db["lesion"][0].to(torch.uint8))
            for m in meths:
                x = es.model_inputs(db, m.plds)
                out = m.predict(x)
                o = out["o"]
                mu, var = L.log1p_cbf_moments(o)                       # log(CBF + 1): mean, variance (delta method)
                cbf_ln = torch.exp(mu + 0.5 * var) - 1.0
                orc = dict(att=db["att"].float(), pi=true_regime_onehot(db["att"], m.plds))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    oo = m.net(x, oracle=orc)
                preds = dict(cbf_normal=out["cbf"].float(), cbf_oracle=oo["cbf"].float(), cbf_lognormal=cbf_ln.float(),
                             att=out["att"].float())
                for vi, v in enumerate(VARIANTS):
                    tgt = db["att"] if v == "att" else db["cbf"]
                    for si, s in enumerate(STRATA):
                        st[m.name][vi, p, si] = MX.suff(preds[v], tgt, S[s])
                for si, s in enumerate(STRATA):
                    rel[m.name][p, si] = rel_sums(preds["cbf_normal"], db["cbf"], preds["att"], db["att"], S[s])
                k = m.name.replace("-", "")
                rec.update({f"{k}_cbf": preds["cbf_normal"][0], f"{k}_cbf_oracle": preds["cbf_oracle"][0],
                            f"{k}_cbf_lognormal": preds["cbf_lognormal"][0], f"{k}_att": preds["att"][0],
                            f"{k}_att_var": o["att_var"][0].float(), f"{k}_var_log_cbf": o["var_log_cbf"][0].float(),
                            f"{k}_l1p_mu": mu[0].float(), f"{k}_l1p_var": var[0].float(),
                            f"{k}_flag": o["flag"][0].half(), f"{k}_pi": o["pi"][0].half()})
            if save_maps:
                for kk, v in rec.items():
                    buf.setdefault(kk, []).append(v.cpu().numpy())
            p += 1
        if save_maps:
            arr = {kk: np.stack(v) for kk, v in buf.items()}
            arr["snr"] = snr[p - Bc:p]
            arr["patch_index"] = np.arange(p - Bc, p)
            np.savez_compressed(mdir / f"maps_{ci:03d}.npz", **arr)
        print(f"{set_name}: {p}/{P} patches", flush=True)
        del d
    # consistency with the main evaluation (same predictions => identical sufficient statistics)
    ref = KIRA_ROOT / "results" / "eval" / f"{set_name}_stats.npz"
    if ref.exists():
        z = np.load(ref)
        rs = [str(s) for s in z["strata"]]
        for m in meths:
            a = z[f"stats_{m.name}"][:, :, [rs.index(s) for s in STRATA]]
            mine = np.stack([st[m.name][0], st[m.name][3]])
            check[m.name] = float(np.abs(a - mine).max() / max(np.abs(a).max(), 1e-12))
        print("relative max diff vs results/eval stats:", check)
    np.savez_compressed(OUT / f"{set_name}_diag_stats.npz", names=np.array([m.name for m in meths]),
                        variants=np.array(VARIANTS), strata=np.array(STRATA), snr=snr,
                        **{f"st_{n}": v for n, v in st.items()}, **{f"rel_{n}": v for n, v in rel.items()},
                        check=json.dumps(check), rel_cbf_min=REL_CBF_MIN)
    if save_maps:
        (mdir / "README.txt").write_text(
            "Per-voxel maps for test_main (kira3_final = KIRA3_*, kira6_final = KIRA6_*), 10 patches per file, "
            "arrays [10, 24, 64, 64] (pv [10, 3, ...], pi [10, 3, ...]).\n"
            "cbf_true, att_true: ground truth. brain, metric (GM or WM >= 0.5 within brain; the evaluation mask), pv, lesion.\n"
            "<model>_cbf: reported CBF; _cbf_oracle: M5 fed true ATT + true regime; _cbf_lognormal: exp(mu + var/2) - 1;\n"
            "_att, _att_var: ATT mean and variance (mixture); _var_log_cbf: variance of log CBF; _l1p_mu, _l1p_var: mean "
            "and variance of log(CBF + 1); _flag: P(regime 0 or 2); _pi: regime probabilities.\n"
            "snr: per patch; patch_index: position in test_main (0-299).\n", encoding="utf-8")
    print("written", OUT / f"{set_name}_diag_stats.npz")


if __name__ == "__main__":
    main()
