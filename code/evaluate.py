"""Testing on simulated data (brief v2, section 10): accumulate per-patch statistics for every method.

Writes results/eval/<set>_stats.npz and results/eval/<set>_extras.json; tables and figures come from
report_tables.py. Metric voxels: brain with GM or WM fraction >= 0.5.
Usage: python evaluate.py [test_main] [test_shift]
"""
import envguard  # noqa: F401  (must be first)

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import config
import diskguard
import eval_sets as es
import methods as MT
import metrics as MX
import physics as ph
from kira_sim import LESION_BITS

import os
OUT = Path(os.environ.get("KIRA_EVAL_OUT", envguard.KIRA_ROOT / "results" / "eval"))
MAX_P = int(os.environ.get("KIRA_EVAL_MAX_PATCHES", "0"))      # dry runs only
SCATTER = ("KIRA-3", "KIRA-6", "NLLS-3", "NLLS-6")
CB = np.linspace(0, 150, 151)
AB = np.linspace(0.3, 3.8, 141)
DIST_BINS = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 3.0])


def strata(db: dict, plds3: list[float]) -> dict[str, torch.Tensor]:
    """Voxel strata (all within the metric mask)."""
    base = db["brain"] & ((db["pv"][:, 0] >= 0.5) | (db["pv"][:, 1] >= 0.5))
    gm = base & (db["pv"][:, 0] >= db["pv"][:, 1])
    wm = base & ~gm
    att = db["att"]
    b1, b2 = ph.PHYS["att_bands"]
    bands = dict(A=att < b1, B=(att >= b1) & (att <= b2), C=att > b2)
    brain = db["brain"]
    out = dict(all=base, gm=gm, wm=wm)
    for k, m in bands.items():
        out[f"band{k}"] = base & m
        out[f"gm_{k}"] = gm & m
        out[f"wm_{k}"] = wm & m
    o = (~brain).float()[:, None]
    near = F.max_pool3d(F.pad(o, (2,) * 6, value=1.0), 5, stride=1)[:, 0] > 0
    out["edge"], out["interior"] = base & near, base & ~near
    Z = att.shape[1]
    q = max(1, round(0.125 * Z))
    outer = torch.zeros_like(base)
    outer[:, :q], outer[:, Z - q:] = True, True
    out["outer"] = base & outer
    les = db["lesion"]
    for name, bit in LESION_BITS.items():
        out[f"les_{name}"] = base & ((les & bit) > 0)
    out["les_none"] = base & (les == 0)
    w1 = min(plds3)
    out["reg3_0"], out["reg3_1"] = base & (att <= w1), base & (att > w1)
    return out


STRATA = None   # filled on first use (ordered list of names)


def lesion_recovery(pred: torch.Tensor, truth: torch.Tensor, les: torch.Tensor, base: torch.Tensor) -> float:
    """(pred lesion - pred ring) / (truth lesion - truth ring); ring = 2-voxel shell around the lesion."""
    les = les & base
    if int(les.sum()) < 3:
        return float("nan")
    dil = F.max_pool3d(les.float()[None, None], 5, stride=1, padding=2)[0, 0] > 0
    ring = dil & ~les & base
    if int(ring.sum()) < 3:
        return float("nan")
    dt = truth[les].mean() - truth[ring].mean()
    if abs(float(dt)) < 1e-3:
        return float("nan")
    return float((pred[les].mean() - pred[ring].mean()) / dt)


def macs_per_voxel(net: torch.nn.Module, x: dict) -> float:
    """Multiply-accumulates per voxel from conv/linear forward hooks."""
    total = [0]

    def hook(mod, inp, out):
        if isinstance(mod, torch.nn.Conv3d):
            k = mod.kernel_size[0] * mod.kernel_size[1] * mod.kernel_size[2]
            total[0] += out.numel() * (mod.in_channels // mod.groups) * k
        elif isinstance(mod, torch.nn.Linear):
            total[0] += out.numel() * mod.in_features
    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, (torch.nn.Conv3d, torch.nn.Linear))]
    with torch.no_grad():
        net(x)
    for h in hs:
        h.remove()
    return total[0] / x["ybar"][0, 0].numel() / x["ybar"].shape[0]


def cost(m: MT.Method, x: dict) -> dict:
    out = dict(params=sum(p.numel() for p in m.net.parameters()) if m.net is not None else 0)
    if m.net is not None:
        out["macs_per_voxel"] = macs_per_voxel(m.net, x)
    torch.cuda.synchronize()
    for _ in range(3):
        m.predict(x)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        m.predict(x)
    torch.cuda.synchronize()
    out["gpu_s_per_patch"] = (time.time() - t0) / 20
    out["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    if m.net is not None and m.kind != "nlls":
        import copy
        cpu = copy.deepcopy(m.net).cpu().float().eval()
        xc = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in x.items()}
        with torch.no_grad():
            t0 = time.time()
            cpu(xc)
        out["cpu_s_per_patch"] = time.time() - t0
        del cpu
    return out


def run(set_name: str, tag: str | None = None) -> None:
    """Evaluate on `set_name`; tag="ablations" evaluates the ablation runs on it instead."""
    global STRATA
    cfg = config.load()
    OUT.mkdir(parents=True, exist_ok=True)
    meths = MT.ablations() if tag == "ablations" else MT.available()
    out_name = f"{tag}_{set_name}" if tag else set_name
    names = [m.name for m in meths]
    print("methods:", names)
    plds3 = list(ph.PHYS["pld3"])
    man = json.loads((es.set_dir(cfg, set_name) / "manifest.json").read_text())
    P = min(man["n"], MAX_P) if MAX_P else man["n"]
    stats = None
    snr = np.zeros(P)
    cov = {m.name: {} for m in meths if m.kind == "kira"}
    flag_hist = {m.name: np.zeros((2, 200)) for m in meths if m.kind == "kira"}
    recon = {m.name: np.zeros((len(DIST_BINS) - 1, 3)) for m in meths if m.kind == "kira"}
    lesion_cr = {m.name: {k: [] for k in ("infarct", "hyper", "stenosis_cbf", "stenosis_att")} for m in meths}
    sc_c = {n: np.zeros((150, 150)) for n in SCATTER}
    sc_a = {n: np.zeros((3, 140, 140)) for n in SCATTER}
    ba = dict(diff_att=np.zeros((140, 120)), diff_cbf=np.zeros((150, 120)), sums=np.zeros((2, 3)))
    maps, costs = [], {}
    p = 0
    for d in es.iter_chunks(cfg, set_name):
        Bc = d["cbf"].shape[0]
        for b in range(Bc):
            if p >= P:
                break
            db = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}
            S = strata(db, plds3)
            if STRATA is None:
                STRATA = list(S)
                stats = {n: np.zeros((2, P, len(STRATA), MX.NSTAT)) for n in names}
            snr[p] = float(db["snr"])
            base = S["all"]
            dense = None
            preds = {}
            for m in meths:
                x = es.model_inputs(db, m.plds)
                o = m.predict(x)
                preds[m.name] = o
                for ti, tgt in enumerate(("cbf", "att")):
                    for si, sname in enumerate(STRATA):
                        stats[m.name][ti, p, si] = MX.suff(o[tgt].float(), db[tgt], S[sname])
                les = db["lesion"]
                for nm, bit, tgt in (("infarct", 2, "cbf"), ("hyper", 4, "cbf"), ("stenosis_cbf", 1, "cbf"),
                                     ("stenosis_att", 1, "att")):
                    lesion_cr[m.name][nm].append(lesion_recovery(o[tgt].float()[0], db[tgt][0], ((les & bit) > 0)[0], base[0]))
                if m.kind == "kira":
                    if "att_lo" in o:
                        c = cov[m.name]
                        for sname in ("all", "reg3_0", "reg3_1", "bandA", "bandB", "bandC", "gm", "wm"):
                            msk = S[sname]
                            in_a = ((db["att"] >= o["att_lo"]) & (db["att"] <= o["att_hi"]))[msk]
                            in_c = ((db["cbf"] >= o["cbf_lo"]) & (db["cbf"] <= o["cbf_hi"]))[msk]
                            row = np.array([float(msk.sum()), float(in_a.sum()), float(in_c.sum()),
                                            float((o["att_hi"] - o["att_lo"])[msk].sum()),
                                            float((o["cbf_hi"] - o["cbf_lo"])[msk].sum())])
                            c[sname] = c.get(sname, 0) + row
                    pos = ((o["att"] - db["att"]).abs() > 0.2)[base]
                    fl = o["flag"][base]
                    flag_hist[m.name][1] += np.histogram(fl[pos].cpu().numpy(), 200, (0, 1))[0]
                    flag_hist[m.name][0] += np.histogram(fl[~pos].cpu().numpy(), 200, (0, 1))[0]
                    # unseen-PLD reconstruction (M6) on the dense grid, % of M0
                    if dense is None:
                        dense = es.dense_clean(db) / x["m0med"].reshape(-1, 1, 1, 1, 1)
                    wd = torch.tensor(ph.PHYS["dense_plds"], device="cuda")[None]
                    yhat = m.net.resynth(o["o"], x["m0rel"], wd)
                    err2 = (((yhat - dense) * 100) ** 2)[:, :, base[0]].mean(2)[0]          # [12]
                    dist = np.abs(np.array(ph.PHYS["dense_plds"])[:, None] - np.array(m.plds)[None]).min(1)
                    for j, dj in enumerate(dist):
                        k = min(np.searchsorted(DIST_BINS, dj, side="right") - 1, len(DIST_BINS) - 2)
                        recon[m.name][k] += [float(err2[j]), 1.0, dj]
                if m.name in SCATTER:
                    t_c, p_c = db["cbf"][base].cpu().numpy(), o["cbf"].float()[base].cpu().numpy()
                    sc_c[m.name] += np.histogram2d(t_c, p_c, [CB, CB])[0]
                    t_a, p_a = db["att"][base].cpu().numpy(), o["att"].float()[base].cpu().numpy()
                    bd = np.digitize(t_a, ph.PHYS["att_bands"], right=False)
                    for k in range(3):
                        sc_a[m.name][k] += np.histogram2d(t_a[bd == k], p_a[bd == k], [AB, AB])[0]
            if "KIRA-3" in preds and "KIRA-6" in preds:
                for tg, key, rng in (("att", "diff_att", (-1.5, 1.5)), ("cbf", "diff_cbf", (-40, 40))):
                    a3, a6 = preds["KIRA-3"][tg].float()[base], preds["KIRA-6"][tg].float()[base]
                    mean, diff = ((a3 + a6) / 2).cpu().numpy(), (a3 - a6).cpu().numpy()
                    edges = (AB if tg == "att" else CB, np.linspace(*rng, 121))
                    ba[key] += np.histogram2d(mean, diff, edges)[0]
                    ba["sums"][0 if tg == "att" else 1] += [diff.size, diff.sum(), (diff ** 2).sum()]
            if len(maps) < 4 and set_name == "test_main" and not tag and p % 75 == 0:
                z = db["cbf"].shape[1] // 2
                mp = dict(snr=float(db["snr"]), truth_cbf=db["cbf"][0, z].cpu().numpy(), truth_att=db["att"][0, z].cpu().numpy(),
                          brain=db["brain"][0, z].cpu().numpy())
                for n in ("KIRA-3", "KIRA-6", "NLLS-3", "NLLS-6"):
                    if n in preds:
                        mp[f"{n}_cbf"] = preds[n]["cbf"].float()[0, z].cpu().numpy()
                        mp[f"{n}_att"] = preds[n]["att"].float()[0, z].cpu().numpy()
                if "KIRA-3" in preds:
                    mp["KIRA-3_flag"] = preds["KIRA-3"]["flag"][0, z].cpu().numpy()
                    mp["KIRA-3_att_sd"] = preds["KIRA-3"]["att_sd"][0, z].cpu().numpy()
                maps.append(mp)
            if p == 0 and set_name == "test_main" and not tag and not os.environ.get("KIRA_EVAL_NO_COST"):
                for m in meths:
                    costs[m.name] = cost(m, es.model_inputs(db, m.plds))
            p += 1
            del preds
        del d
        print(f"  {set_name}: {p}/{P} patches", flush=True)
        if p >= P:
            break
    diskguard.check("eval write")
    np.savez_compressed(OUT / f"{out_name}_stats.npz", names=np.array(names), strata=np.array(STRATA), snr=snr,
                        **{f"stats_{n}": stats[n] for n in names}, **{f"sc_cbf_{n}": sc_c[n] for n in SCATTER},
                        **{f"sc_att_{n}": sc_a[n] for n in SCATTER}, ba_att=ba["diff_att"], ba_cbf=ba["diff_cbf"],
                        ba_sums=ba["sums"])
    extras = dict(coverage={n: {k: v.tolist() for k, v in c.items()} for n, c in cov.items()},
                  flag_hist={n: h.tolist() for n, h in flag_hist.items()},
                  recon={n: r.tolist() for n, r in recon.items()}, recon_bins=DIST_BINS.tolist(),
                  lesion_cr={n: {k: [float(v) for v in vals] for k, vals in d.items()} for n, d in lesion_cr.items()},
                  costs=costs)
    (OUT / f"{out_name}_extras.json").write_text(json.dumps(extras))
    if maps:
        np.savez_compressed(OUT / f"{set_name}_maps.npz", **{f"{i}_{k}": v for i, mp in enumerate(maps) for k, v in mp.items()})
    print(f"{set_name}: done")


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["test_main", "test_shift"]):
        if s == "ablations":
            run("test_main", tag="ablations")
        else:
            run(s)
