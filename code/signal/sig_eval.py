"""Evaluate the signal models (KIRA-S3/6, MLP-3/6), NLLS-3/6 and the spatial KIRA-3/6 (final checkpoints).

Sets: test_signal (500k), test_snr_signal (100k x 6 levels), test_voxels (every brain voxel of the frozen test_main,
dM/M0 = ybar / voxel M0, sigma_hat from its averages), test_snr_slab (30 patches x 6 levels). Spatial models run on
the whole patch; every method is scored on identical voxels. Per-block sufficient statistics (blocks = patches, or
1,000 consecutive i.i.d. signals) -> results/signal/eval_stats.npz + eval_strata.json.
Usage: python signal/sig_eval.py
"""
import sig_common as sc  # noqa: I001

import json
import time

import numpy as np
import torch

import common
import diskguard
import eval_sets as es
import lm
import methods as MT
import metrics as MX
import physics as ph
import sig_model as SM

BLOCK = 1000
import os  # noqa: E402
SMOKE = int(os.environ.get("KIRA_SIG_SMOKE", "0"))     # >0: smoke test (that many patches / x1000 signals)
if SMOKE:
    sc.RES = sc.ROOT / "tmp" / "signal_smoke"
log = common.get_logger("sigeval", sc.LOGS / "signal_eval.log").info
TEST_MAIN_SNR = [3.0, 5.0, 10.0, 15.0, 20.0, 30.0]
SIG_SNR_BINS = [(2, 5), (5, 10), (10, 20), (20, 40), (40, 60.01)]


def signal_methods() -> list:
    out = []
    for run, nm, k, kind in (("kiras3", "KIRA-S3", 3, "kiras"), ("kiras6", "KIRA-S6", 6, "kiras"),
                             ("mlp3", "MLP-3", 3, "mlp"), ("mlp6", "MLP-6", 6, "mlp")):
        p = sc.CKPT / run / "best.pt"
        if not p.exists():
            log(f"{nm}: no checkpoint, skipped")
            continue
        net = (SM.KiraS() if kind == "kiras" else SM.MLP(k)).cuda().eval()
        common.load_weights(net, p)
        out.append((nm, k, net))
    for k in (3, 6):
        out.append((f"NLLS-{k}", k, None))
    return out


@torch.no_grad()
def predict(meth, y6: torch.Tensor, s6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nm, k, net = meth
    cb, at = [], []
    w = torch.tensor(sc.plds_of(k), device="cuda")
    for a in range(0, y6.shape[0], 200_000):
        y, s = sc.inputs(y6[a:a + 200_000], s6[a:a + 200_000], k)
        if net is None:
            c, t, _ = lm.fit(y.double(), w.double())
            cb.append(c.float())
            at.append(t.float())
        else:
            o = net(y, s, w)
            cb.append(o["cbf"].float())
            at.append(o["att"].float())
    return torch.cat(cb), torch.cat(at)


def block_stats(pred_c, pred_a, cbf, att, masks: dict, nblk: int) -> np.ndarray:
    """[2, nblk, S, 9] over consecutive blocks of BLOCK signals."""
    S = list(masks)
    out = np.zeros((2, nblk, len(S), MX.NSTAT))
    for b in range(nblk):
        sl = slice(b * BLOCK, (b + 1) * BLOCK)
        for si, s in enumerate(S):
            m = masks[s][sl]
            out[0, b, si] = MX.suff(pred_c[sl], cbf[sl], m)
            out[1, b, si] = MX.suff(pred_a[sl], att[sl], m)
    return out


def band_masks(att: torch.Tensor, base: torch.Tensor) -> dict:
    b = sc.band(att)
    return dict(bandA=base & (b == 0), bandB=base & (b == 1), bandC=base & (b == 2))


def _cut(t: dict) -> dict:
    if not SMOKE:
        return t
    n = SMOKE * BLOCK
    return {k: (v[:n] if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in t.items()}


def eval_signal_sets(meths, stats, strata) -> None:
    t = _cut(sc.load_signal_set("test_signal"))
    M = t["cbf"].numel()
    base = torch.ones(M, dtype=torch.bool, device="cuda")
    masks = dict(all=base, **band_masks(t["att"], base))
    for lo, hi in SIG_SNR_BINS:
        masks[f"snr_{lo}-{int(hi)}"] = (t["snr"] >= lo) & (t["snr"] < hi)
    strata["test_signal"] = list(masks)
    for m in meths:
        t0 = time.time()
        c, a = predict(m, t["ybar6"], t["sig6"])
        stats[f"test_signal|{m[0]}"] = block_stats(c, a, t["cbf"], t["att"], masks, M // BLOCK)
        log(f"test_signal {m[0]}: CBF MAE {float((c - t['cbf']).abs().mean()):.3f}, ATT MAE "
            f"{float((a - t['att']).abs().mean()):.4f} ({time.time() - t0:.0f} s)")
    del t
    t = sc.load_signal_set("test_snr_signal")
    lev = t["level"].round().long()
    for li, ln in enumerate(sc.LEVEL_NAMES):
        sel = lev == li
        if SMOKE:
            sel &= torch.cumsum(sel.long(), 0) <= SMOKE * BLOCK
        y6, s6, cbf, att = t["ybar6"][sel], t["sig6"][sel], t["cbf"][sel], t["att"][sel]
        base = torch.ones(cbf.numel(), dtype=torch.bool, device="cuda")
        masks = dict(all=base, **band_masks(att, base))
        strata[f"test_snr_signal/{ln}"] = list(masks)
        for m in meths:
            c, a = predict(m, y6, s6)
            stats[f"test_snr_signal/{ln}|{m[0]}"] = block_stats(c, a, cbf, att, masks, cbf.numel() // BLOCK)
        log(f"test_snr_signal {ln}: done")


def floored(d: dict, k: int) -> dict:
    """Copy of a slab chunk with sigma_hat floored at 1e-4 ||y|| over the method's PLDs."""
    idx = list(range(6)) if k == 6 else sc.IDX3
    y = d["ybar"][:, idx].movedim(1, -1)
    s = d["sig"].clone()
    s[:, idx] = sc.floor_sig(y, d["sig"][:, idx].movedim(1, -1), 0.0).movedim(-1, 1)   # spatial models: 1e-4 floor only
    return {**d, "sig": s}


def slab_strata(db: dict, snr_levels: list | None) -> dict:
    brain = db["brain"]
    base = brain & ((db["pv"][:, 0] >= 0.5) | (db["pv"][:, 1] >= 0.5))
    gm = base & (db["pv"][:, 0] >= db["pv"][:, 1])
    out = dict(all=base, brain=brain, gm=gm, wm=base & ~gm, **band_masks(db["att"], base))
    if snr_levels:
        snr = float(db["snr"])
        for s in snr_levels:
            out[f"snr_{s:g}"] = base & (abs(snr - s) < 1e-3)
    return out


def eval_slabs(set_key: str, chunks, n_patches: int, meths, spatial, stats, strata, snr_levels=None) -> None:
    names = [m[0] for m in meths] + [m.name for m in spatial]
    if SMOKE:
        n_patches = min(n_patches, SMOKE)
    S = None
    p = 0
    for d in chunks:
        Bc = d["cbf"].shape[0]
        for b in range(Bc):
            if p >= n_patches:
                break
            db = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}
            st = slab_strata(db, snr_levels)
            if S is None:
                S = list(st)
                strata[set_key] = S
                for n in names:
                    stats[f"{set_key}|{n}"] = np.zeros((2, n_patches, len(S), MX.NSTAT))
            brain = db["brain"][0]
            m0 = db["m0"][0][brain].clamp(min=ph.EPS)
            y6 = (db["ybar"][0][:, brain] / m0).t()
            s6 = (db["sig"][0][:, brain] / m0).t()
            cbf, att = db["cbf"][0], db["att"][0]
            for m in meths:
                c, a = predict(m, y6, s6)
                pc, pa = torch.zeros_like(cbf), torch.zeros_like(att)
                pc[brain], pa[brain] = c, a
                for si, s in enumerate(S):
                    stats[f"{set_key}|{m[0]}"][0, p, si] = MX.suff(pc, cbf, st[s][0])
                    stats[f"{set_key}|{m[0]}"][1, p, si] = MX.suff(pa, att, st[s][0])
            for m in spatial:
                x = es.model_inputs(floored(db, len(m.plds)), m.plds)
                o = m.predict(x)
                for si, s in enumerate(S):
                    stats[f"{set_key}|{m.name}"][0, p, si] = MX.suff(o["cbf"].float(), db["cbf"], st[s])
                    stats[f"{set_key}|{m.name}"][1, p, si] = MX.suff(o["att"].float(), db["att"], st[s])
            p += 1
    log(f"{set_key}: {p} patches")


def iter_dir(d):
    man = json.loads((d / "manifest.json").read_text())
    for f in sorted(man["files"]):
        with np.load(d / f) as z:
            x = {k: torch.from_numpy(z[k]).cuda() for k in z.files}
        for k in es.F16:
            x[k] = x[k].float()
        x["brain"] = x["brain"].bool()
        x["plds6"] = torch.tensor(man["plds6"], device="cuda")
        yield x


def main() -> None:
    torch.backends.cudnn.benchmark = True
    diskguard.check("signal eval")
    cfg = sc.base_cfg()
    t0 = time.time()
    meths = signal_methods()
    spatial = [MT._kira("KIRA-3", "kira3_final.yaml", "kira3_final/best.pt"),
               MT._kira("KIRA-6", "kira6_final.yaml", "kira6_final/best.pt")]
    stats, strata = {}, {}
    eval_signal_sets(meths, stats, strata)
    # test_voxels = every brain voxel of the frozen test_main (manifest hashes recorded)
    tm = es.set_dir(cfg, "test_main")
    vd = sc.DATA / "test_voxels" if not SMOKE else sc.RES / "test_voxels"
    vd.mkdir(parents=True, exist_ok=True)
    man = json.loads((tm / "manifest.json").read_text())
    (vd / "manifest.json").write_text(json.dumps(dict(
        set="test_voxels", source="data/eval/test_main", source_files=man["files"], n_patches=man["n"],
        definition="every brain voxel; signals ybar / voxel M0 and sigma_hat / voxel M0 (dM/M0), PLD3 = subset of PLD6; "
                   "sigma floor 1e-4 ||y||"), indent=1))
    eval_slabs("test_voxels", es.iter_chunks(cfg, "test_main"), man["n"], meths, spatial, stats, strata, TEST_MAIN_SNR)
    for ln in sc.LEVEL_NAMES:
        d = sc.DATA / "test_snr_slab" / ln.replace("-", "_")
        n = json.loads((d / "manifest.json").read_text())["n"]
        eval_slabs(f"test_snr_slab/{ln}", iter_dir(d), n, meths, spatial, stats, strata)
    sc.RES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sc.RES / "eval_stats.npz", **{k.replace("/", "~"): v for k, v in stats.items()})
    (sc.RES / "eval_strata.json").write_text(json.dumps(dict(strata=strata, methods=[m[0] for m in meths] + ["KIRA-3", "KIRA-6"],
                                                         block=BLOCK), indent=1))
    log(f"evaluation done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
