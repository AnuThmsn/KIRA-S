"""Build the signal-experiment data sets (frozen; refuses to overwrite).

(CBF, ATT) truths = flattened brain voxels of the KIRA phantom generator (plain single-T1, no robustness extras),
at most 2,000 voxels per phantom; train / val / test / snr-sweep use disjoint phantom seeds.
Signals: plain single-T1 Buxton with the fixed constants, M0 = 1.
  train           2,000,000 truths only (noise is drawn on the fly each epoch)
  val               200,000 PLD6 noisy (PLD3 = subset, shared draws), N = 4, SNR log-uniform 2-60
  test_signal       500,000 same as val
  test_snr_signal   100,000 truths x 6 levels (noise-free, 10, 20, 30, 40, 50), N = 4, one noise seed per level
  test_snr_slab     30 phantom patches (24x64x64) x 6 levels, same phantoms at every level, N = 4, eval_sets format
SNR = mean GM dM at PLD 1.525 s / SD of one single-average PWI. Signal sets: the GM mean over the training pool
(data/signal/snr_ref.json); slab set: per patch, as in the slab runs.
Usage: python signal/sig_data.py
"""
import sig_common as sc  # noqa: I001  (sets up envguard first)

import json
import math
import time

import numpy as np
import torch

import common
import diskguard
import eval_sets as es
import kira_sim as ks
import physics as ph

SEEDS = dict(train=7_000_000, val=7_100_000, test_signal=7_200_000, test_snr_signal=7_300_000)
N_SET = dict(train=2_000_000, val=200_000, test_signal=500_000, test_snr_signal=100_000)
PER_PATCH = 2000
CHUNK = 500_000
SLAB_SEED, SLAB_N = 9007, 30
log = common.get_logger("sigdata", sc.LOGS / "signal_data.log").info


def voxel_pool(sim: ks.KiraSim, n: int, seed0: int) -> dict:
    """n (CBF, ATT, pGM, pWM) truths from brain voxels of fresh phantoms (<= PER_PATCH per phantom)."""
    out = {k: [] for k in ("cbf", "att", "pgm", "pwm")}
    got, i = 0, 0
    opts = ks.SampleOpts(robust_share=0.0, snr=10.0, n_avg=1)
    while got < n:
        b = sim.sample(1, [ph.PHYS["snr_ref_pld"]], opts, seeds=[seed0 + i])
        i += 1
        m = b["brain"][0].reshape(-1)
        idx = torch.nonzero(m)[:, 0]
        g = torch.Generator(device="cuda").manual_seed(seed0 + i)
        idx = idx[torch.randperm(idx.numel(), generator=g, device="cuda")[:min(PER_PATCH, n - got)]]
        out["cbf"].append(b["cbf"][0].reshape(-1)[idx])
        out["att"].append(b["att"][0].reshape(-1)[idx])
        out["pgm"].append(b["pv"][0, 0].reshape(-1)[idx])
        out["pwm"].append(b["pv"][0, 1].reshape(-1)[idx])
        got += idx.numel()
    t = {k: torch.cat(v) for k, v in out.items()}
    # store-precision truths (float16) are the truths used everywhere
    t = {k: v.half().float() for k, v in t.items()}
    t["n_phantoms"] = i
    return t


def noisy_set(t: dict, snr: torch.Tensor, seed: int, ref: float) -> dict:
    """PLD6 noisy signals, N = 4, for truths t at per-signal SNR (inf = noise-free)."""
    M = t["cbf"].numel()
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.tensor(sc.PLD6, device="cuda")[None]
    ybar, sig = [], []
    for s in range(0, M, 100_000):
        sl = slice(s, s + 100_000)
        clean = ph.buxton(t["cbf"][sl, None], t["att"][sl, None], w)
        m = clean.shape[0]
        bs = 0.85 + 0.13 * torch.rand(m, generator=g, device="cuda")
        sp = ref / snr[sl]                                                  # inf -> 0
        yb, sg = sc.noisy(clean, sp, torch.full((m,), 4, device="cuda"), bs, g, nmax=4)
        ybar.append(yb)
        sig.append(sg)
    return dict(ybar6=torch.cat(ybar), sig6=torch.cat(sig))


def to_np(t: dict, keys) -> dict:
    o = {}
    for k in keys:
        v = t[k]
        if k in ("ybar6", "sig6"):
            v = v * sc.STORE_SCALE
        o[k] = v.half().cpu().numpy()
    return o


def write_signal_set(name: str, t: dict, extra_info: dict) -> None:
    d = sc.DATA / name
    files = {}
    keys = [k for k in ("ybar6", "sig6", "cbf", "att", "pgm", "pwm", "snr", "level") if k in t]
    M = t["cbf"].numel()
    for c, s in enumerate(range(0, M, CHUNK)):
        sl = slice(s, s + CHUNK)
        part = {k: t[k][sl] for k in keys}
        f = f"{name}_{c:03d}.npz"
        files[f] = sc.save_npz(d / f, to_np(part, keys))
    sc.write_manifest(d, dict(set=name, n=M, plds6=sc.PLD6, pld3=sc.PLD3, store_scale=sc.STORE_SCALE,
                              units="dM/M0 (x store_scale in file)", **extra_info), files)
    log(f"{name}: {M:,} signals, {sum((d / f).stat().st_size for f in files) / 1e6:.1f} MB, verified {sc.verify(d)}")


def build_slab(cfg: dict, sim: ks.KiraSim) -> None:
    root = sc.DATA / "test_snr_slab"
    for lv, nm in zip(sc.SNR_LEVELS, sc.LEVEL_NAMES):
        d = root / nm.replace("-", "_")
        if (d / "manifest.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        files = {}
        for c0 in range(0, SLAB_N, 10):
            rec = {k: [] for k in es.F16 + es.U8 + es.SCALAR}
            for i in range(c0, min(c0 + 10, SLAB_N)):
                b = sim.sample(1, sc.PLD6, ks.SampleOpts(robust_share=0.0, snr=lv, n_avg=4), seeds=[SLAB_SEED * 100_000 + i])
                for k in es.F16:
                    rec[k].append(b[k][0].half().cpu().numpy())
                for k in es.U8:
                    rec[k].append(b[k][0].to(torch.uint8).cpu().numpy())
                for k in es.SCALAR:
                    rec[k].append(np.asarray(b[k][0].cpu()) if torch.is_tensor(b[k]) else np.asarray(b[k][0]))
            f = f"slab_{c0 // 10:03d}.npz"
            np.savez_compressed(d / f, **{k: np.stack(v) for k, v in rec.items()})
            files[f] = common.sha256_file(d / f)
        (d / "manifest.json").write_text(json.dumps(dict(set=f"test_snr_slab/{nm}", n=SLAB_N, seed=SLAB_SEED, snr=lv,
                                                         plds6=sc.PLD6, pld3=sc.PLD3, n_avg=4, files=files,
                                                         code_sha256=common.code_hash()), indent=1))
        log(f"test_snr_slab {nm}: {sum((d / f).stat().st_size for f in files) / 1e6:.1f} MB, verified {sc.verify(d)}")


def main() -> None:
    torch.backends.cudnn.benchmark = True
    cfg = sc.base_cfg()
    fs = diskguard.check("signal data")
    # size estimate: signal sets ~ (2.0M x 4 + 0.7M x 17 + 0.6M x 17) x 2 B ~ 60 MB raw; slab sets ~ 3.1 MB/patch x 180
    est_gb = (2e6 * 4 + 0.7e6 * 17 + 0.6e6 * 17) * 2 / 1e9 + 180 * 3.1e-3
    log(f"estimated size <= {est_gb:.2f} GB (limit 1.5 GB); free {fs}")
    if est_gb > 1.5:
        raise SystemExit("estimate above 1.5 GB")
    sim = ks.KiraSim(cfg)
    t0 = time.time()
    pools = {}
    for name in ("train", "val", "test_signal", "test_snr_signal"):
        if (sc.DATA / name / "manifest.json").exists():
            log(f"{name}: exists (frozen)")
            continue
        pools[name] = voxel_pool(sim, N_SET[name], SEEDS[name])
        log(f"{name}: pool from {pools[name]['n_phantoms']} phantoms ({time.time() - t0:.0f} s)")
    ref_p = sc.DATA / "snr_ref.json"
    if not ref_p.exists():
        t = pools["train"]
        gm = t["pgm"] >= 0.5
        ref = float(ph.buxton(t["cbf"][gm], t["att"][gm], ph.PHYS["snr_ref_pld"]).mean())
        sc.DATA.mkdir(parents=True, exist_ok=True)
        ref_p.write_text(json.dumps(dict(ref_gm_dm_1525=ref, n_gm_voxels=int(gm.sum()),
                                         definition="mean dM/M0 at PLD 1.525 s over GM (pGM >= 0.5) training voxels")))
    ref = sc.snr_ref()
    log(f"SNR reference (mean GM dM/M0 at 1.525 s) = {ref:.6g}")
    if "train" in pools:
        write_signal_set("train", pools["train"], dict(seed=SEEDS["train"], noise="drawn on the fly"))
    for name in ("val", "test_signal"):
        if name in pools:
            t = pools[name]
            M = t["cbf"].numel()
            g = torch.Generator(device="cuda").manual_seed(SEEDS[name] + 1)
            t["snr"] = torch.exp(math.log(2) + (math.log(60) - math.log(2)) * torch.rand(M, generator=g, device="cuda"))
            t.update(noisy_set(t, t["snr"], SEEDS[name] + 2, ref))
            write_signal_set(name, t, dict(seed=SEEDS[name], n_avg=4, snr="log-uniform 2-60", snr_ref=ref))
    if "test_snr_signal" in pools:
        t = pools["test_snr_signal"]
        M = t["cbf"].numel()
        parts = []
        for li, lv in enumerate(sc.SNR_LEVELS):
            snr = torch.full((M,), lv, device="cuda")
            p = dict(cbf=t["cbf"], att=t["att"], pgm=t["pgm"], pwm=t["pwm"], snr=snr,
                     level=torch.full((M,), li, device="cuda", dtype=torch.float32))
            p.update(noisy_set(t, snr, SEEDS["test_snr_signal"] + 10 + li, ref))
            parts.append(p)
        tt = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        write_signal_set("test_snr_signal", tt, dict(seed=SEEDS["test_snr_signal"], n_avg=4, levels=sc.LEVEL_NAMES,
                                                     snr_ref=ref, note="same truths at every level; level i noise seed = seed + 10 + i"))
    build_slab(cfg, sim)     # sim patch = 24 x 64 x 64, the frozen evaluation shape
    tot = sum(f.stat().st_size for f in sc.DATA.rglob("*.npz")) / 1e9
    log(f"done in {time.time() - t0:.0f} s; data/signal total {tot:.2f} GB")


if __name__ == "__main__":
    main()
