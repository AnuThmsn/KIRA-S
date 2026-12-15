"""Frozen evaluation sets (brief v2, 4h-4i): paired 3/6-PLD acquisitions from the same truth.

Each patch is acquired once at PLD6 with N = 4 averages; PLD3 is a subset of PLD6, so the shared
PLDs reuse the same noise draws. Stored as compressed float16 .npz chunks (10 patches each) of
per-PLD mean and sigma_hat (std / sqrt(N)) - not every average - to stay under 3 GB.
Dense clean signals are recomputed exactly from the stored truth parameters at load time.
Usage: python eval_sets.py [set ...]   (refuses to overwrite an existing set)
"""
import envguard  # noqa: F401  (must be first)

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import common
import config
import diskguard
import kira_sim as ks
import physics as ph
import preprocess as pp

F16 = ("ybar", "sig", "pv", "m0", "cbf", "att", "cbf_gm", "cbf_wm", "att_gm", "att_wm", "abv")
U8 = ("brain", "lesion", "terr")
SCALAR = ("snr", "n_avg", "robust", "disp_k", "disp_theta", "att_a_frac", "seeds")
BYTES_PER_VOXEL = 2 * (6 + 6 + 3 + 1 + 2 + 4 + 1) + 3


def set_dir(cfg: dict, name: str) -> Path:
    return envguard.KIRA_ROOT / cfg["eval_sets"]["dir"] / name


def options(cfg: dict, name: str, i: int) -> ks.SampleOpts:
    e = cfg["eval_sets"]
    n_avg = e["n_avg"]
    if name == "test_main":
        snrs = e["test_main"]["snr"]
        return ks.SampleOpts(robust_share=0.0, snr=float(snrs[i % len(snrs)]), n_avg=n_avg)
    if name == "test_shift":
        s = e["test_shift"]
        return ks.SampleOpts(robust_share=1.0, snr=tuple(s["snr"]), n_avg=n_avg, disp_theta=tuple(s["disp_theta"]),
                             abv=tuple(s["abv"]))
    if name == "test_unseen":   # fresh held-out brains from test_main's distribution, new seed
        snrs = e["test_main"]["snr"]
        return ks.SampleOpts(robust_share=0.0, snr=float(snrs[i % len(snrs)]), n_avg=n_avg)
    if name == "calib":   # matches test_main's distribution (main model, SNR levels cycled)
        snrs = e["test_main"]["snr"]
        return ks.SampleOpts(robust_share=0.0, snr=float(snrs[i % len(snrs)]), n_avg=n_avg)
    return ks.SampleOpts(robust_share=0.0, n_avg=n_avg)    # val: main model, SNR log-uniform 3-30


def generate(cfg: dict, name: str, sim: ks.KiraSim, log=print) -> None:
    e = cfg["eval_sets"]
    n, seed, chunk = e[name]["n"], e[name]["seed"], e["chunk"]
    out = set_dir(cfg, name)
    if (out / "manifest.json").exists():
        log(f"{name}: exists, not regenerated (frozen)")
        return
    out.mkdir(parents=True, exist_ok=True)
    V = int(np.prod(cfg["sim"]["patch"]))
    est_gb = n * V * BYTES_PER_VOXEL / 1e9
    fs = diskguard.check(f"eval set {name}")
    log(f"{name}: {n} patches, estimated <= {est_gb:.2f} GB raw (compressed npz is smaller); free {fs}")
    if fs.d_gb - est_gb < diskguard.D_MIN_GB:
        raise diskguard.DiskGuardStop(f"not enough D: space for {name}")
    plds6 = ph.PHYS["pld6"]
    files = {}
    for c0 in range(0, n, chunk):
        fname = out / f"{name}_{c0 // chunk:03d}.npz"
        rec = {k: [] for k in F16 + U8 + SCALAR}
        for i in range(c0, min(c0 + chunk, n)):
            b = sim.sample(1, plds6, options(cfg, name, i), seeds=[seed * 100_000 + i])
            for k in F16:
                rec[k].append(b[k][0].half().cpu().numpy())
            for k in U8:
                rec[k].append(b[k][0].to(torch.uint8).cpu().numpy())
            for k in SCALAR:
                rec[k].append(np.asarray(b[k][0].cpu()) if torch.is_tensor(b[k]) else np.asarray(b[k][0]))
        np.savez_compressed(fname, **{k: np.stack(v) for k, v in rec.items()})
        files[fname.name] = common.sha256_file(fname)
        del rec
        log(f"{name}: wrote {fname.name} ({fname.stat().st_size / 1e6:.1f} MB)")
    (out / "manifest.json").write_text(json.dumps(dict(set=name, n=n, seed=seed, plds6=plds6,
                                                       pld3=ph.PHYS["pld3"], n_avg=e["n_avg"], files=files,
                                                       code_sha256=common.code_hash()), indent=2))


def verify(cfg: dict, name: str) -> bool:
    out = set_dir(cfg, name)
    man = json.loads((out / "manifest.json").read_text())
    return all(common.sha256_file(out / f) == h for f, h in man["files"].items())


def iter_chunks(cfg: dict, name: str, device: str = "cuda"):
    """Yield one chunk at a time as a dict of GPU tensors (RAM holds one chunk only)."""
    out = set_dir(cfg, name)
    man = json.loads((out / "manifest.json").read_text())
    for f in sorted(man["files"]):
        with np.load(out / f) as z:
            d = {k: torch.from_numpy(z[k]).to(device) for k in z.files}
        for k in F16:
            d[k] = d[k].float()
        d["brain"] = d["brain"].bool()
        d["plds6"] = torch.tensor(man["plds6"], device=device)
        yield d


def dense_clean(d: dict, plds: list[float] | None = None) -> torch.Tensor:
    """Recompute noiseless signals [B, P, Z, Y, X] (scanner units) from stored truth at `plds`
    (default: the 12-point dense grid)."""
    B = d["cbf"].shape[0]
    shp = d["cbf"].shape[1:]
    V = int(np.prod(shp))
    r = lambda k: d[k].reshape(B, V, 1)  # noqa: E731
    s = lambda k: d[k].float().reshape(B, 1, 1)  # noqa: E731
    par = dict(pgm=d["pv"][:, 0].reshape(B, V, 1), pwm=d["pv"][:, 1].reshape(B, V, 1), cbf_gm=r("cbf_gm"),
               cbf_wm=r("cbf_wm"), att_gm=r("att_gm"), att_wm=r("att_wm"), k=s("disp_k"), theta=s("disp_theta"),
               abv=r("abv"), att_a=s("att_a_frac") * r("att"))
    wd = torch.tensor(ph.PHYS["dense_plds"] if plds is None else list(plds), device=d["cbf"].device).reshape(1, 1, -1)
    y = ph.full_signal(par, wd, d["robust"].bool().reshape(B, 1, 1)) * d["m0"].reshape(B, V, 1)
    return y.permute(0, 2, 1).reshape(B, -1, *shp)


def model_inputs(d: dict, plds: list[float]) -> dict:
    """Model inputs for a stored chunk, sliced to `plds` (a subset of PLD6)."""
    full = [round(float(p), 6) for p in d["plds6"].tolist()]
    idx = [full.index(round(p, 6)) for p in plds]
    pre = pp.finish(d["ybar"][:, idx], d["sig"][:, idx], d["n_avg"].float(), d["m0"], d["brain"])
    B = d["cbf"].shape[0]
    dev = d["cbf"].device
    pl = torch.tensor(plds, device=dev)[None].expand(B, -1)
    return dict(ybar=pre["ybar"], sig=pre["sig"], w=pre["w"], m0rel=pre["m0rel"], m0med=pre["m0med"], plds=pl,
                kmask=torch.ones(B, len(plds), dtype=torch.bool, device=dev),
                tau=torch.full((B,), ph.TAU, device=dev), n_avg=d["n_avg"].float(), pv=d["pv"], brain=d["brain"])


def main() -> None:
    cfg = config.load()
    log = common.get_logger("evalsets", envguard.KIRA_ROOT / "logs" / "eval_sets.log").info
    sim = ks.KiraSim(cfg)
    if sim.bank is None:
        raise SystemExit("tree bank missing; build it first")
    names = sys.argv[1:] or ["val", "test_main", "test_shift", "calib"]
    for name in names:
        generate(cfg, name, sim, log)
        log(f"{name}: manifest verified = {verify(cfg, name)}")


if __name__ == "__main__":
    main()
