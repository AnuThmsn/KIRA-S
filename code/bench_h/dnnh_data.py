"""Bench-H: DNN-H training / validation voxels (results/bench_h/README.md, "Generator").
code/kira_sim.KiraSim with lite2d_3's configuration (patch 6 x 48 x 48, PLD3, robust_share 0), each patch drawn as curriculum
phase A / B / C with probability 0.15 / 0.55 / 0.30 using train.py's sample_opts for that phase (LK2D's training mixture);
up to 2,000 random brain voxels per patch. Input ybar / M0 at the 3 PLDs (dM/M0), targets the true CBF and ATT.
Seeds: numpy default_rng(42) for phases and voxel picks; patch seeds 42e8 + i (train), 42e8 + 1e7 + i (val).
Output: results/bench_h/dnnh/data/{train,val}.npz (refuses to overwrite).
Usage: python code/bench_h/dnnh_data.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import envguard  # noqa: E402,F401,I001  (must be first)

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
import kira_sim as ks  # noqa: E402
import physics as ph  # noqa: E402
import train as TR  # noqa: E402

OUT = ROOT / "results" / "bench_h" / "dnnh" / "data"
SETS = dict(train=(1_000_000, 42 * 10**8), val=(100_000, 42 * 10**8 + 10**7))
PER_PATCH = 2000
PHASES = ("A", "B", "C")


def make(sim, cfg, n, seed0, rng):
    plds = list(ph.PHYS["pld3"])
    cur = cfg["train"]["curriculum"]
    probs = np.array([cur["a"], cur["b"], cur["c"]], dtype=np.float64)
    X, C, A, ph_count = [], [], [], {p: 0 for p in PHASES}
    got, i, t0 = 0, 0, time.time()
    while got < n:
        phase = PHASES[int(rng.choice(3, p=probs / probs.sum()))]
        b = sim.sample(1, plds, TR.sample_opts(phase, cfg), seed=seed0 + i)
        i += 1
        ph_count[phase] += 1
        brain = b["brain"][0].reshape(-1)
        idx = torch.nonzero(brain)[:, 0].cpu().numpy()
        k = min(PER_PATCH, n - got, idx.size)
        idx = np.sort(rng.choice(idx, size=k, replace=False))
        it = torch.as_tensor(idx, device=brain.device)
        m0 = b["m0"][0].reshape(-1)[it].clamp(min=1e-8)
        y = b["ybar"][0].reshape(len(plds), -1)[:, it] / m0[None]
        X.append(y.t().float().cpu().numpy())
        C.append(b["cbf"][0].reshape(-1)[it].float().cpu().numpy())
        A.append(b["att"][0].reshape(-1)[it].float().cpu().numpy())
        got += k
        if i % 50 == 0:
            print(f"  {got}/{n} voxels, {i} patches ({time.time() - t0:.0f} s)", flush=True)
    return dict(X=np.concatenate(X), cbf=np.concatenate(C), att=np.concatenate(A)), dict(patches=i, phases=ph_count,
                                                                                         seconds=time.time() - t0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if any((OUT / f"{s}.npz").exists() for s in SETS):
        raise SystemExit("data exist: refusing to overwrite")
    cfg = config.load(str(ROOT / "configs" / "lite2d_3.yaml"))
    assert cfg["train"]["plds"] == "pld3" and cfg["train"].get("robust_share") == 0.0
    sim = ks.KiraSim(cfg, shape=tuple(cfg["train"]["patch"]))
    rng = np.random.default_rng(42)
    info = dict(generator="kira_sim.KiraSim, configs/lite2d_3.yaml, train.sample_opts per curriculum phase", plds=list(ph.PHYS["pld3"]),
                patch=cfg["train"]["patch"], per_patch=PER_PATCH, curriculum=cfg["train"]["curriculum"], sets={})
    for name, (n, s0) in SETS.items():
        d, meta = make(sim, cfg, n, s0, rng)
        np.savez(OUT / f"{name}.npz", **d)
        meta.update(n=int(d["cbf"].size), seed0=s0, cbf_range=[float(d["cbf"].min()), float(d["cbf"].max())],
                    att_range=[float(d["att"].min()), float(d["att"].max())], X_mean=d["X"].mean(0).tolist(), X_sd=d["X"].std(0).tolist())
        info["sets"][name] = meta
        print(name, json.dumps(meta), flush=True)
    (OUT.parent / "data_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
