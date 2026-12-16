"""Bench-H step 1: SA-Bayes speed check = experiments/litecode/l3_sa_bayes.py --time, reproduced here so that its output goes to
results/bench_h/ (the original writes into experiments/E129_sa_bayes/, outside this job's folders). Same subset (the 100k
test_signal signals of E06, PLD3), same warm-up (2,000 signals), same chunk (64); also chunk 256 (used for scoring).
Timing only: no metrics are computed. Then the projected time to score every test voxel (test_main base voxels + test_snr_slab
'all' voxels, counted from LK2D's saved statistics).
Usage: python code/bench_h/sab_time.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "litecode"))
import l3_sa_bayes as SA  # noqa: E402,I001  (envguard first)

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import sig_common as sc  # noqa: E402


def main():
    sab = SA.SABayes(sc.plds_of(3))
    X = SA.E.load_e06_sets()["test_signal"]
    y, s = X["ybar6"][:, sc.IDX3].float(), X["sig6"][:, sc.IDX3].float()
    r = dict(n=int(y.shape[0]), gpu=torch.cuda.get_device_name(0), when=time.strftime("%Y-%m-%d %H:%M"))
    for ch in (64, 256):
        sab(y[:2000], s[:2000], chunk=ch)
        torch.cuda.synchronize()
        t0 = time.time()
        sab(y, s, chunk=ch)
        torch.cuda.synchronize()
        dt = time.time() - t0
        r[f"chunk{ch}"] = dict(s_per_1M=dt / y.shape[0] * 1e6, ms_per_signal=dt / y.shape[0] * 1e3)
    z = np.load(ROOT / "results" / "lite2d_3" / "eval" / "test_main_stats.npz")
    n_main = float(z["stats_LK2D"][0, :, 0, 0].sum())
    zs = np.load(ROOT / "results" / "lite2d_3" / "eval" / "test_snr_slab_stats.npz")
    n_slab = {k.split("|")[0]: float(zs[k][0, :, 0, 0].sum()) for k in zs.files if k.endswith("|LK2D")}
    best = min(r["chunk64"]["s_per_1M"], r["chunk256"]["s_per_1M"])
    tot = n_main + sum(n_slab.values())
    r.update(test_main_base_voxels=n_main, slab_all_voxels=n_slab, total_voxels=tot, projected_hours_all=tot / 1e6 * best / 3600,
             note="timing only (no metrics computed); rule: subset if projected > 2 h")
    out = ROOT / "results" / "bench_h" / "sab_timing.json"
    out.write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
