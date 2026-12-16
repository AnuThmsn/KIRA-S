"""Bench-H inference timing, the same way for all four methods (README "Timing"). GPU otherwise idle.
First test_main volumes (24 x 64 x 64): s per volume (every brain voxel estimated) and s per 1M brain voxels.
LK2D: whole volume (AMP fp16, eval_lite2d.lk2d_method), 20 volumes. DNN-H: brain voxels, 20 volumes. NLLS-3: methods._nlls on
the volume, 5 volumes. Bayes: SA-Bayes on brain voxels (chunk 256), 2 volumes. One warm-up volume each; peak VRAM.
Output: results/bench_h/timing.json.  Usage: python code/bench_h/timing.py"""
import bh_common as H  # noqa: I001

import json
import time

import torch

import eval_sets as es
import score as SC

N_VOL = dict(lk2d=20, dnnh=20, nlls3=5, bayes=2)


def main():
    torch.backends.cudnn.benchmark = True
    vols = [db for _, db in H.iter_main(21)]
    res = dict(gpu=torch.cuda.get_device_name(0), when=time.strftime("%Y-%m-%d %H:%M"))
    for m, n in N_VOL.items():
        pred, params = SC.build(m)
        xs = vols[:n + 1]
        brains = [db["brain"] for db in xs]
        with torch.no_grad():
            pred(xs[0], False, brains[0])                       # warm-up
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for db, b in zip(xs[1:], brains[1:]):
                o = pred(db, False, b)
                float(o["cbf"].sum())                           # results on the host side of the sync
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / n
        nb = sum(int(b.sum()) for b in brains[1:]) / n
        res[m] = dict(volumes=n, s_per_volume=dt, brain_voxels_per_volume=nb, s_per_1M_brain_voxels=dt / nb * 1e6,
                      peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9, params=params)
        print(m, json.dumps(res[m]), flush=True)
        del pred
        torch.cuda.empty_cache()
    res["note"] = ("s per volume = estimate every brain voxel of one 24 x 64 x 64 test volume (LK2D processes the whole volume); "
                   "DNN-H / Bayes: brain voxels gathered on the GPU (dM/M0), predictions scattered back")
    (H.OUT / "timing.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
