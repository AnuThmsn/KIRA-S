"""Inference timing for LK2D-NB (lite2d_nb_3) and kira3_fix with the Bench-H protocol (code/bench_h/timing.py, unchanged):
first test_main volumes (24 x 64 x 64), one warm-up then 20 volumes, whole volume, AMP fp16, s per volume and per 1M brain
voxels, peak VRAM; GPU otherwise idle. The other rows of the summary's main table come from results/bench_h/timing.json.
Output: results/lite2d_nb_3seed/bh_timing_nb.json.  Usage: python code/lite2d_nb_3seed/bh_timing_nb.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench_h"))
import bh_common as H  # noqa: E402,I001

import json  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

import eval_lite2d_nb as ENB  # noqa: E402
import eval_sets as es  # noqa: E402
import methods as MT  # noqa: E402

N = 20


def main():
    torch.backends.cudnn.benchmark = True
    vols = [db for _, db in H.iter_main(N + 1)]
    res = dict(gpu=torch.cuda.get_device_name(0), when=time.strftime("%Y-%m-%d %H:%M"))
    for nm, m in (("LK2D-NB", ENB.nb_method("lite2d_nb_3")), ("kira3_fix", MT._kira("kira3_fix", "kira3_fix.yaml", "kira3_fix/best.pt"))):
        with torch.no_grad():
            m.predict(es.model_inputs(vols[0], m.plds))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for db in vols[1:]:
                o = m.predict(es.model_inputs(db, m.plds))
                float(o["cbf"].sum())
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / N
        nb = sum(int(db["brain"].sum()) for db in vols[1:]) / N
        res[nm] = dict(volumes=N, s_per_volume=dt, brain_voxels_per_volume=nb, s_per_1M_brain_voxels=dt / nb * 1e6,
                       peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9, params=sum(q.numel() for q in m.net.parameters()))
        print(nm, json.dumps(res[nm]), flush=True)
        del m
        torch.cuda.empty_cache()
    out = H.ROOT / "results" / "lite2d_nb_3seed" / "bh_timing_nb.json"
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
