"""Shared inference timing session (results/kim_compare/README.md "Metrics"): every model timed in one process with one protocol:
the same 20 test_main volumes (24x64x64), each model's own predict path (AMP fp16, as in its evaluation), 3 warm-up passes, CUDA
synchronised, then 3 interleaved rounds over all models; s/volume = median of the round means. Models: LK2D-NB (3 seeds), Kim final
runs (driver_state.json), lite2d_3 (3 seeds). Output: results/kim_compare/timing.json (worktree).
Usage: python code/kim_compare/timing_kim.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench_h"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bh_common as H  # noqa: E402,I001

import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_kim as EK  # noqa: E402
import eval_lite2d as EL  # noqa: E402
import eval_lite2d_nb as ENB  # noqa: E402
import eval_sets as es  # noqa: E402
import physics as ph  # noqa: E402

WT = Path(__file__).resolve().parents[2]
OUT = WT / "results" / "kim_compare" / "timing.json"
ROUNDS, WARM = 3, 3


def once(pred, xi):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for x in xi:
        pred(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / len(xi)


def main():
    torch.backends.cudnn.benchmark = True
    ds = json.loads((WT / "results" / "kim_compare" / "driver_state.json").read_text())
    plds = list(ph.PHYS["pld3"])
    xs = [db for _, db in H.iter_main(20)]
    xi = [es.model_inputs(db, plds) for db in xs]
    models = {}
    for r in ("lite2d_nb_3", "lite2d_nb_3_s2", "lite2d_nb_3_s3"):
        m = ENB.nb_method(r)
        models[f"NB:{r}"] = (m.predict, sum(p.numel() for p in m.net.parameters()))
    for r in ds["finals"]:
        net, pred = EK.load(r)
        models[f"Kim:{r}"] = (pred, sum(p.numel() for p in net.parameters()))
    for r in ("lite2d_3", "lite2d_3_s2", "lite2d_3_s3"):
        m = EL.lk2d_method(r)
        models[f"lite2d_3:{r}"] = (m.predict, sum(p.numel() for p in m.net.parameters()))
    peak = {}
    for k, (pred, _) in models.items():
        torch.cuda.reset_peak_memory_stats()
        for _ in range(WARM):
            pred(xi[0])
        peak[k] = torch.cuda.max_memory_allocated() / 1e9
    t = {k: [] for k in models}
    for _ in range(ROUNDS):
        for k, (pred, _) in models.items():
            t[k].append(once(pred, xi))
    res = dict(protocol=f"{len(xi)} test_main volumes {list(xs[0]['cbf'].shape[1:])}, {WARM} warm-ups, {ROUNDS} interleaved rounds, "
                        "median of round means, AMP fp16, CUDA synchronised",
               gpu=torch.cuda.get_device_name(0), python=platform.python_version(), torch=torch.__version__,
               when=time.strftime("%Y-%m-%d %H:%M"),
               models={k: dict(s_per_volume=float(np.median(t[k])), rounds=t[k], peak_vram_gb=peak[k], params=models[k][1]) for k in models})
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res["models"].items():
        print(f"{k:32s} {v['params']:7d} params {v['s_per_volume'] * 1e3:8.2f} ms/volume")


if __name__ == "__main__":
    main()
