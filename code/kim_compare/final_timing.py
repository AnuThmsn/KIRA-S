"""S3 shared timing session for the final models (PREREG §8): one process, the same 20 test_main volumes (24x64x64), each model's
health.Model predict path (C1b floor included for KIRA-σ if part of the method), fp32 and AMP fp16, 3 warm-ups, CUDA synchronised,
3 interleaved rounds; s/volume = median of round means; peak VRAM per model. Training min/epoch comes from the logs (final_analyze).
Output: results/kim_compare/final/timing.json (family -> mean over its runs; per-run detail).
Usage: python code/kim_compare/final_timing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "signal"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench_h"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import bh_common as BH  # noqa: E402
import eval_sets as es  # noqa: E402
import health as HH  # noqa: E402

WT = Path(__file__).resolve().parents[2]
RES = WT / "results" / "kim_compare"
ROUNDS, WARM = 3, 3


def once(f, xi):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for x in xi:
        f(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / len(xi)


def main():
    FR = json.loads((RES / "final_runs.json").read_text(encoding="utf-8"))
    torch.backends.cudnn.benchmark = True
    xi = [es.model_inputs(db, HH.PLD3) for _, db in BH.iter_main(20)]
    models = {}
    for fam, runs in FR["families"].items():
        for r in runs:
            M = HH.Model(r, sigfloor=HH.SF.SNR_MAX if (FR.get("c1b") and fam.startswith("KIRA-σ")) else None)
            models[(fam, r)] = M
    t = {(k, amp): [] for k in models for amp in (False, True)}
    peak = {}
    for k, M in models.items():
        for amp in (False, True):
            torch.cuda.reset_peak_memory_stats()
            for _ in range(WARM):
                M(xi[0], amp=amp)
            peak[(k, amp)] = torch.cuda.max_memory_allocated() / 1e9
    for _ in range(ROUNDS):
        for k, M in models.items():
            for amp in (False, True):
                t[(k, amp)].append(once(lambda x: M(x, amp=amp), xi))
    per = {f"{k[0]}|{k[1]}|{'amp' if amp else 'fp32'}": dict(s_per_volume=float(np.median(v)), rounds=v, peak_vram_gb=peak[(k, amp)],
                                                               params=models[k].params) for (k, amp), v in t.items()}
    fam = {}
    for f in FR["families"]:
        fam[f] = {mode: dict(s_per_volume=float(np.mean([v["s_per_volume"] for kk, v in per.items() if kk.startswith(f + "|") and kk.endswith(mode)])),
                             peak_vram_gb=float(np.max([v["peak_vram_gb"] for kk, v in per.items() if kk.startswith(f + "|") and kk.endswith(mode)])))
                  for mode in ("fp32", "amp")}
    res = dict(protocol=f"{len(xi)} test_main volumes 24x64x64, {WARM} warm-ups, {ROUNDS} interleaved rounds, median of round means, "
                        "fp32 and AMP fp16, CUDA synchronised", gpu=torch.cuda.get_device_name(0), python=platform.python_version(),
               torch=torch.__version__, when=time.strftime("%Y-%m-%d %H:%M"), per_run=per, **fam)
    (RES / "final").mkdir(parents=True, exist_ok=True)
    (RES / "final" / "timing.json").write_text(json.dumps(res, indent=1))
    for f in FR["families"]:
        print(f, {m: f"{fam[f][m]['s_per_volume'] * 1e3:.1f} ms" for m in ("fp32", "amp")})


if __name__ == "__main__":
    main()
