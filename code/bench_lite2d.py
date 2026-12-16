"""Training-step benchmark / profiler for KIRA-Lite-2D (and kira3_fix as the reference): bench_train.py unchanged, with
build_model swapped as in train_lite2d.py and the output folder moved to results/lite2d_3/bench/.
Usage: python code/bench_lite2d.py <config.yaml> <n_steps> [--profile N] [--unsync M] [--tag NAME]
       (LK2D attention variant: env LK2D_ATTN = einsum | pad4 | sdpa | bcast)"""
import envguard  # noqa: F401  (must be first)

import sys

import train_lite2d  # noqa: F401  (swaps train.build_model)
import bench_train as BT
from envguard import KIRA_ROOT

BT.OUT = KIRA_ROOT / "results" / "lite2d_3" / "bench"

if __name__ == "__main__":
    sys.exit(BT.main())
