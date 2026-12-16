"""Training-step benchmark for the DNN benchmark (results/dnn_bench/): bench_train.py unchanged, with build_model swapped as
in train_dnn_bench.py and the output folder moved to results/dnn_bench/bench/. Writes no checkpoints.
Usage: python code/bench_dnn.py <config.yaml> <n_steps> [--unsync M] [--tag NAME]"""
import envguard  # noqa: F401  (must be first)

import sys

import train_dnn_bench  # noqa: F401  (swaps train.build_model)
import bench_train as BT
from envguard import KIRA_ROOT

BT.OUT = KIRA_ROOT / "results" / "dnn_bench" / "bench"

if __name__ == "__main__":
    sys.exit(BT.main())
