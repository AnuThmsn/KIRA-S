"""Train KIRA-Lite-2D: train.py unchanged, with build_model swapped for model_lite2d.KiraLite2D when the config has
arch.lite2d: true (otherwise train.py's own build_model). Same resume, checkpoints (checkpoints/<name>/), logs and exit codes.
Usage: python code/train_lite2d.py configs/lite2d_3.yaml [--smoke] [--max-epochs N]
Env LK2D_ATTN (optional) overrides arch.attn (used by the benchmark only)."""
import envguard  # noqa: F401  (must be first)

import os
import sys

import model_lite2d as L
import train as T

_orig_build = T.build_model


def build_model(cfg: dict):
    a = cfg.get("arch", {})
    if a.get("lite2d"):
        if os.environ.get("LK2D_ATTN"):
            cfg["arch"]["attn"] = os.environ["LK2D_ATTN"]
        return L.KiraLite2D(cfg).cuda()
    return _orig_build(cfg)


T.build_model = build_model

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args()
    sys.exit(T.run(a.config, a.smoke, a.overfit, a.max_epochs))
