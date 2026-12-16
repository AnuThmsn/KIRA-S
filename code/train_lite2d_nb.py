"""Train LK2D-NB (KIRA-Lite-2D without a noise input): train.py unchanged, build_model swapped for
model_lite2d_nb.KiraLite2DNB when the config has arch.lite2d_nb: true (as train_lite2d.py does for KiraLite2D).
Same resume, checkpoints (checkpoints/<name>/), logs, seed, budget, early stopping and selection as lite2d_3.
Usage: python code/train_lite2d_nb.py configs/lite2d_nb_3.yaml [--smoke] [--max-epochs N]"""
import envguard  # noqa: F401  (must be first)

import sys

import model_lite2d_nb as NB
import train as T
import train_lite2d as TL

_prev = T.build_model          # train_lite2d's (KiraLite2D for arch.lite2d), itself wrapping train.py's


def build_model(cfg: dict):
    if cfg.get("arch", {}).get("lite2d_nb"):
        return NB.KiraLite2DNB(cfg).cuda()
    return _prev(cfg)


T.build_model = build_model
del TL

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args()
    sys.exit(T.run(a.config, a.smoke, a.overfit, a.max_epochs))
