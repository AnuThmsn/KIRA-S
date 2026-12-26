"""Train a KIRA-NB simplification variant (PREREG Amendment 7): train.py unchanged; in this process only, build_model returns
model_nbs.KiraLite2DNBS when the config has arch.nbs: true (otherwise train_lite2d_nb's / train.py's builder). Same resume,
checkpoints (checkpoints/<name>/), logs, seed, budget, early stopping and selection as lite2d_nb_3.
Usage: python code/kim_compare/train_nbs.py <absolute config path> [--smoke] [--max-epochs N]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lite2d_nb as TNB  # noqa: E402,I001  (installs the KIRA-NB builder)
import model_nbs as S  # noqa: E402
import train as T  # noqa: E402

_prev = T.build_model


def build_model(cfg: dict):
    if cfg.get("arch", {}).get("nbs"):
        return S.KiraLite2DNBS(cfg).cuda()
    return _prev(cfg)


T.build_model = build_model
del TNB

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args()
    sys.exit(T.run(a.config, a.smoke, False, a.max_epochs))
