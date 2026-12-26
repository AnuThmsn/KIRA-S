"""Train a Kim H-CNN run (results/kim_compare/README.md): train.py unchanged; in this process only, build_model returns
kim_hcnn.KimHCNNPaper for arch.kim_paper, and baselines.loss (which train.py calls for non-kira models) is wrapped to use the
official Kim loss for train.model == "kim_paper". baselines.py is not edited. Same resume, checkpoints (checkpoints/<name>/),
logs, seed, budget, early stopping and selection as lite2d_nb_3.
Usage: python code/kim_compare/train_kim.py configs/kim_compare/<run>.yaml [--max-epochs N] [--smoke]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines  # noqa: E402,I001
import kim_hcnn as KH  # noqa: E402
import physics as ph  # noqa: E402
import train as T  # noqa: E402

_prev_build, _prev_loss = T.build_model, baselines.loss
_CFG = {}


def build_kim(cfg: dict):
    a = cfg["arch"]
    return KH.KimHCNNPaper(K=len(ph.PHYS[cfg["train"]["plds"]]), whiten_mean=a["kim_whiten_mean"], target=a["kim_target"],
                           bias_init=a.get("kim_bias_init"), pv_input=bool(a.get("kim_pv_input", False)))


def build_model(cfg: dict):
    if cfg.get("arch", {}).get("kim_paper"):
        _CFG.update(cfg["arch"])
        return build_kim(cfg).cuda()
    return _prev_build(cfg)


def loss(o, batch, x, kind):
    if kind == "kim_paper":
        return KH.loss(o, batch, _CFG["kim_target"], _CFG.get("kim_att_limit_s", 3.025))
    return _prev_loss(o, batch, x, kind)


T.build_model = build_model
baselines.loss = loss

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args()
    sys.exit(T.run(str(Path(a.config).resolve()), a.smoke, False, a.max_epochs))
