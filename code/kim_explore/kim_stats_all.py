"""kim-explore (EXPLORATORY): H-CNN-ALL whitening mean, the identical procedure of code/kim_compare/kim_stats.py with only the PLD
list changed to setting ALL (plds_base = 1.525 / 2.025 / 2.525 / 3.025 s). kim_stats.py is imported, not edited.
Output: results/kim_explore/train_stats_all.json (refuses to overwrite). Usage: python code/kim_explore/kim_stats_all.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kim_compare"))
import kim_stats as KS  # noqa: E402

import config  # noqa: E402

WT = Path(__file__).resolve().parents[2]
OUT = WT / "results" / "kim_explore" / "train_stats_all.json"
_load = config.load


def load_all(path):
    cfg = _load(path)
    cfg["train"]["plds"] = "plds_base"          # the only change: setting ALL
    return cfg


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: refusing to overwrite")
    KS.OUT = OUT
    KS.config.load = load_all
    KS.main()
