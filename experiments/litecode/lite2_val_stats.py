"""KIRA-Lite L2 val point-statistic check: lite_val_stats.py (unchanged; same rule, outputs val_point_stats.json / .md)
with the model class swapped for lite2_model.KiraLite2. For cbf_space = log1p (E124) the statistics are on log(CBF + 1):
(a) mixture mean sum w (exp(m + v/2) - 1) (= o['cbf']), (b) exp(mixture median) - 1, (c) exp(sum w m) - 1.
Usage: python experiments/litecode/lite2_val_stats.py E124_log1p_mix"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

import lite_val_stats as VS  # noqa: E402  (adds the e7code path)
import e7lib as E  # noqa: E402
import lite2_model as L2M  # noqa: E402

LM.KiraLite = L2M.KiraLite2
_ps = VS.point_stats


def point_stats_1p(o, iters=60):
    p = _ps(o, iters)                       # same bisection, in the mixture's own space (log(CBF + 1) here)
    return dict(a=o["cbf"], b=(p["b"] - 1.0).clamp(min=0.0), c=(p["c"] - 1.0).clamp(min=0.0))


if __name__ == "__main__":
    cfg = E.load_cfg((E.EXP / sys.argv[1]).resolve())
    if cfg.get("model", {}).get("cbf_space") == "log1p":
        VS.point_stats = point_stats_1p
    VS.main()
