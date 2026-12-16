"""KIRA-Lite L2 test evaluation: lite_eval.py (unchanged) with the model class swapped for lite2_model.KiraLite2, so
config model options (cbf_space) are honoured. Same protocol, outputs and once-only rule as lite_eval.
Usage: python experiments/litecode/lite2_eval.py E123_point_loss"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

import lite2_model as L2M  # noqa: E402

LM.KiraLite = L2M.KiraLite2
import lite_eval  # noqa: E402

if __name__ == "__main__":
    lite_eval.main()
