"""Test one LK2D-NB seed run once (results/lite2d_nb_3seed/README.md "Testing"): code/eval_lite2d_nb.py's main() unchanged,
with its module-level RUN set to the seed's run (config configs/<run>.yaml, checkpoint checkpoints/<run>/best.pt, outputs
results/<run>/eval/; refuses if already evaluated or not finished).
Usage: python code/lite2d_nb_3seed/eval_nb_seed.py lite2d_nb_3_s2"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

import eval_lite2d_nb as E  # noqa: E402

if __name__ == "__main__":
    run = sys.argv[1]
    assert run.startswith("lite2d_nb_3_s"), "seed runs only; lite2d_nb_3 is not re-tested"
    E.RUN = run
    sys.argv = [sys.argv[0]]
    E.main()
