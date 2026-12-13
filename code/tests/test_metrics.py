"""Metric tests: Lin's CCC against a hand-computed example; sufficient-statistics path; TOST sanity."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import numpy as np  # noqa: E402

import metrics as M  # noqa: E402


def test_ccc_hand_example():
    # truth y = [1, 2, 3, 4], prediction p = [2, 2, 4, 5]
    # means: mp = 13/4 = 3.25, my = 2.5
    # population variances: vp = (1.5625 + 1.5625 + 0.5625 + 3.0625)/4 = 6.75/4 = 1.6875
    #                       vy = (2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25
    # cov = ((-1.25)(-1.5) + (-1.25)(-0.5) + (0.75)(0.5) + (1.75)(1.5))/4 = (1.875 + 0.625 + 0.375 + 2.625)/4 = 1.375
    # CCC = 2 * 1.375 / (1.6875 + 1.25 + 0.75^2) = 2.75 / 3.5 = 0.785714...
    p, y = np.array([2, 2, 4, 5.0]), np.array([1, 2, 3, 4.0])
    hand = 2.75 / 3.5
    assert abs(M.ccc(p, y) - hand) < 1e-12
    s = M.suff(p, y, np.ones(4, bool))
    r = M.from_suff(s)
    assert abs(r["ccc"] - hand) < 1e-12
    assert abs(r["mae"] - 0.75) < 1e-12 and abs(r["rmse"] - np.sqrt(0.75)) < 1e-12 and abs(r["bias"] - 0.75) < 1e-12
    print(f"  CCC hand example: {hand:.6f}; function {M.ccc(p, y):.6f}; from sufficient stats {r['ccc']:.6f}")


def test_tost():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 1, 300)
    r = M.tost_paired(x + rng.normal(0, 0.1, 300), x, margin=0.1)
    assert r["verdict"] == "equivalent"
    r = M.tost_paired(x + 1, x, margin=0.1)
    assert r["verdict"] == "not shown equivalent"
    print("  TOST sanity: passed")


if __name__ == "__main__":
    test_ccc_hand_example()
    test_tost()
    print("ALL METRIC TESTS PASSED")
