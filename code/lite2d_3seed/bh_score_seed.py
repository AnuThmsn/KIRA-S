"""Bench-H scoring of lite2d_3 seeds 2 / 3 on the fixed voxel subset (results/lite2d_3seed/README.md, "Bench-H on 3 seeds").
Same code path as code/bench_h/score.py (unchanged; its stats_of / strata3 and bh_common iterators are reused), with the
LK2D checkpoint swapped for the seed's. Reproduction check: full-set pooled RMSE / MAE vs the seed's own test evaluation
(results/<run>/eval), within 0.5 %. Once per run (refuses if present).
Output: results/lite2d_3seed/bench_h/<run>.npz (+ .json)
Usage: python code/lite2d_3seed/bh_score_seed.py lite2d_3_s2"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench_h"))
import bh_common as H  # noqa: E402,I001  (envguard first)

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_sets as es  # noqa: E402
import score as SC  # noqa: E402
import sig_eval as SE  # noqa: E402

OUT = H.ROOT / "results" / "lite2d_3seed" / "bench_h"


def main(run):
    import eval_lite2d as EL
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / f"{run}.npz").exists():
        raise SystemExit("already scored")
    torch.backends.cudnn.benchmark = True
    m = EL.lk2d_method(run)
    pred = lambda db, slab, sub: m.predict(es.model_inputs(SE.floored(db, 3) if slab else db, m.plds))  # noqa: E731
    sub_main, sub_slab = H.load_subset()
    acc, t0 = {}, time.time()
    with torch.no_grad():
        for p, db in H.iter_main(None):
            sub = H.subset_mask(db, sub_main[p])
            for k, v in SC.stats_of(pred(db, False, sub), db, sub, True).items():
                acc.setdefault(f"main_{k}", []).append(v)
        print(f"test_main ({time.time() - t0:.0f} s)", flush=True)
        for lv in H.LEVELS:
            for p, db in H.iter_slab(lv, None):
                sub = H.subset_mask(db, sub_slab[p])
                for k, v in SC.stats_of(pred(db, True, sub), db, sub, True).items():
                    acc.setdefault(f"slab{lv}_{k}", []).append(v)
            print(f"slab {lv} ({time.time() - t0:.0f} s)", flush=True)
    arr = {k: np.stack(v, axis=1) for k, v in acc.items()}
    np.savez_compressed(OUT / f"{run}.npz", **arr)
    zm = np.load(H.ROOT / "results" / run / "eval" / "test_main_stats.npz")["stats_LK2D"][:, :, 0]
    zs = np.load(H.ROOT / "results" / run / "eval" / "test_snr_slab_stats.npz")
    chk = {"test_main": SC.rel_check(arr["main_full"], zm)}
    for lv in H.LEVELS:
        chk[lv] = SC.rel_check(arr[f"slab{lv}_full"], zs[f"{lv}|LK2D"][:, :, 0])
    worst = max(max(v["rmse"] + v["mae"]) for v in chk.values())
    res = dict(run=run, seconds=time.time() - t0, params=sum(q.numel() for q in m.net.parameters()),
               reproduction_check=dict(max_rel_diff=worst, within_0p5pct=worst <= 0.005, detail=chk))
    (OUT / f"{run}.json").write_text(json.dumps(res, indent=1))
    print(run, "repro max rel diff", worst, flush=True)
    if worst > 0.005:
        print("REPRODUCTION CHECK FAILED (> 0.5 %)", flush=True)
        sys.exit(4)


if __name__ == "__main__":
    main(sys.argv[1])
