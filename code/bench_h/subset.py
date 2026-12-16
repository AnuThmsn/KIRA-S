"""Bench-H voxel subset (README "Voxel subset"; fixed before any method is scored; depends only on the masks).
test_main: 1,000 base voxels per patch (300 patches). test_snr_slab: 3,334 base voxels in each of the first 10 patches and
3,333 in the other 20 (100,000), the same positions at every level (base masks checked equal across levels).
numpy default_rng(20261216): first the test_main stream (patch order), then the slab stream.
Output: results/bench_h/subset_idx.npz (main [300, 1000], slab [30, 3334], flat Z*Y*X indices, -1 = padding).
Usage: python code/bench_h/subset.py"""
import bh_common as H  # noqa: I001

import numpy as np
import torch


def main():
    if H.SUBSET.exists():
        raise SystemExit("subset exists (fixed): refusing to overwrite")
    rng = np.random.default_rng(20261216)
    main_idx = []
    for p, db in H.iter_main():
        cand = torch.nonzero(H.base_mask(db)[0].reshape(-1))[:, 0].cpu().numpy()
        main_idx.append(np.sort(rng.choice(cand, 1000, replace=False)))
    main_idx = np.stack(main_idx)
    ref = {p: H.base_mask(db)[0].reshape(-1).cpu().numpy() for p, db in H.iter_slab("10")}
    for lv in H.LEVELS:
        for p, db in H.iter_slab(lv):
            assert np.array_equal(H.base_mask(db)[0].reshape(-1).cpu().numpy(), ref[p]), (lv, p)
    slab = -np.ones((len(ref), 3334), dtype=np.int64)
    for p in range(len(ref)):
        k = 3334 if p < 10 else 3333
        slab[p, :k] = np.sort(rng.choice(np.nonzero(ref[p])[0], k, replace=False))
    np.savez(H.SUBSET, main=main_idx, slab=slab, seed=20261216)
    print("test_main", main_idx.shape, "slab", slab.shape, "slab voxels", int((slab >= 0).sum()))


if __name__ == "__main__":
    main()
