"""E75: a second, disjoint pool of 2,000,000 training truths -> data/signal/train_b (frozen; refuses to overwrite).
Same generator as data/signal/train (sig_data.voxel_pool: brain voxels of fresh KIRA phantoms, <= 2,000 per phantom,
store-precision truths); phantom seeds start at 7,050,000 (train used 7,000,000-7,000,999; val 7,100,000+,
test_signal 7,200,000+, test_snr_signal 7,300,000+), so no phantom is shared with any existing set.
Usage: python experiments/E75_data2x/make_train_b.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "signal"))
import sig_common as sc  # noqa: E402,I001  (envguard first)

import time  # noqa: E402

import diskguard  # noqa: E402
import kira_sim as ks  # noqa: E402
import sig_data as SD  # noqa: E402

SEED0 = 7_050_000


def main():
    d = sc.DATA / "train_b"
    if (d / "manifest.json").exists():
        print("train_b exists (frozen)")
        return
    diskguard.check("train_b")
    t0 = time.time()
    sim = ks.KiraSim(sc.base_cfg())
    t = SD.voxel_pool(sim, 2_000_000, SEED0)
    n_ph = t.pop("n_phantoms")
    SD.write_signal_set("train_b", t, dict(seed=SEED0, noise="drawn on the fly", n_phantoms=n_ph,
                                            note="E75 extra training truths; phantom seeds disjoint from every other set"))
    print(f"train_b: {t['cbf'].numel():,} truths from {n_ph} phantoms in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
