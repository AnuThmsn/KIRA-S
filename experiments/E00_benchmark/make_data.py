"""Regenerate the s7 benchmark train / val / random-test sets exactly as the notebook does (seeds 42 / 99 / 7) and
check that the train-set normalisation equals the saved exp g-h X_mean / X_std. Writes data/benchmark/sets/*.npz once."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
import envguard  # noqa: E402,F401

import hashlib  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(HERE))
import bench as B  # noqa: E402

OUT = ROOT / "data" / "benchmark" / "sets"
G = ROOT / "data" / "benchmark" / "s7_saved_weights" / "exp g-h"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {}
    for name, n, seed in (("train", 1_000_000, 42), ("val", 100_000, 99), ("test_random", 100_000, 7)):
        X, Y, snr = B.generate_data(n, np.random.default_rng(seed))
        p = OUT / f"{name}.npz"
        if p.exists():
            with np.load(p) as z:
                assert np.array_equal(z["X"], X) and np.array_equal(z["Y"], Y), f"{p} differs from regeneration"
        else:
            np.savez(p, X=X, Y=Y, snr=snr)
        rep[name] = dict(n=n, seed=seed, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        if name == "train":
            xm = X.mean(axis=0, keepdims=True).astype(np.float32)
            xs = X.std(axis=0, keepdims=True).astype(np.float32) + 1e-8
            cm, cs = float(Y[:, 0].mean()), float(Y[:, 0].std())
            am, as_ = float(Y[:, 1].mean()), float(Y[:, 1].std())
            sm, ss = np.load(G / "X_mean.npy"), np.load(G / "X_std.npy")
            rep["norm_check"] = dict(X_mean=xm.ravel().tolist(), saved_X_mean=sm.ravel().tolist(),
                                     X_std=xs.ravel().tolist(), saved_X_std=ss.ravel().tolist(),
                                     max_abs_diff_mean=float(np.abs(xm - sm).max()), max_abs_diff_std=float(np.abs(xs - ss).max()),
                                     cbf_mean_std=[cm, cs], saved_cbf=np.load(G / "CBF_y_mean_std.npy").tolist(),
                                     att_mean_std=[am, as_], saved_att=np.load(G / "ATT_y_mean_std (2).npy").tolist())
    (OUT / "manifest.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["norm_check"], indent=1))


if __name__ == "__main__":
    main()
