"""DNN-G (saved s7 weights) on the benchmark validation set (rng 99), all / SNR 10 / SNR 15 subsets: the val-side
reference for selecting experiments (no test data). Writes experiments/E00_benchmark/dnn_g_val.json."""
import bmlib as BL  # noqa: I001

import json

import numpy as np

import bm_eval as BE


def main():
    v = BL.load_set("val", "cpu")
    X, snr, c, a = v["X"].numpy(), v["snr"].numpy(), v["cbf"].numpy(), v["att"].numpy()
    pc, pa = BE.dnn_g()(X)
    out = {}
    for tag, m in (("all", np.ones_like(snr, bool)), ("snr10", snr == 10), ("snr15", snr == 15)):
        out[tag] = dict(n=int(m.sum()), CBF=BL.B.calc_metrics(c[m], pc[m]), ATT=BL.B.calc_metrics(a[m], pa[m]))
    (BL.EXP / "E00_benchmark" / "dnn_g_val.json").write_text(json.dumps(out, indent=1))
    for t, r in out.items():
        print(t, r["n"], "CBF rmse %.4f mae %.4f | ATT rmse %.4f mae %.4f" % (r["CBF"]["RMSE"], r["CBF"]["MAE"], r["ATT"]["RMSE"], r["ATT"]["MAE"]))


if __name__ == "__main__":
    main()
