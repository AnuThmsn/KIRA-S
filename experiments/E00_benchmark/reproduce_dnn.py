"""Stage 0 reproduction check: evaluate every saved s7 DNN on the benchmark grid at SNR 10 and 15 and compare with
the target table's DNN row. Writes experiments/E00_benchmark/reproduce_dnn.json/.md."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
import envguard  # noqa: E402,F401  (redirects caches to D:)

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, str(HERE))
import bench as B  # noqa: E402

W = ROOT / "data" / "benchmark" / "s7_saved_weights"
TABLE_DNN = {10: dict(CBF_RMSE=4.1092, CBF_MAE=3.2233, CBF_CCC=0.9895, ATT_RMSE=0.3583, ATT_MAE=0.2333, ATT_CCC=0.8610),
             15: dict(CBF_RMSE=3.2821, CBF_MAE=2.4624, CBF_CCC=0.9936, ATT_RMSE=0.3090, ATT_MAE=0.2028, ATT_CCC=0.8987)}


def mlp(sd):
    ws = [v for k, v in sd.items() if k.endswith("weight")]
    layers = []
    for i, w in enumerate(ws):
        layers.append(nn.Linear(w.shape[1], w.shape[0]))
        if i < len(ws) - 1:
            layers.append(nn.ELU())
    net = nn.Sequential(*layers)
    net.load_state_dict({k.replace("backbone.", ""): v for k, v in sd.items()})
    return net.eval()


def predict(path, X, xm, xs, ym, ys, lo, hi):
    net = mlp(torch.load(path, map_location="cpu", weights_only=True))
    with torch.no_grad():
        z = net(torch.tensor(((X - xm) / xs).astype(np.float32))).squeeze(-1).numpy()
    return np.clip(z * ys + ym, lo, hi)


def main():
    sets, cbf, att = B.grid_test_sets(123)
    g = W / "exp g-h"
    xm_g, xs_g = np.load(g / "X_mean.npy"), np.load(g / "X_std.npy")
    cy, ay = np.load(g / "CBF_y_mean_std.npy"), np.load(g / "ATT_y_mean_std (2).npy")
    v3 = W / "version 3"
    xm_3, xs_3 = np.load(v3 / "X_mean (1).npy"), np.load(v3 / "X_std (1).npy")
    cands = {"exp g-h: CBF_G + ATT_G": (g / "CBF_G_best.pth", g / "ATT_G_best.pth", xm_g, xs_g, cy, ay),
             "exp g-h: CBF_I_robust + ATT_I_robust": (g / "CBF_I_robust_best.pth", g / "ATT_I_robust_best (1).pth", xm_g, xs_g, cy, ay),
             # version 3: target standardisation not saved; U(0,100) / U(0.5,3) training targets give these values
             "version 3: CBF_best + ATT_best (y stats assumed = exp g-h)": (v3 / "CBF_best.pth", v3 / "ATT_best.pth", xm_3, xs_3, cy, ay)}
    res, L = {}, ["# Stage 0: saved s7 DNNs on the benchmark grid (seed 123) vs the target table's DNN row", "",
                  "| Weights | SNR | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE | ATT MAE | ATT CCC |", "|---|---|---|---|---|---|---|---|"]
    for snr in (10, 15):
        t = TABLE_DNN[snr]
        L.append(f"| **table DNN** | {snr} | {t['CBF_RMSE']} | {t['CBF_MAE']} | {t['CBF_CCC']} | {t['ATT_RMSE']} | {t['ATT_MAE']} | {t['ATT_CCC']} |")
        for name, (pc, pa, xm, xs, cys, ays) in cands.items():
            X = sets[float(snr)]
            mc = B.calc_metrics(cbf, predict(pc, X, xm, xs, cys[0], cys[1], B.CBF_MIN, B.CBF_MAX))
            ma = B.calc_metrics(att, predict(pa, X, xm, xs, ays[0], ays[1], B.ATT_MIN, B.ATT_MAX))
            res[f"{name}|{snr}"] = dict(cbf=mc, att=ma)
            L.append(f"| {name} | {snr} | {mc['RMSE']:.4f} | {mc['MAE']:.4f} | {mc['CCC']:.4f} | {ma['RMSE']:.4f} | {ma['MAE']:.4f} | {ma['CCC']:.4f} |")
    (HERE / "reproduce_dnn.md").write_text("\n".join(L), encoding="utf-8")
    (HERE / "reproduce_dnn.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
