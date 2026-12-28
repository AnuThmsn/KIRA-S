"""kim-explore Experiment 1 (EXPLORATORY): published H-CNN weights (external/ASL_CNN, commit e957fa4) -> KimHCNNPaper (PyTorch).

  extract : read the TF object checkpoint once with the installed TensorFlow (CPU only, read-only) and save the arrays to
            results/kim_explore/exp1/official_weights.npz (refuses to overwrite)
  verify  : independent NumPy forward pass of the Keras graph (utils/model.py _conv3d_staged_model: valid Conv3D 3x3x3 7->45,
            two 1x1x1 45->45 -> head y; three more 1x1x1 -> head output; ReLU everywhere) vs KimHCNNPaper.trunk(pad=False),
            on random inputs; PASS if max |difference| < 1e-5 (both heads). Output results/kim_explore/exp1/verify.json

Layer order: the checkpoint's layer_with_weights-i follow Keras 2 model.layers (descending depth, ties by traversal order of
outputs=[y, output]): 0 = 3x3x3 conv, 1-5 = the five 45->45 convs in graph order, 6 = y (shallow head: ATT, ms),
7 = output (deep head: CBF, mL/100 g/min). Official code: MRI-DK.py types = ['ATT','CBF']; model.fit(data, [label[..., :1],
label[..., 1:]]) with outputs [y, output].
Axes: TF data are (x, y, z, C) of the NIfTI; torch tensors here are [B, C, z, y, x]; kernel k[a(x), b(y), c(z), ci, co] ->
weight[co, ci, c, b, a] = k.transpose(4, 3, 2, 1, 0).
Usage: python code/kim_explore/exp1_official.py extract|verify"""
import json
import os
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT / "code" / "kim_compare"))
OUT = WT / "results" / "kim_explore" / "exp1"
CKPT = WT.parent / "external" / "ASL_CNN" / "Trained_Weights" / "7-6PLDs-conv3d_staged-patch_3-base_1.weights"
NAMES = ["conv0", "c1", "c2", "c3", "c4", "c5", "y_att", "out_cbf"]


def extract():
    dst = OUT / "official_weights.npz"
    if dst.exists():
        raise SystemExit(f"{dst} exists: refusing to overwrite")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""          # TF must not touch the GPU (training runs there)
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import numpy as np
    import tensorflow as tf
    r = tf.train.load_checkpoint(str(CKPT))
    arr = {}
    for i, n in enumerate(NAMES):
        arr[f"{n}_kernel"] = r.get_tensor(f"layer_with_weights-{i}/kernel/.ATTRIBUTES/VARIABLE_VALUE").astype(np.float32)
        arr[f"{n}_bias"] = r.get_tensor(f"layer_with_weights-{i}/bias/.ATTRIBUTES/VARIABLE_VALUE").astype(np.float32)
    n = sum(v.size for v in arr.values())
    assert n == 18992, n
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **arr, source=str(CKPT.name), commit="e957fa4")
    print(f"saved {dst.name}: {n} parameters; shapes", {k: v.shape for k, v in arr.items()})


def load_into(model, w):
    """Copy the official arrays into a KimHCNNPaper(K=6, timing_channel=True)."""
    import torch
    mods = [model.c1, model.c2, model.c3, model.c4, model.c5, model.c6, model.att_out, model.cbf_out]
    with torch.no_grad():
        for n, m in zip(NAMES, mods):
            k = torch.from_numpy(w[f"{n}_kernel"].transpose(4, 3, 2, 1, 0).copy())
            assert tuple(m.weight.shape) == tuple(k.shape), (n, m.weight.shape, k.shape)
            m.weight.copy_(k)
            m.bias.copy_(torch.from_numpy(w[f"{n}_bias"]))
    return model


def official_model(device="cpu"):
    import numpy as np
    import kim_hcnn as KH
    w = np.load(OUT / "official_weights.npz")
    m = KH.KimHCNNPaper(K=6, timing_channel=True, whiten_mean=1.0, target="raw")
    return load_into(m, w).to(device).eval()


def numpy_forward(x, w):
    """x: (N, X, Y, Z, 7) NDHWC as Keras. Returns (att, cbf), each (N, X-2, Y-2, Z-2)."""
    import numpy as np
    k0 = w["conv0_kernel"]
    N, X, Y, Z, _ = x.shape
    h = np.zeros((N, X - 2, Y - 2, Z - 2, k0.shape[-1]), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                h += np.einsum("nxyzi,io->nxyzo", x[:, a:a + X - 2, b:b + Y - 2, c:c + Z - 2, :].astype(np.float64),
                               k0[a, b, c].astype(np.float64))
    relu = lambda v: np.maximum(v, 0.0)  # noqa: E731
    dense = lambda v, n: v @ w[f"{n}_kernel"][0, 0, 0].astype(np.float64) + w[f"{n}_bias"].astype(np.float64)  # noqa: E731
    h = relu(h + w["conv0_bias"])
    h = relu(dense(relu(dense(h, "c1")), "c2"))
    y = relu(dense(h, "y_att"))
    g = relu(dense(relu(dense(relu(dense(h, "c3")), "c4")), "c5"))
    o = relu(dense(g, "out_cbf"))
    return y[..., 0], o[..., 0]


def torch64_trunk(m, p):
    """KimHCNNPaper.trunk(pad=False) with the converted modules' weights, in float64 (no autocast/fp32 cast)."""
    import torch.nn.functional as F
    c = lambda mod, h: F.conv3d(h, mod.weight.double(), mod.bias.double())  # noqa: E731
    h = F.relu(c(m.c1, p))
    h = F.relu(c(m.c3, F.relu(c(m.c2, h))))
    att = F.relu(c(m.att_out, h))
    g = F.relu(c(m.c6, F.relu(c(m.c5, F.relu(c(m.c4, h))))))
    return att, F.relu(c(m.cbf_out, g))


def verify():
    import numpy as np
    import torch
    w = np.load(OUT / "official_weights.npz")
    m = official_model("cpu")
    rng = np.random.default_rng(20261228)
    res = []
    for trial, scale in enumerate((0.5, 1.0, 3.0)):
        x = (rng.standard_normal((2, 9, 8, 7, 7)) * scale).astype(np.float32)        # (N, x, y, z, C)
        ya, yc = numpy_forward(x, w)
        xt = torch.from_numpy(x.transpose(0, 4, 3, 2, 1).copy())                     # [N, C, z, y, x]
        with torch.no_grad():
            ta, tc = torch64_trunk(m, xt.double())                                  # converted layers, float64
            fa, fc = m.trunk(xt, pad=False)                                         # deployed fp32 path (information)
        bk = lambda t: t[:, 0].double().numpy().transpose(0, 3, 2, 1)  # noqa: E731
        ta, tc, fa, fc = bk(ta), bk(tc), bk(fa), bk(fc)
        d = dict(trial=trial, input_sd=scale, max_abs_diff_att=float(np.abs(ta - ya).max()),
                 max_abs_diff_cbf=float(np.abs(tc - yc).max()),
                 fp32_rel_diff_att=float(np.abs(fa - ya).max() / max(1e-12, np.abs(ya).max())),
                 fp32_rel_diff_cbf=float(np.abs(fc - yc).max() / max(1e-12, np.abs(yc).max())),
                 att_range=[float(ya.min()), float(ya.max())],
                 cbf_range=[float(yc.min()), float(yc.max())], frac_nonzero_att=float((ya > 0).mean()),
                 frac_nonzero_cbf=float((yc > 0).mean()))
        res.append(d)
        print(d)
    mx = max(max(d["max_abs_diff_att"], d["max_abs_diff_cbf"]) for d in res)
    out = dict(label="EXPLORATORY (post-hoc), Experiment 1 conversion check", threshold=1e-5, max_abs_diff=mx,
               verdict="PASS" if mx < 1e-5 else "FAIL", compared="NumPy float64 Keras graph vs converted PyTorch layers in float64; fp32_rel_diff_* = deployed fp32 trunk, information only", trials=res, params=sum(p.numel() for p in m.parameters()))
    (OUT / "verify.json").write_text(json.dumps(out, indent=1))
    print("verdict", out["verdict"], "max |diff|", mx)


if __name__ == "__main__":
    {"extract": extract, "verify": verify}[sys.argv[1]]()
