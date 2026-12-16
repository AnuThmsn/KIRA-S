"""Train the published-DNN baselines for the DNN benchmark (results/dnn_bench/README.md): train.py unchanged, with
build_model swapped so that the two U-Nets (Luciw, QTMnet; code/baselines.py UNet3D) pad each spatial axis to a multiple of
4 (edge replication) and crop the output back. Needed because the 6 x 48 x 48 training slabs would pool z 6 -> 3 -> 1 and
break the skip connections; the 24 x 64 x 64 test volumes need no padding. Weights, loss, output bounds and state_dict keys
are those of baselines.UNet3D. Kim's H-CNN (no pooling) is built by baselines.build unchanged.
Usage: python code/train_dnn_bench.py configs/<kim3|luciw3|qtmnet3>_bench.yaml [--smoke] [--max-epochs N]"""
import envguard  # noqa: F401  (must be first)

import sys

import torch
import torch.nn.functional as F

import baselines as BL
import physics as ph
import train as T

MULT = 4


class UNet3DPad(BL.UNet3D):
    """baselines.UNet3D with replicate padding to a multiple of 4 per spatial axis, output cropped back."""

    def forward(self, x: dict) -> dict:
        p = BL.pwi_channels(x)
        sh = p.shape[2:]
        pads, crop = [], []
        for s in sh:
            n = (-s) % MULT
            crop.append(slice(n // 2, n // 2 + s))
        for s in reversed(sh):
            n = (-s) % MULT
            pads += [n // 2, n - n // 2]
        if any(pads):
            p = F.pad(p, pads, mode="replicate")
        e1 = self.e1(p)
        e2 = self.e2(F.max_pool3d(e1, 2))
        m = self.cbam(self.mid(F.max_pool3d(e2, 2)))
        d2 = self.d2(torch.cat([self.u2(m), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        o = self.out(d1)[:, :, crop[0], crop[1], crop[2]]
        return BL.heads(o)


def build(kind: str, cfg: dict) -> torch.nn.Module:
    K = len(ph.PHYS[cfg["train"]["plds"]])
    if kind == "luciw":
        return UNet3DPad(K, (8, 16, 32), drop=0.1)
    if kind == "qtmnet":
        return UNet3DPad(K, (12, 24, 48), cbam=True)
    return BL.build(kind, cfg)


_orig_build = T.build_model


def build_model(cfg: dict):
    kind = cfg["train"].get("model", "kira")
    if kind in ("kim", "luciw", "qtmnet"):
        return build(kind, cfg).cuda()
    return _orig_build(cfg)


T.build_model = build_model

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args()
    sys.exit(T.run(a.config, a.smoke, a.overfit, a.max_epochs))
