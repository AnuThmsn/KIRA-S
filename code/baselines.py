"""Learned baselines (brief v2, 7b), re-implemented from the papers (no public code used).

Input for all: PWIs as channels, ΔM/M0 = ybar_norm / m0rel (x100), one copy per PLD set (K = 3 or 6).
- Kim H-CNN (MRM 2023): 3x3x3 input conv + 1x1 fully connected layers; ATT network first, then a CBF
  network fed the PWIs and the predicted ATT. ~19k params. RMSE loss (as in the paper).
- Luciw 3D U-Net (MRM 2022): ~89k params, MC dropout (50 passes here; the paper used 500). L1 loss.
- QTMnet-style: 3D U-Net with CBAM at the bottleneck, no batch norm, ~200k params. Outputs CBF and ATT;
  predicting ATT is our adaptation. L1 loss.
Outputs are bounded: CBF = 200 sigmoid(.), ATT = 0.1 + 4 sigmoid(.).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CBF_S, ATT_S = 60.0, 1.5


def pwi_channels(x: dict) -> torch.Tensor:
    return 100.0 * x["ybar"].float() / x["m0rel"][:, None].clamp(min=0.05)


def heads(o: torch.Tensor) -> dict:
    return dict(cbf=200.0 * torch.sigmoid(o[:, 0].float()), att=0.1 + 4.0 * torch.sigmoid(o[:, 1].float()))


class KimHCNN(nn.Module):
    def __init__(self, K: int, h: int = 32):
        super().__init__()
        def net(cin):
            return nn.Sequential(nn.Conv3d(cin, h, 3, padding=1, padding_mode="replicate"), nn.ReLU(),
                                 nn.Conv3d(h, 2 * h, 1), nn.ReLU(), nn.Conv3d(2 * h, h, 1), nn.ReLU(),
                                 nn.Conv3d(h, 1, 1))
        self.att_net, self.cbf_net = net(K), net(K + 1)

    def forward(self, x: dict) -> dict:
        p = pwi_channels(x)
        a = self.att_net(p)
        att = 0.1 + 4.0 * torch.sigmoid(a[:, 0].float())
        c = self.cbf_net(torch.cat([p, (att[:, None] / ATT_S).to(p.dtype)], 1))
        return dict(cbf=200.0 * torch.sigmoid(c[:, 0].float()), att=att)


def _block(cin, cout, drop=0.0):
    layers = [nn.Conv3d(cin, cout, 3, padding=1, padding_mode="replicate"), nn.ReLU(),
              nn.Conv3d(cout, cout, 3, padding=1, padding_mode="replicate"), nn.ReLU()]
    if drop > 0:
        layers.append(nn.Dropout3d(drop))
    return nn.Sequential(*layers)


class CBAM(nn.Module):
    def __init__(self, c: int, r: int = 4):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c))
        self.sp = nn.Conv3d(2, 1, 7, padding=3)

    def forward(self, x):
        a = self.mlp(x.mean((2, 3, 4))) + self.mlp(x.amax((2, 3, 4)))
        x = x * torch.sigmoid(a)[:, :, None, None, None]
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.sp(s))


class UNet3D(nn.Module):
    """Two-level 3D U-Net; optional dropout (MC) and CBAM at the bottleneck."""

    def __init__(self, K: int, w: tuple[int, int, int], drop: float = 0.0, cbam: bool = False):
        super().__init__()
        a, b, c = w
        self.e1, self.e2, self.mid = _block(K, a), _block(a, b, drop), _block(b, c, drop)
        self.cbam = CBAM(c) if cbam else nn.Identity()
        self.u2, self.d2 = nn.ConvTranspose3d(c, b, 2, 2), _block(2 * b, b, drop)
        self.u1, self.d1 = nn.ConvTranspose3d(b, a, 2, 2), _block(2 * a, a, drop)
        self.out = nn.Conv3d(a, 2, 1)

    def forward(self, x: dict) -> dict:
        p = pwi_channels(x)
        e1 = self.e1(p)
        e2 = self.e2(F.max_pool3d(e1, 2))
        m = self.cbam(self.mid(F.max_pool3d(e2, 2)))
        d2 = self.d2(torch.cat([self.u2(m), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return heads(self.out(d1))


def build(kind: str, cfg: dict) -> nn.Module:
    import physics as ph
    K = len(ph.PHYS[cfg["train"]["plds"]])
    if kind == "kim":
        return KimHCNN(K)
    if kind == "luciw":
        return UNet3D(K, (8, 16, 32), drop=0.1)
    if kind == "qtmnet":
        return UNet3D(K, (12, 24, 48), cbam=True)
    raise ValueError(kind)


def loss(o: dict, batch: dict, x: dict, kind: str) -> tuple[torch.Tensor, dict]:
    """Kim: RMSE (as in the paper); U-Nets: L1. Targets scaled by 60 mL/100 g/min and 1.5 s."""
    m = batch["brain"].float()
    n = m.sum().clamp(min=1)
    ec = (o["cbf"] - batch["cbf"].float()) / CBF_S
    ea = (o["att"] - batch["att"].float()) / ATT_S
    if kind == "kim":
        lc, la = ((ec ** 2 * m).sum() / n + 1e-8).sqrt(), ((ea ** 2 * m).sum() / n + 1e-8).sqrt()
    else:
        lc, la = (ec.abs() * m).sum() / n, (ea.abs() * m).sum() / n
    return lc + la, dict(cbf=float(lc), att=float(la))


@torch.no_grad()
def mc_dropout(net: nn.Module, x: dict, passes: int = 50) -> dict:
    """Mean and SD over MC-dropout passes (dropout on, everything else in eval mode)."""
    net.eval()
    for mod in net.modules():
        if isinstance(mod, nn.Dropout3d):
            mod.train()
    cs, as_ = [], []
    for _ in range(passes):
        o = net(x)
        cs.append(o["cbf"])
        as_.append(o["att"])
    net.eval()
    c, a = torch.stack(cs), torch.stack(as_)
    return dict(cbf=c.mean(0), att=a.mean(0), cbf_sd=c.std(0), att_sd=a.std(0))


if __name__ == "__main__":
    for kind in ("kim", "luciw", "qtmnet"):
        for plds in ("pld3", "pld6"):
            n = sum(p.numel() for p in build(kind, {"train": {"plds": plds}}).parameters())
            print(kind, plds, n)
