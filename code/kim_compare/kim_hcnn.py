"""Kim et al. 2023 (MRM 90:583) H-CNN, faithful re-implementation (kim-compare Step A).

Source of truth: the official code github.com/UcdIrisLab/ASL_CNN, commit e957fa4c5a362baf6fb4d1e8eb9c949946a625a7
(utils/model.py :: MRIModel._conv3d_staged_model, MRI-DK.py, utils/net_utils.py, utils/mri_utils.py), then the paper.
The official model, in Keras:
    h1 = Conv3D(45, 3, relu, valid)(x)            # x: 3x3x3 patch, N PLDs + 1 slice-timing channel
    h2 = Conv3D(45, 1, relu)(h1); h3 = Conv3D(45, 1, relu)(h2)
    ATT = Conv3D(1, 1, relu)(h3)                    # output 'y' (shallow branch)
    h4..h6 = Conv3D(45, 1, relu) x 3 on h3
    CBF = Conv3D(1, 1, relu)(h6)                    # output 'output' (deep branch)
Keras defaults: Xavier (Glorot) uniform kernels, zero biases. Loss: RMSE per output (net_utils.loss_rmse), summed with equal
weights; Adam lr 1e-3, betas (0.9, 0.999), eps 1e-8. Input whitening (mri_utils): x / mean(x) - 1 with one scalar mean.

Here, fully convolutional over our slabs [B, K, D, H, W]: the first 3x3x3 layer uses replicate padding, so every output voxel
sees the same 3x3x3 neighbourhood as the official patch input (identical at interior voxels; tested), every other layer 1x1x1.
Adaptations (results/kim_compare/README.md): no slice-timing channel (3-D readout, the map would be constant), PLD3, input
dM/M0 whitened with a fixed scalar (whiten_mean, from the training distribution) instead of the per-dataset mean.
Targets as in the official code: raw units, ATT in ms (the paper's unit) and CBF in mL/100 g/min; ReLU outputs.
forward() returns att in seconds (att_ms / 1000) for the shared evaluation code, plus the raw ms output.
Variant target="scaled" (kim_compare README, addition 1): the network outputs CBF / 60 and ATT[s] / 1.5, rescaled back in forward.
bias_init (addition 2, stalled-run restart only): final-layer biases set to the training-target means in the variant's units.
pv_input (PREREG Amendment 1 A2, "Kim-pv"; default False = the faithful model, bit-identical): 3 extra input channels with the
tissue fractions pv (GM, WM, CSF, unwhitened, 0-1) concatenated to the whitened PWIs before the first 3x3x3 convolution.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

WIDTH = 45


class KimHCNNPaper(nn.Module):
    def __init__(self, K: int = 3, width: int = WIDTH, timing_channel: bool = False, whiten_mean: float = 1.0,
                 target: str = "raw", bias_init: dict | None = None, pv_input: bool = False):
        super().__init__()
        assert target in ("raw", "scaled")
        self.target = target
        self.pv_input = bool(pv_input)
        cin = K + int(timing_channel) + (3 if self.pv_input else 0)
        self.K, self.timing = K, timing_channel
        self.c1 = nn.Conv3d(cin, width, 3)                       # padding applied in forward (replicate)
        self.c2, self.c3 = nn.Conv3d(width, width, 1), nn.Conv3d(width, width, 1)
        self.att_out = nn.Conv3d(width, 1, 1)
        self.c4, self.c5, self.c6 = (nn.Conv3d(width, width, 1) for _ in range(3))
        self.cbf_out = nn.Conv3d(width, 1, 1)
        self.register_buffer("whiten_mean", torch.tensor(float(whiten_mean)))
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.xavier_uniform_(m.weight)                 # Keras glorot_uniform default
                nn.init.zeros_(m.bias)                            # Keras zeros default
        if bias_init:                                             # after Xavier init: the weights are unchanged
            with torch.no_grad():
                self.cbf_out.bias.fill_(float(bias_init["cbf"]))
                self.att_out.bias.fill_(float(bias_init["att"]))

    def trunk(self, p: torch.Tensor, pad: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """p: whitened input [B, C, D, H, W] -> (att_ms, cbf) [B, 1, ...]. pad=False is the official 'valid' patch mode."""
        # fp32 even under AMP (amendment 1, results/kim_compare/README.md): raw outputs are in ms (ATT ~1e3-5e4 outside the brain),
        # which overflows fp16 (max 65,504); the model has 14k parameters, so fp32 costs nothing
        with torch.autocast(device_type=p.device.type, enabled=False):
            p = p.float()
            if pad:
                p = F.pad(p, (1, 1, 1, 1, 1, 1), mode="replicate")
            h = F.relu(self.c1(p))
            h = F.relu(self.c3(F.relu(self.c2(h))))
            att = F.relu(self.att_out(h))
            g = F.relu(self.c6(F.relu(self.c5(F.relu(self.c4(h))))))
            return att, F.relu(self.cbf_out(g))

    def inputs(self, x: dict) -> torch.Tensor:
        """dM/M0 per PLD (ybar is dM normalised by the slab's median M0; / m0rel gives voxel dM/M0), whitened as the official
        code: x / mean - 1, with the fixed training-distribution mean."""
        p = x["ybar"].float() / x["m0rel"][:, None].float().clamp(min=0.05)
        p = p / self.whiten_mean - 1.0
        if self.pv_input:
            p = torch.cat([p, x["pv"].float()], 1)
        return p

    def forward(self, x: dict) -> dict:
        """out_att / out_cbf: the network outputs in the variant's units (used by the loss); cbf in mL/100 g/min, att in s."""
        a, c = self.trunk(self.inputs(x))
        a, c = a[:, 0].float(), c[:, 0].float()
        if self.target == "raw":
            return dict(cbf=c, att=a / 1000.0, out_att=a, out_cbf=c)
        return dict(cbf=60.0 * c, att=1.5 * a, out_att=a, out_cbf=c)


def targets(batch: dict, target: str) -> tuple[torch.Tensor, torch.Tensor]:
    """True (ATT, CBF) in the variant's units: raw = (ms, mL/100 g/min); scaled = (s / 1.5, CBF / 60)."""
    att, cbf = batch["att"].float(), batch["cbf"].float()
    return (att * 1000.0, cbf) if target == "raw" else (att / 1.5, cbf / 60.0)


def loss(o: dict, batch: dict, target: str, att_limit_s: float = 3.025) -> tuple[torch.Tensor, dict]:
    """Official loss: RMSE per output over the batch (net_utils.loss_rmse), summed with equal weights; voxels = brain and
    true ATT < att_limit_s (A2)."""
    m = batch["brain"].bool() & (batch["att"].float() < att_limit_s)
    n = m.sum().clamp(min=1)
    ta, tc = targets(batch, target)
    z = torch.zeros((), device=m.device)
    # torch.where, not "* mask": a non-finite value at an excluded voxel must not reach the loss (inf * 0 = NaN); amendment 1
    la = (torch.where(m, (o["out_att"] - ta) ** 2, z).sum() / n + 1e-12).sqrt()
    lc = (torch.where(m, (o["out_cbf"] - tc) ** 2, z).sum() / n + 1e-12).sqrt()
    return la + lc, dict(att=float(la), cbf=float(lc))


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def expected_params(n_in: int, w: int = WIDTH) -> int:
    """Count from the paper's description: 3x3x3 input conv, 2 shared 1x1, ATT 1x1 head, 3 more 1x1, CBF 1x1 head."""
    return n_in * 27 * w + w + 2 * (w * w + w) + (w + 1) + 3 * (w * w + w) + (w + 1)
