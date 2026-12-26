"""C1b (PREREG Amendment 2): inference-time sigma_hat floor for KIRA-σ so the input SNR never exceeds the training maximum (SNR 30).

sigma_used_k = max(sigma_hat_k, sigma_30),  sigma_30 = ||ybar|| / (C_REF * SNR_MAX * sqrt(N)) per voxel,
||ybar|| = sqrt(sum_k ybar_k^2) over acquired PLDs, N = averages, C_REF = ||y(PLD3)|| / y(1.525 s) of the simulator's SNR reference
voxel (GM, CBF 60, ATT 1.2 s). Applied to the model-input dict (es.model_inputs / pp.model_inputs output), outside the model.
apply(x, None) returns x itself (flag off: bit-identical behaviour).
"""
import torch

C_REF = 1.3068
SNR_MAX = 30.0


def apply(x: dict, snr_max: float | None = SNR_MAX) -> dict:
    if snr_max is None:
        return x
    y, s, km = x["ybar"].float(), x["sig"].float(), x["kmask"]
    m = km[:, :, None, None, None].float()
    norm = torch.sqrt((y ** 2 * m).sum(1, keepdim=True))                     # [B, 1, Z, Y, X]
    n = x["n_avg"].float().reshape(-1, 1, 1, 1, 1)
    floor = norm / (C_REF * snr_max * torch.sqrt(n))
    out = dict(x)
    out["sig"] = torch.maximum(s, floor)
    return out
