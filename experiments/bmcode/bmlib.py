"""Shared pieces for the signal experiments on the s7 benchmark (E01+). Imports KIRA code read-only; changes nothing.

Input mapping for KIRA-S (documented in each experiment README):
  ybar  = X / (2 * SCALE)          X = Mc + Ml (two magnitude images) -> their mean, in unscaled signal units
  sigma = constant for every signal (sigma_mode=const): SD of the mean of two magnitudes at SNR const_snr,
          i.e. SIG_REF_SC / (const_snr * sqrt 2 * SCALE). The benchmark DNN gets no SNR information, so neither does KIRA-S.
          (sigma_mode=true_snr uses the per-signal SNR: NOT comparable with the DNN; only as a labelled side run.)
  n_avg = 2 in the protocol descriptor (true N: two magnitude images averaged)
Re-synthesis (training loss only): benchmark physics at the acquired PLDs + dense PLDs >= the first acquired PLD,
residuals normalised by the single-image noise SD SIG_REF_SC / (min(SNR, floor) * SCALE), clipped at +-clip.
"""
from __future__ import annotations

import sys
from pathlib import Path

BMCODE = Path(__file__).resolve().parent
EXP = BMCODE.parent
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "code" / "signal"))
import sig_common as sc  # noqa: E402,F401  (envguard first: nothing on C:)

import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import physics as ph  # noqa: E402

sys.path.insert(0, str(EXP / "E00_benchmark"))
import bench as B  # noqa: E402

SETS = ROOT / "data" / "benchmark" / "sets"
PLDS = [float(p) for p in B.PLDS]
DENSE = [float(w) for w in ph.PHYS["dense_plds"]]
ATT_BANDS = (1.525, 2.525)      # physics.yaml att_bands = the first / third benchmark PLD


def load_cfg(p: Path) -> dict:
    return yaml.safe_load(Path(p).read_text())


def resynth_plds(mode: str) -> list[float]:
    if mode == "acquired":
        return PLDS
    if mode == "restricted":
        return sorted(set(PLDS) | {w for w in DENSE if w >= min(PLDS)})
    if mode == "dense_all":
        return sorted(set(PLDS) | set(DENSE))
    raise ValueError(mode)


def bm_signal_t(cbf: torch.Tensor, att: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Benchmark forward model in torch (unscaled units), cbf/att [M, 1], w [1, P] -> [M, P]."""
    f = cbf / (6000.0 * B.LMBDA)
    pre = 2.0 * B.ALPHA * B.BETA * B.T1T / B.LMBDA * f
    return pre * torch.exp(-att / B.T1A) * (torch.exp(-(w - att).clamp(min=0) / B.T1T)
                                            - torch.exp(-(B.TAU + w - att).clamp(min=0) / B.T1T))


def sigma_const(const_snr: float) -> float:
    return B.SIG_REF_SC / (const_snr * math.sqrt(2.0) * B.SCALE)


def to_inputs(X: torch.Tensor, cfg: dict, snr: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """X [M, 4] raw benchmark measurement -> (ybar, sigma_hat) in KIRA-S units."""
    y = X.float() / (2.0 * B.SCALE)
    if cfg.get("sigma_mode", "const") == "const":
        s = torch.full_like(y, sigma_const(cfg.get("const_snr", 10.0)))
    elif cfg["sigma_mode"] == "true_snr":
        s = (B.SIG_REF_SC / (snr.clamp(max=cfg.get("true_snr_cap", 500.0)) * math.sqrt(2.0) * B.SCALE))[:, None].expand_as(y).float()
    else:
        raise ValueError(cfg["sigma_mode"])
    return y, sc.floor_sig(y, s, cfg.get("sig_med_floor", 0.1))


def resynth_norm(snr: torch.Tensor, floor_snr: float) -> torch.Tensor:
    return B.SIG_REF_SC / (snr.clamp(max=floor_snr) * B.SCALE)


def load_set(name: str, dev: str = "cuda") -> dict:
    with np.load(SETS / f"{name}.npz") as z:
        return dict(X=torch.from_numpy(z["X"]).to(dev), cbf=torch.from_numpy(z["Y"][:, 0]).to(dev),
                    att=torch.from_numpy(z["Y"][:, 1]).to(dev), snr=torch.from_numpy(z["snr"]).to(dev).float())


def clamp_pred(cbf: np.ndarray, att: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same post-processing as the benchmark DNN (outputs clamped to the physical training ranges)."""
    return np.clip(cbf, B.CBF_MIN, B.CBF_MAX), np.clip(att, B.ATT_MIN, B.ATT_MAX)


def band_t(att: torch.Tensor) -> torch.Tensor:
    return torch.where(att < ATT_BANDS[0], 0, torch.where(att <= ATT_BANDS[1], 1, 2))


def extra_train(i: int, dev: str = "cuda") -> dict:
    """Further 1M training sets from the notebook generator, rng 42 + 1000 i (cached once in data/benchmark/sets)."""
    p = SETS / f"train_extra{i}.npz"
    if not p.exists():
        X, Y, snr = B.generate_data(1_000_000, np.random.default_rng(42 + 1000 * i))
        np.savez(p, X=X, Y=Y, snr=snr)
    with np.load(p) as z:
        return dict(X=torch.from_numpy(z["X"]).to(dev), cbf=torch.from_numpy(z["Y"][:, 0]).to(dev),
                    att=torch.from_numpy(z["Y"][:, 1]).to(dev), snr=torch.from_numpy(z["snr"]).to(dev).float())


def renoise(cbf: torch.Tensor, att: torch.Tensor, dist: str, seed: int) -> dict:
    """Same truths, new SNRs and one fixed noise draw with the benchmark noise model (X = Mc + Ml).
    dist 'kira': 90 % log-uniform 2-60, 5 % log-uniform 60-200, 5 % noise-free (KIRA-S training scheme).
    dist 'logu_bench': log-uniform 5-500 with 1/12 noise-free (continuous version of the benchmark's SNR set)."""
    g = torch.Generator(device=cbf.device).manual_seed(seed)
    M, dev = cbf.numel(), cbf.device
    lu = lambda lo, hi: torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(M, generator=g, device=dev))  # noqa: E731
    u = torch.rand(M, generator=g, device=dev)
    if dist == "kira":
        snr = torch.where(u < 0.05, torch.full((M,), float("inf"), device=dev), torch.where(u < 0.10, lu(60, 200), lu(2, 60)))
    elif dist == "logu_bench":
        snr = torch.where(u < 1 / 12, torch.full((M,), float("inf"), device=dev), lu(5, 500))
    else:
        raise ValueError(dist)
    w = torch.tensor(PLDS, device=dev)[None]
    sig = bm_signal_t(cbf.double()[:, None], att.double()[:, None], w.double()) * B.SCALE
    sd = (B.SIG_REF_SC / snr.double())[:, None]
    e = torch.randn((4, M, 4), generator=g, device=dev, dtype=torch.float64) * sd
    X = (torch.sqrt((sig + e[0]) ** 2 + e[1] ** 2) + torch.sqrt((sig + e[2]) ** 2 + e[3] ** 2)).float()
    return dict(X=X, cbf=cbf, att=att, snr=snr.float())


def point_cbf(o: dict, mode: str) -> torch.Tensor:
    """KIRA-S CBF point estimate. median: exp(log CBF) (as reported so far). mean: log-normal mean
    exp(log CBF + var/2) with the head's predicted log-CBF variance (mean correction)."""
    if mode == "median" or "log_cbf" not in o:
        return o["cbf"]
    if mode == "mean":
        return torch.exp(o["log_cbf"] + 0.5 * o["var_log_cbf"])
    if mode == "mean_log1p":          # E16 (brief): exp(mu + s^2/2) - 1 with mu, s^2 the log(CBF + 1) moments
        import losses as L
        m, v = L.log1p_cbf_moments(o)
        return torch.exp(m + 0.5 * v) - 1.0
    raise ValueError(mode)
