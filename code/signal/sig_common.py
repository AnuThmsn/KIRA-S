"""Shared pieces of the voxel-wise (signal) experiment: paths, noise model, sigma floor, inputs, loaders.

Units: signals are dM/M0 (M0 = 1). Stored .npz values are float16 in units of 1e-3 (STORE_SCALE) so that the
sigma floor (1e-4 ||y||) stays in float16's normal range.
"""
from __future__ import annotations

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(1, str(CODE))

import envguard  # noqa: E402,F401  (first project import)

import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import physics as ph  # noqa: E402

ROOT = envguard.KIRA_ROOT
DATA = ROOT / "data" / "signal"
RES = ROOT / "results" / "signal"
CKPT = ROOT / "checkpoints" / "signal"
LOGS = ROOT / "logs"
STORE_SCALE = 1e3
SIG_FLOOR = 1e-4                     # sigma_hat >= 1e-4 * ||y||_2
import os  # noqa: E402
# optional second floor: sigma_hat >= MED_FLOOR x the signal's median sigma_hat over its PLDs (0 = off; env KIRA_SIG_MED_FLOOR)
MED_FLOOR = float(os.environ.get("KIRA_SIG_MED_FLOOR", "0"))
PLD6 = list(ph.PHYS["pld6"])
PLD3 = list(ph.PHYS["pld3"])
IDX3 = [PLD6.index(p) for p in PLD3]
SNR_LEVELS = [float("inf"), 10.0, 20.0, 30.0, 40.0, 50.0]
LEVEL_NAMES = ["noise-free", "10", "20", "30", "40", "50"]


def plds_of(k: int) -> list[float]:
    return PLD6 if k == 6 else PLD3


def regime(att: torch.Tensor, plds: list[float]) -> torch.Tensor:
    r = torch.ones_like(att, dtype=torch.long)
    r = torch.where(att <= min(plds), 0, r)
    return torch.where(att >= max(plds) + ph.TAU, 2, r)


def band(att: torch.Tensor) -> torch.Tensor:
    b1, b2 = ph.PHYS["att_bands"]
    return torch.where(att < b1, 0, torch.where(att <= b2, 1, 2))


def noisy(clean: torch.Tensor, sigma_pwi: torch.Tensor, n_avg: torch.Tensor, bs: torch.Tensor,
          g: torch.Generator | None = None, nmax: int = 8, sync_free: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-average complex control/label noise, magnitude images, difference -> (ybar, sigma_hat).

    clean [M, K] dM/M0; sigma_pwi [M] = SD of one single-average PWI (per-channel SD sigma_pwi / sqrt 2);
    n_avg [M] in 1..nmax; bs [M] background-suppression factor (control = 1 - bs).
    sigma_hat = SD over averages / sqrt(N). N = 1 has no replicate variance: as in the slab preprocessing
    (local residual over 26 neighbours) sigma_hat = sigma_pwi * sqrt(chi2_26 / 26).
    """
    M, K = clean.shape
    dev = clean.device
    sn = (sigma_pwi / math.sqrt(2.0))[:, None, None]                    # [M, 1, 1]
    ctrl = (1.0 - bs)[:, None, None]
    lab = ctrl - clean[:, :, None]
    z = torch.randn((4, M, K, nmax), generator=g, device=dev)
    c_mag = torch.sqrt((ctrl + sn * z[0]) ** 2 + (sn * z[1]) ** 2)
    l_mag = torch.sqrt((lab + sn * z[2]) ** 2 + (sn * z[3]) ** 2)
    ya = c_mag - l_mag                                                  # [M, K, nmax]
    valid = (torch.arange(nmax, device=dev)[None] < n_avg[:, None]).float()[:, None, :]   # [M, 1, nmax]
    n = n_avg.float()[:, None]
    ybar = (ya * valid).sum(2) / n
    var = (((ya - ybar[:, :, None]) ** 2) * valid).sum(2) / (n - 1).clamp(min=1)
    sig = (var / n).sqrt()
    one = n_avg == 1
    if sync_free or one.any():     # sync_free (training): no GPU->CPU check, always draw
        chi = torch.randn((M, K, 26), generator=g, device=dev).pow(2).mean(2)
        sig = torch.where(one[:, None], sigma_pwi[:, None] * chi.sqrt(), sig)
    return ybar, sig


def floor_sig(ybar: torch.Tensor, sig: torch.Tensor, med_frac: float = 0.0) -> torch.Tensor:
    """sigma_hat floored at 1e-4 * ||y|| (per signal, over its PLDs): noise-free inputs give finite log sigma.
    med_frac > 0 adds a second floor: med_frac x the signal's median sigma_hat over its PLDs (after the first floor),
    so one chance near-zero sigma_hat cannot take almost all of the 1/sigma^2 weight."""
    nrm = torch.linalg.vector_norm(ybar.float(), dim=-1, keepdim=True)
    s = torch.maximum(sig.float(), SIG_FLOOR * nrm).clamp(min=1e-12)
    if med_frac > 0:
        s = torch.maximum(s, med_frac * s.median(dim=-1, keepdim=True).values)
    return s


def snr_ref() -> float:
    return float(json.loads((DATA / "snr_ref.json").read_text())["ref_gm_dm_1525"])


# ------------------------------------------------------------------ storage
def save_npz(path: Path, arrays: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return common.sha256_file(path)


def write_manifest(d: Path, info: dict, files: dict) -> None:
    (d / "manifest.json").write_text(json.dumps(dict(**info, files=files, code_sha256=common.code_hash()), indent=1))


def verify(d: Path) -> bool:
    man = json.loads((d / "manifest.json").read_text())
    return all(common.sha256_file(d / f) == h for f, h in man["files"].items())


def load_signal_set(name: str, device: str = "cuda") -> dict:
    """Signal set (val / test_signal / test_snr_signal) -> dict of tensors; ybar/sig back in dM/M0, PLD6 order."""
    d = DATA / name
    man = json.loads((d / "manifest.json").read_text())
    out: dict = {}
    for f in sorted(man["files"]):
        with np.load(d / f) as z:
            for k in z.files:
                out.setdefault(k, []).append(z[k])
    t = {k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in out.items()}
    for k in ("ybar6", "sig6"):
        t[k] = t[k].float() / STORE_SCALE
    for k in ("cbf", "att", "pgm", "pwm", "snr"):
        if k in t:
            t[k] = t[k].float()
    t["manifest"] = man
    return t


def inputs(ybar6: torch.Tensor, sig6: torch.Tensor, k: int, med_frac: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice PLD6 signals to K PLDs and apply the sigma floor(s) (med_frac None = the MED_FLOOR setting)."""
    y = ybar6 if k == 6 else ybar6[:, IDX3]
    s = sig6 if k == 6 else sig6[:, IDX3]
    return y.float(), floor_sig(y, s, MED_FLOOR if med_frac is None else med_frac)


def cfg_signal() -> dict:
    import yaml
    return yaml.safe_load((ROOT / "configs" / "signal" / "signal.yaml").read_text())


def base_cfg() -> dict:
    return config.load()
