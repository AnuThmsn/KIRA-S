"""Differentiable single-T1 Buxton pCASL forward model (brief v2, section 1a), plus robustness extras.

Units: CBF mL/100 g/min, times s. Outputs are dM/M0 (multiply by voxel M0 for signal).
Constants come from configs/physics.yaml (PHYS). All functions broadcast; no Python branching on tensors.
Always evaluate in fp32 or fp64 (callers disable autocast).
"""
from __future__ import annotations

import torch
import yaml
from torch import Tensor

from envguard import KIRA_ROOT

PHYS: dict = yaml.safe_load((KIRA_ROOT / "configs" / "physics.yaml").read_text())
TAU: float = PHYS["tau"]
T1B: float = PHYS["T1b"]
R1A: float = 1.0 / T1B
ALPHA: float = PHYS["alpha"]
LMBDA: float = PHYS["lmbda"]
EPS: float = PHYS["eps"]
EXP_CLAMP: float = PHYS["exp_clamp"]
CBF_CONST: float = 6000.0 * LMBDA / (2.0 * ALPHA)   # log(CBF_CONST) appears in the M5 head


def _exp(x: Tensor | float) -> Tensor:
    if not isinstance(x, Tensor):   # python scalar: keep float64 (0-d, so it never upcasts tensors)
        x = torch.tensor(float(x), dtype=torch.float64)
    return torch.exp(x.clamp(-EXP_CLAMP, EXP_CLAMP))


def _amp(cbf: Tensor, att: Tensor) -> Tensor:
    """2 alpha (f/lambda) (1/R1a) exp(-ATT R1a)."""
    return 2.0 * ALPHA * (cbf / 6000.0) / LMBDA / R1A * _exp(-att * R1A)


def buxton(cbf: Tensor, att: Tensor, w: Tensor | float, tau: Tensor | float = TAU) -> Tensor:
    """dM/M0 at PLD w: single expression covering before-arrival, inflow and after-arrival."""
    a = (w - att).clamp(min=0.0)
    b = (tau + w - att).clamp(min=0.0)
    return _amp(cbf, att) * (_exp(-a * R1A) - _exp(-b * R1A))


def buxton_cases(cbf: Tensor, att: Tensor, w: Tensor, tau: float = TAU) -> Tensor:
    """The three case formulas of section 1a, selected with torch.where (used to test `buxton`)."""
    m = 2.0 * ALPHA * (cbf / 6000.0) / LMBDA * T1B
    inflow = m * _exp(-att * R1A) * (1.0 - _exp(-(tau + w - att) * R1A))
    after = m * _exp(-w * R1A) * (1.0 - _exp(-tau * R1A))
    zero = torch.zeros_like(inflow)
    return torch.where(att <= w, after, torch.where(att < w + tau, inflow, zero))


# ---------------------------------------------------------------- dispersion (closed form, production)
def _gcdf(k: Tensor, theta: Tensor, x: Tensor) -> Tensor:
    """Gamma(k, theta) CDF at x (0 for x <= 0)."""
    xs = (x / theta).clamp(min=0.0)
    return torch.where(x > 0, torch.special.gammainc(k, xs), torch.zeros_like(xs))


def _gexp(k: Tensor, theta: Tensor, b: Tensor) -> Tensor:
    """int_0^b g(s; k, theta) exp(s R1a) ds in closed form (requires theta < T1b)."""
    beta = 1.0 / theta - R1A
    kappa = _exp(-k * torch.log(theta * beta))
    xs = (beta * b).clamp(min=0.0)
    return torch.where(b > 0, kappa * torch.special.gammainc(k, xs), torch.zeros_like(xs))


def buxton_dispersed(cbf, att, w, k, theta, tau=TAU) -> Tensor:
    """Tissue signal with a gamma-dispersed boxcar input, D(TI) = int g(s) S0(TI - s) ds.

    Exact closed form of the 10 ms conv1d model (`buxton_dispersed_numeric`); the tests check the
    two agree. The exp(-ATT R1a) factor is kept at the undispersed ATT.
    """
    ref = torch.as_tensor(cbf)
    k = torch.as_tensor(k, dtype=ref.dtype, device=ref.device)
    theta = torch.as_tensor(theta, dtype=ref.dtype, device=ref.device).clamp(max=0.8 * T1B)
    u = tau + w - att                          # time since the undispersed bolus front arrived
    lo = (u - tau).clamp(min=0.0)
    term1 = (_gcdf(k, theta, u) - _gcdf(k, theta, lo)) - _exp(-u.clamp(min=0.0) * R1A) * (
        _gexp(k, theta, u) - _gexp(k, theta, lo))
    term2 = (1.0 - _exp(-tau * R1A)) * _exp(-(u - tau).clamp(min=0.0) * R1A) * _gexp(k, theta, u - tau)
    out = _amp(cbf, att) * (term1 + term2)
    return torch.where(u > 0, out, torch.zeros_like(out))


# ---------------------------------------------------------------- dispersion (numerical reference)
def buxton_dispersed_numeric(cbf: Tensor, att: Tensor, w: Tensor, k: Tensor, theta: Tensor,
                             tau: float = TAU, dt: float = PHYS["disp_grid_dt"],
                             tmax: float = PHYS["disp_grid_tmax"]) -> Tensor:
    """Boxcar input convolved (conv1d, 10 ms grid, 0-5 s) with a normalised gamma kernel.

    cbf, att, k, theta: [B]; w: [B, K]. The grid runs backwards from each readout time
    (s = TI - t), so no grid cell straddles TI. Cells carry exact boxcar coverage, the gamma kernel
    is binned at integer lags, and the R1a decay is integrated exactly within each cell.
    """
    B, K = w.shape
    dev, dt_ = cbf.device, cbf.dtype
    n = int(round(tmax / dt))
    s_lo = torch.arange(n, device=dev, dtype=dt_) * dt          # cell j: s in [j dt, (j+1) dt]
    s_hi = s_lo + dt
    ti = tau + w                                                 # [B, K]
    box_lo = (ti - att[:, None] - tau)[..., None]                # boxcar in s-coordinates
    box_hi = (ti - att[:, None])[..., None]
    cover = (torch.minimum(s_hi, box_hi) - torch.maximum(s_lo, box_lo)).clamp(min=0) / dt   # [B, K, n]
    lag_hi = (torch.arange(n, device=dev, dtype=dt_) + 0.5) * dt
    cdf = torch.special.gammainc(k[:, None], (lag_hi / theta[:, None]).clamp(min=0))
    mass = torch.diff(torch.cat([torch.zeros_like(cdf[:, :1]), cdf], 1), dim=1)
    # Exact CDF masses of the normalised gamma pdf. Not renormalised after truncation: lags beyond
    # tmax arrive after every readout (TI <= tmax) and correctly contribute nothing.
    mass = mass[:, None].expand(B, K, n).reshape(B * K, 1, n)
    # delay by lag m in t is a shift by +m in s: a_d[j] = sum_m mass[m] cover[j + m] (cross-correlation)
    x = torch.nn.functional.pad(cover.reshape(1, B * K, n), (0, n - 1))
    aif = torch.nn.functional.conv1d(x, mass, groups=B * K)[0].reshape(B, K, n)
    hi = torch.minimum(s_hi, ti[..., None])
    integ = T1B * (_exp(-s_lo * R1A) - _exp(-hi * R1A))
    integ = torch.where(hi > s_lo, integ, torch.zeros_like(integ))
    amp = (2.0 * ALPHA * (cbf / 6000.0) / LMBDA * _exp(-att * R1A))[:, None]
    return amp * (aif * integ).sum(-1)


# ---------------------------------------------------------------- macrovascular
def macro(abv, att_a, w, k=None, theta=None, tau=TAU) -> Tensor:
    """aBV 2 alpha exp(-ATT_a R1a) boxcar(ATT_a, ATT_a + tau), evaluated at readout time TI = tau + w.

    Optionally gamma-dispersed (k, theta).
    """
    ti = tau + w
    amp = abv * 2.0 * ALPHA * _exp(-att_a * R1A)
    if theta is None:
        box = ((ti >= att_a) & (ti < att_a + tau)).to(amp.dtype)
    else:
        k = torch.as_tensor(k, dtype=amp.dtype, device=amp.device)
        theta = torch.as_tensor(theta, dtype=amp.dtype, device=amp.device)
        box = _gcdf(k, theta, ti - att_a) - _gcdf(k, theta, ti - att_a - tau)
    return amp * box


# ---------------------------------------------------------------- full generator
def full_signal(p: dict, w: Tensor, robust: Tensor | None = None, tau: float = TAU) -> Tensor:
    """Partial-volume tissue signal (GM + WM; CSF contributes nothing), optionally with robustness extras.

    p (broadcastable tensors): pgm, pwm, cbf_gm, cbf_wm, att_gm, att_wm; for robustness also
    k, theta, abv, att_a. `robust` (bool, broadcastable) switches dispersion + macrovascular on.
    """
    plain = p["pgm"] * buxton(p["cbf_gm"], p["att_gm"], w, tau) + p["pwm"] * buxton(p["cbf_wm"], p["att_wm"], w, tau)
    if robust is None:
        return plain
    disp = (p["pgm"] * buxton_dispersed(p["cbf_gm"], p["att_gm"], w, p["k"], p["theta"], tau)
            + p["pwm"] * buxton_dispersed(p["cbf_wm"], p["att_wm"], w, p["k"], p["theta"], tau)
            + macro(p["abv"], p["att_a"], w, p["k"], p["theta"], tau))
    return torch.where(robust, disp, plain)


def buxton_jac(cbf: Tensor, att: Tensor, w: Tensor | float, tau: Tensor | float = TAU) -> tuple[Tensor, Tensor, Tensor]:
    """Signal and analytic derivatives (y, dy/dCBF, dy/dATT) of `buxton`."""
    a = (w - att).clamp(min=0.0)
    b = (tau + w - att).clamp(min=0.0)
    ea, eb = _exp(-a * R1A), _exp(-b * R1A)
    amp = _amp(cbf, att)
    y = amp * (ea - eb)
    dy_dcbf = _amp(torch.ones_like(cbf), att) * (ea - eb)
    ia = (w > att).to(y.dtype)
    ib = (tau + w > att).to(y.dtype)
    dy_datt = amp * R1A * (-(ea - eb) + ea * ia - eb * ib)
    return y, dy_dcbf, dy_datt
