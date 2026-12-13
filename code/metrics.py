"""Metrics: MAE, RMSE, bias, Lin's CCC (population moments) from per-patch sufficient statistics;
patch bootstrap CIs; paired TOST."""
from __future__ import annotations

import numpy as np
from scipy import stats as st

# sufficient statistics per (patch, stratum): n, sum d, sum |d|, sum d^2, sum p, sum t, sum p^2, sum t^2, sum p t
NSTAT = 9


def suff(pred: np.ndarray | "torch.Tensor", truth, mask) -> np.ndarray:
    """Sufficient statistics of masked voxels (torch or numpy inputs) -> float64[9]."""
    try:
        import torch
        if torch.is_tensor(pred):
            p, t = pred[mask].double(), truth[mask].double()
            d = p - t
            v = torch.stack([torch.tensor(float(p.numel()), dtype=torch.float64, device=p.device), d.sum(), d.abs().sum(),
                             (d * d).sum(), p.sum(), t.sum(), (p * p).sum(), (t * t).sum(), (p * t).sum()])
            return v.cpu().numpy()
    except ImportError:
        pass
    p, t = np.asarray(pred, np.float64)[mask], np.asarray(truth, np.float64)[mask]
    d = p - t
    return np.array([p.size, d.sum(), np.abs(d).sum(), (d * d).sum(), p.sum(), t.sum(), (p * p).sum(), (t * t).sum(),
                     (p * t).sum()])


def from_suff(s: np.ndarray) -> dict:
    """Metrics from summed sufficient statistics s[..., 9]."""
    n = s[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        mae, rmse, bias = s[..., 2] / n, np.sqrt(s[..., 3] / n), s[..., 1] / n
        mp, mt = s[..., 4] / n, s[..., 5] / n
        vp, vt = s[..., 6] / n - mp ** 2, s[..., 7] / n - mt ** 2
        cov = s[..., 8] / n - mp * mt
        ccc = 2 * cov / (vp + vt + (mp - mt) ** 2)
    return dict(mae=mae, rmse=rmse, bias=bias, ccc=ccc, n=n)


def ccc(pred, truth) -> float:
    """Lin's concordance correlation coefficient with population (1/n) moments."""
    p, t = np.asarray(pred, np.float64), np.asarray(truth, np.float64)
    mp, mt = p.mean(), t.mean()
    vp, vt = ((p - mp) ** 2).mean(), ((t - mt) ** 2).mean()
    cov = ((p - mp) * (t - mt)).mean()
    return float(2 * cov / (vp + vt + (mp - mt) ** 2))


def boot_idx(n_patches: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_patches, (n_boot, n_patches))


def pooled_ci(per_patch: np.ndarray, idx: np.ndarray, sel: np.ndarray | None = None) -> dict:
    """per_patch [P, 9] -> point estimates (pooled) and 95 % bootstrap CIs over patches."""
    if sel is not None:
        per_patch = per_patch[sel]
        idx = boot_idx(per_patch.shape[0], idx.shape[0])
    point = from_suff(per_patch.sum(0))
    boot = from_suff(per_patch[idx].sum(1))
    out = {}
    for k in ("mae", "rmse", "bias", "ccc"):
        b = boot[k][np.isfinite(boot[k])]
        lo, hi = (np.percentile(b, [2.5, 97.5]) if b.size else (np.nan, np.nan))
        out[k] = (float(point[k]), float(lo), float(hi))
    out["n_voxels"] = int(point["n"])
    return out


def paired_diff_ci(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    """Metric(a) - metric(b), pooled over the same patches, with paired bootstrap CIs."""
    pa, pb = from_suff(a.sum(0)), from_suff(b.sum(0))
    ba, bb = from_suff(a[idx].sum(1)), from_suff(b[idx].sum(1))
    out = {}
    for k in ("mae", "rmse", "ccc"):
        d = ba[k] - bb[k]
        d = d[np.isfinite(d)]
        out[k] = (float(pa[k] - pb[k]), *(np.percentile(d, [2.5, 97.5]).tolist() if d.size else [np.nan, np.nan]))
    return out


def tost_paired(x: np.ndarray, y: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    """Paired TOST of mean(x - y) within (-margin, margin). Returns 90 % CI, p-values, verdict."""
    ok = np.isfinite(x) & np.isfinite(y)
    d = x[ok] - y[ok]
    n = d.size
    if n < 3:
        return dict(n=int(n), verdict="insufficient data")
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    tcrit = st.t.ppf(1 - alpha, n - 1)
    p_lo = 1 - st.t.cdf((m + margin) / se, n - 1)      # H0: mean <= -margin
    p_hi = st.t.cdf((m - margin) / se, n - 1)          # H0: mean >= +margin
    lo, hi = m - tcrit * se, m + tcrit * se
    eq = bool(lo > -margin and hi < margin)
    return dict(n=int(n), mean_diff=float(m), ci90=(float(lo), float(hi)), p_lower=float(p_lo), p_upper=float(p_hi),
                p_tost=float(max(p_lo, p_hi)), margin=margin, verdict="equivalent" if eq else "not shown equivalent")
