"""s7 benchmark ("Experiment H", s7 work/notebooks/dnn-elm-noise (7).ipynb), ported verbatim for KIRA signal experiments.

Physics: single-compartment pCASL as in the notebook (asl_signal), PLDs [1.525, 2.025, 2.525, 3.025] s, tau 1.8 s,
T1t 1.2, T1a 1.66, alpha 0.85, beta 0.75, lambda 0.9, SCALE 1e5. Measurement X = Mc + Ml, each a Rician magnitude
sqrt((S + e1)^2 + e2^2) with e ~ N(0, SIG_REF_SC / SNR), SIG_REF_SC = signal at CBF 50, ATT 1.6, PLD 2.0 (= 334.2039).
Training data: CBF ~ U(0, 100), ATT ~ U(0.5, 3.0), SNR drawn uniformly from SNR_VALUES (incl. inf).
Test (the "SNR table" protocol): the 2,392-point grid CBF linspace(10, 100, 46) x ATT linspace(0.5, 3.0, 52), one noisy
realisation per SNR level, rng = default_rng(123) consumed in SNR_VALUES order (so SNR 10 / 15 draws depend on the order).
Metrics as calc_metrics in the notebook: RMSE, MAE, bias, Lin's CCC with population variances.
"""
from __future__ import annotations

import numpy as np

PLDS = np.array([1.525, 2.025, 2.525, 3.025])
TAU, T1T, T1A, ALPHA, BETA, LMBDA, SCALE = 1.8, 1.2, 1.66, 0.85, 0.75, 0.9, 100_000.0
CBF_MIN, CBF_MAX, ATT_MIN, ATT_MAX = 0.0, 100.0, 0.5, 3.0
SNR_VALUES = [5, 8, 10, 12, 15, 20, 30, 50, 100, 200, 500, np.inf]


def asl_signal(pld, ld, f_per_s, delta):
    prefix = 2.0 * ALPHA * BETA * T1T * (1.0 / LMBDA) * f_per_s
    return prefix * np.exp(-delta / T1A) * (np.exp(-max(pld - delta, 0.0) / T1T) - np.exp(-max(ld + pld - delta, 0.0) / T1T))


def signals(cbf, att, plds=PLDS, ld=TAU):
    """Noise-free physical signals (N, K), unscaled; same formula as compute_signals_vec."""
    f = (np.asarray(cbf, np.float64) / (6000.0 * LMBDA))[:, None]
    d = np.asarray(att, np.float64)[:, None]
    p = np.asarray(plds)[None, :]
    pre = 2.0 * ALPHA * BETA * T1T * (1.0 / LMBDA) * f
    return pre * np.exp(-d / T1A) * (np.exp(-np.maximum(p - d, 0.0) / T1T) - np.exp(-np.maximum(ld + p - d, 0.0) / T1T))


SIG_REF_SC = abs(asl_signal(2.0, 1.8, 50.0 / (6000.0 * LMBDA), 1.6)) * SCALE


def generate_data(n, rng, snr_values=SNR_VALUES, snr_probs=None):
    """Training/val generator, verbatim: returns X (N, 4) float32 = Mc + Ml, Y (N, 2) float32 [CBF, ATT], snr (N,)."""
    snr_probs = snr_probs or [1.0 / len(snr_values)] * len(snr_values)
    cbf = rng.uniform(CBF_MIN, CBF_MAX, n).astype(np.float64)
    att = rng.uniform(ATT_MIN, ATT_MAX, n).astype(np.float64)
    snr = np.array(snr_values, dtype=np.float64)[rng.choice(len(snr_values), size=n, p=snr_probs)]
    sig = signals(cbf, att) * SCALE
    with np.errstate(divide="ignore"):
        sd = (SIG_REF_SC / snr)[:, None]
    e1, e2, e3, e4 = (rng.normal(0.0, 1.0, size=sig.shape) * sd for _ in range(4))
    X = (np.sqrt((sig + e1) ** 2 + e2 ** 2) + np.sqrt((sig + e3) ** 2 + e4 ** 2)).astype(np.float32)
    return X, np.stack([cbf, att], 1).astype(np.float32), snr


def grid():
    c, a = np.meshgrid(np.linspace(10.0, 100.0, 46), np.linspace(0.5, 3.0, 52), indexing="ij")
    return c.reshape(-1), a.reshape(-1)


def grid_test_sets(seed: int = 123, snr_levels=SNR_VALUES, repeats: int = 1):
    """{snr: X (repeats*2392, 4) float32} with the notebook's exact draw order (repeats=1 reproduces the table protocol;
    repeats > 1 continues drawing from the same rng, level by level, for extra realisations used only for CIs)."""
    cbf, att = grid()
    clean = (signals(cbf, att) * SCALE).astype(np.float32)
    rng = np.random.default_rng(seed)
    out = {}
    for r in range(repeats):
        for snr in snr_levels:
            sd = 0.0 if np.isinf(snr) else SIG_REF_SC / float(snr)
            e1, e2, e3, e4 = (rng.normal(0.0, sd, clean.shape) for _ in range(4))
            X = (np.sqrt((clean + e1) ** 2 + e2 ** 2) + np.sqrt((clean + e3) ** 2 + e4 ** 2)).astype(np.float32)
            out.setdefault(snr, []).append(X)
    return {k: np.concatenate(v) for k, v in out.items()}, np.tile(cbf, repeats).astype(np.float32), \
        np.tile(att, repeats).astype(np.float32)


def calc_metrics(y_true, y_pred) -> dict:
    t, p = np.asarray(y_true, np.float64), np.asarray(y_pred, np.float64)
    e = p - t
    mt, mp = t.mean(), p.mean()
    cov = np.mean((t - mt) * (p - mp))
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))), Bias=float(e.mean()),
                CCC=float(2 * cov / (t.var() + p.var() + (mt - mp) ** 2)))


if __name__ == "__main__":
    print("SIG_REF_SC", SIG_REF_SC)
    print("check CBF 50 ATT 1.5:", signals([50.0], [1.5])[0] * SCALE, "(notebook: 485.16655 319.8415 210.85251 139.00254)")
