"""Shared helpers for the CBF-gap job (E70-E79) on KIRA's own signal benchmark.

Strata (pre-registered in the job brief): SNR bins 2-5, 5-10, 10-20, 20-40, 40-60; ATT bands A/B/C (physics att_bands:
A < 1.525 s <= B <= 2.525 s < C); CBF ranges 0-20, 20-60, > 60. CIs: 95 % block bootstrap, 2,000 resamples, blocks of
1,000 signals (bm_eval.boot). Gap to the Bayes optimum: RMSE vs the posterior mean, MAE vs the posterior median.
Closure = (gap_ref - gap_run) / gap_ref.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
sys.path.insert(0, str(ROOT / "code" / "signal"))
sys.path.insert(0, str(EXP / "kscode"))
sys.path.insert(0, str(EXP / "bmcode"))
sys.path.insert(0, str(EXP / "E06_bayes_kira"))
import sig_common as sc  # noqa: E402,I001  (envguard first)

import numpy as np  # noqa: E402

import bm_eval as BE  # noqa: E402

SNR_BINS = [("snr2-5", 2.0, 5.0), ("snr5-10", 5.0, 10.0), ("snr10-20", 10.0, 20.0), ("snr20-40", 20.0, 40.0), ("snr40-60", 40.0, 60.5)]
CBF_RANGES = [("cbf0-20", 0.0, 20.0), ("cbf20-60", 20.0, 60.0), ("cbf>60", 60.0, np.inf)]
E06 = EXP / "E06_bayes_kira"
DIAG = EXP / "E70_diag"
N_VAL_BAYES = 30_000


def strata(cbf, att, snr=None) -> dict:
    """name -> boolean mask (numpy). snr None (single-level sets): no SNR bins."""
    import physics as ph
    b1, b2 = ph.PHYS["att_bands"]
    out = {"all": np.ones(cbf.size, bool)}
    if snr is not None:
        for nm, lo, hi in SNR_BINS:
            out[nm] = (snr >= lo) & (snr < hi)
    out.update(bandA=att < b1, bandB=(att >= b1) & (att <= b2), bandC=att > b2)
    for nm, lo, hi in CBF_RANGES:
        out[nm] = (cbf >= lo) & (cbf < hi)
    return out


def metrics(t, p) -> dict:
    return BE.BL.B.calc_metrics(t, p)


def block_sums(t, p, nb, starts=None):
    """Vectorised bm_eval.block_sums (same np.array_split blocks); starts = explicit block start indices (e.g. patches)."""
    e = p - t
    n = t.size
    if starts is None:
        q, r = divmod(n, nb)
        sizes = np.full(nb, q)
        sizes[:r] += 1
        st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    else:
        st = starts
    cols = [np.ones(n), e ** 2, np.abs(e), e, t, p, t ** 2, p ** 2, t * p]
    return np.stack([np.add.reduceat(c, st) for c in cols], 1)


def boot(t, pa_, pb_, seed=0, groups=None):
    """bm_eval.boot with the vectorised block sums (identical blocks and resamples). groups: sorted integer labels
    (e.g. patch ids); each group is one bootstrap block."""
    import math
    if groups is None:
        nb, starts = int(math.ceil(t.size / BE.BLOCK)), None
    else:
        starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
        nb = starts.size
    Sa, Sb = block_sums(t, pa_, nb, starts), block_sums(t, pb_, nb, starts)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=BE.NBOOT).astype(np.float64)
    ma, mb = BE.metrics_from(W @ Sa), BE.metrics_from(W @ Sb)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    return {k: dict(a_ci=ci(ma[k]), b_ci=ci(mb[k]), diff_ci=ci(ma[k] - mb[k])) for k in ma}


def ci_metrics(t, p, seed=0, groups=None) -> dict:
    """metric -> [value, lo, hi] for one model."""
    b = boot(t, p, p, seed=seed, groups=groups)
    m = metrics(t, p)
    return {k: [m[k], *b[k]["a_ci"]] for k in m}


def paired(t, pa, pb, seed=0, groups=None) -> dict:
    """metric -> [a - b, lo, hi] (same resampled blocks)."""
    b = boot(t, pa, pb, seed=seed, groups=groups)
    ma, mb = metrics(t, pa), metrics(t, pb)
    return {k: [ma[k] - mb[k], *b[k]["diff_ci"]] for k in ma}


def gaps(t, p, bmean, bmed, seed=0) -> dict:
    """Gap to the Bayes optimum with CIs: RMSE vs posterior mean, MAE vs posterior median."""
    g1, g2 = paired(t, p, bmean, seed), paired(t, p, bmed, seed + 1)
    return dict(RMSE=g1["RMSE"], MAE=g2["MAE"])


def closure(gap_ref: float, gap_run: float) -> float:
    return float("nan") if gap_ref == 0 else (gap_ref - gap_run) / gap_ref


def cond_bias_var(t, p, cell) -> dict:
    """MSE = conditional bias^2 + within-cell variance, cells = integer labels of (truth, SNR) cells.
    Bias^2 is corrected for the finite cell size (E[mean^2] = bias^2 + var / n)."""
    e = p - t
    cnt = np.bincount(cell)
    ok = cnt[cell] >= 2
    e, c = e[ok], cell[ok]
    cnt = np.bincount(c)
    s1, s2 = np.bincount(c, e), np.bincount(c, e ** 2)
    nz = cnt > 0
    m = s1[nz] / cnt[nz]
    v = (s2[nz] - cnt[nz] * m ** 2) / np.maximum(cnt[nz] - 1, 1)                   # unbiased within-cell variance
    b2 = np.maximum(m ** 2 - v / cnt[nz], 0.0)
    w = cnt[nz] / cnt[nz].sum()
    return dict(mse=float((e ** 2).mean()), bias2=float((w * b2).sum()), var=float((w * v * (cnt[nz] - 1) / cnt[nz]).sum()),
                pooled_bias=float(e.mean()))


def cells(cbf, att, snr=None):
    """(CBF 5-unit bin) x (ATT 0.25 s bin) x (SNR bin) labels."""
    ic = np.clip((cbf // 5).astype(int), 0, 39)
    ia = np.clip(((att - 0.3) // 0.25).astype(int), 0, 15)
    isnr = np.zeros(cbf.size, int)
    if snr is not None:
        for i, (_, lo, hi) in enumerate(SNR_BINS):
            isnr[(snr >= lo) & (snr < hi)] = i
    return (isnr * 16 + ia) * 40 + ic


def load_e06_sets(device="cuda") -> dict:
    """The E06 signals: first 100,000 of test_signal (with SNR) and the first 50,000 of each test_snr_signal level 10-50."""
    import bayes_kira as BK
    import torch
    out = {}
    t = sc.load_signal_set("test_signal", device)
    out["test_signal"] = {k: t[k][:BK.N_SIG] for k in ("ybar6", "sig6", "cbf", "att", "snr")}
    t = sc.load_signal_set("test_snr_signal", device)
    lev = t["level"].round().long()
    for ln, li in BK.LEVELS.items():
        sel = torch.nonzero(lev == li)[:BK.N_LEV, 0]
        out[f"snr{ln}"] = {k: t[k][sel] for k in ("ybar6", "sig6", "cbf", "att", "snr")}
    return out


def e06_preds(sname: str, k: int) -> dict:
    with np.load(E06 / f"preds_{sname}_pld{k}.npz") as z:
        return {kk: z[kk].astype(np.float64) for kk in z.files}


def fmt_ci(x, nd=4, sign=False) -> str:
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"{f.format(x[0])} [{f.format(x[1])}, {f.format(x[2])}]"


def load_cfg(d: Path) -> dict:
    import yaml
    return yaml.safe_load((d / "config.yaml").read_text())


def predictor(d: Path):
    """exp folder -> (f(data) -> (cbf, att) numpy float64, cfg, list of nets). ensemble: [folders] averages the members'
    CBF (linear) and ATT."""
    import ks_eval as KE
    d = Path(d).resolve()
    cfg = load_cfg(d)
    if "ensemble" in cfg:
        mem = [predictor(EXP / m) for m in cfg["ensemble"]]

        def f(data):
            ps = [m[0](data) for m in mem]
            return np.mean([p[0] for p in ps], 0), np.mean([p[1] for p in ps], 0)
        return f, cfg, [n for m in mem for n in m[2]]
    net, _ = KE.load_net(d, cfg)

    def f(data):
        c, a = KE.predict(net, cfg, data)
        return c.astype(np.float64), a.astype(np.float64)
    return f, cfg, [net]


def finished(d: Path) -> bool:
    cfg = load_cfg(d)
    if "ensemble" in cfg:
        return all(finished(EXP / m) for m in cfg["ensemble"])
    src = (d.parent / cfg["ckpt_from"]) if "ckpt_from" in cfg else d
    return (src / "ckpt" / "FINISHED").exists() or (src / "FAILED").exists()
