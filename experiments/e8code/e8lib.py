"""Helpers for the lite/loss job (E80-E98) on KIRA's own signal benchmark: full predictions with the predictive
distribution (for calibration), cached per experiment, and multi-model block-bootstrap statistics.

Calibration: standardised error z = (truth - predictive mean) / predictive SD; CBF in log(CBF + 1) (mixture moments for
the E73-family head, delta-method moments for the single-Gaussian head), ATT in seconds (mixture moments of the
experts); reported as SD(z) per SNR bin (1 = calibrated, > 1 = over-confident).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e7code"))
import e7lib as E  # noqa: E402,I001  (envguard via sig_common)

import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import bm_eval as BE  # noqa: E402
import ks_eval as KE  # noqa: E402
import ks_train as KT  # noqa: E402
import sig_common as sc  # noqa: E402

EXP = E.EXP
T975_DF2 = 4.302652729911275          # t quantile, 3 seeds


@torch.no_grad()
def predict_full(net, cfg, d) -> dict:
    """Point CBF (as ks_eval.predict: the mixture mean for cbf_mix), ATT, and the predictive moments
    lc_mu / lc_sd (log(CBF + 1)) and att_sd."""
    k = cfg["k"]
    w = torch.tensor(sc.plds_of(k), device="cuda")
    out = {x: [] for x in ("cbf", "att", "lc_mu", "lc_sd", "att_sd")}
    for i in range(0, d["cbf"].numel(), 50_000):
        y, s = sc.inputs(d["ybar6"][i:i + 50_000], d["sig6"][i:i + 50_000], k,
                         med_frac=cfg.get("eval_med_floor", cfg.get("sig_med_floor", 0.1)))
        if cfg.get("sigma_pool"):
            s = KT.pool_sig(s)
        n = torch.full((y.shape[0],), 4.0, device="cuda") if cfg.get("true_n", True) else 4.0
        o = net(y, s, w, n_avg=n)
        pc = o["cbf"]
        if cfg.get("point_cbf") == "mix_median":
            pc = KE.mix_median(o)
        if "mix_m" in o:
            pw = torch.softmax(o["mix_logit"], 1)
            m = (pw * o["mix_m"]).sum(1)
            v = (pw * (o["mix_v"] + o["mix_m"] ** 2)).sum(1) - m ** 2
        else:
            import losses as L
            m, v = L.log1p_cbf_moments(o)
        out["cbf"].append(pc.float())
        out["att"].append(o["att"].float())
        out["lc_mu"].append(m.float())
        out["lc_sd"].append(v.clamp(min=1e-12).sqrt().float())
        out["att_sd"].append(o["att_var"].clamp(min=1e-12).sqrt().float())
    return {x: torch.cat(v).double().cpu().numpy() for x, v in out.items()}


def full_preds(exp: str, setname: str, data) -> dict:
    """Cached predict_full for one experiment (ensemble configs: members combined; CBF / ATT averaged, predictive
    moments of the equal-weight mixture of the members)."""
    d = (EXP / exp).resolve()
    cfg = E.load_cfg(d)
    p = d / f"full_{setname}.npz"
    if p.exists():
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    if "ensemble" in cfg:
        ms = [full_preds(m, setname, data) for m in cfg["ensemble"]]
        r = dict(cbf=np.mean([m["cbf"] for m in ms], 0), att=np.mean([m["att"] for m in ms], 0))
        for mu, sd in (("lc_mu", "lc_sd"), ("att", "att_sd")):
            mean = np.mean([m[mu] for m in ms], 0)
            r[sd] = np.sqrt(np.maximum(np.mean([m[sd] ** 2 + m[mu] ** 2 for m in ms], 0) - mean ** 2, 1e-24))
            if mu == "lc_mu":
                r[mu] = mean
    else:
        if not E.finished(d):
            raise SystemExit(f"{exp}: not finished")
        net, _ = KE.load_net(d, cfg)
        r = predict_full(net, cfg, data)
    np.savez(p, **r)
    return r


def calib(tc, ta, pr, masks) -> dict:
    """SD of the standardised errors per stratum."""
    zc = (np.log1p(np.maximum(tc, 0)) - pr["lc_mu"]) / pr["lc_sd"]
    za = (ta - pr["att"]) / pr["att_sd"]
    return {sn: dict(CBF=float(zc[m].std()), ATT=float(za[m].std())) for sn, m in masks.items()}


def multi_boot(t, preds, nboot=BE.NBOOT, seed=0, groups=None):
    """Block-bootstrap metric replicates for several predictions with the same resampled blocks:
    returns {metric: array [nboot, n_models]} and the point metrics {metric: array [n_models]}."""
    if groups is None:
        nb, starts = int(math.ceil(t.size / BE.BLOCK)), None
    else:
        starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
        nb = starts.size
    rng = np.random.default_rng(seed)
    W = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=nboot).astype(np.float64)
    reps, pts = {}, {}
    for j, p in enumerate(preds):
        m = BE.metrics_from(W @ E.block_sums(t, p, nb, starts))
        pt = E.metrics(t, p)
        for k in m:
            reps.setdefault(k, np.zeros((nboot, len(preds))))[:, j] = m[k]
            pts.setdefault(k, np.zeros(len(preds)))[j] = pt[k]
    return reps, pts


def seed_paired(t, cand, ref, seed=0) -> dict:
    """3-seed (any n) paired comparison: metric -> dict(ref=[mean, sd], cand=[mean, sd], diff=[mean, lo, hi] (bootstrap
    over signals of the seed-mean difference), diff_t=[lo, hi] (t interval over the seed pairs), per_seed=[...])."""
    n = len(cand)
    assert len(ref) == n
    reps, pts = multi_boot(t, list(cand) + list(ref), seed=seed)
    out = {}
    for k in pts:
        c, r = pts[k][:n], pts[k][n:]
        d = c - r
        db = reps[k][:, :n].mean(1) - reps[k][:, n:].mean(1)
        sdd = d.std(ddof=1) if n > 1 else float("nan")
        tq = T975_DF2 if n == 3 else float("nan")
        out[k] = dict(ref=[float(r.mean()), float(r.std(ddof=1)) if n > 1 else float("nan")],
                      cand=[float(c.mean()), float(c.std(ddof=1)) if n > 1 else float("nan")],
                      diff=[float(d.mean()), float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
                      diff_t=[float(d.mean() - tq * sdd / math.sqrt(n)), float(d.mean() + tq * sdd / math.sqrt(n))],
                      per_seed=[float(x) for x in d])
    return out
