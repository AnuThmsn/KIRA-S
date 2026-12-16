"""KIRA-Lite step 3: Bayes distillation set for L1 (E121), PLD3. Writes data/distill_pld3/ (float32 npz parts of 10,000
signals, manifest.json with SHA-256 per part). Resumable (finished parts are skipped). Training signals only: truths
are drawn from the 2,000,000 training truths; never run on val / test signals except the --check-val comparison, which
writes nothing to the distillation set.

Signals: a seeded random subset of the training truths (without replacement), noise drawn once (fixed) with the
training generator (lite_train.draw = ks_train.draw: SNR 90 % log-U 2-60, 5 % log-U 60-200, 5 % noise-free; N 1-8;
background suppression 0.85-0.98). Stored: y (ybar), s (raw sigma_hat), sp_norm, sig_true, n, snr, cbf, att.

Exact posterior on the E06 grid (bayes_kira: CBF 0-150 step 0.25 x ATT 0.3-3.8 step 0.0125), prior = 2-D histogram of
the training truths (bayes_kira.prior). Likelihood with one sigma (single-average PWI SD) per signal:
  ybar_k ~ N(S_k, sigma^2 / N); N >= 2: N (N - 1) sigma_hat_k^2 / sigma^2 ~ chi2_{N-1}; N = 1: 26 sigma_hat_k^2 / sigma^2 ~ chi2_26
  -> p(data | theta, sigma) ∝ sigma^(-2a) exp(-A / sigma^2), a = K (1 + d) / 2, A = (N sum_k (ybar_k - S_k)^2 + c sum_k sigma_hat_k^2) / 2
     (d = N - 1, c = N (N - 1); N = 1: d = 26, c = 26). The N >= 2 case equals bayes_kira exactly.
sigma marginalised analytically over the training SNR mixture (log-uniform pieces, sigma = snr_ref / SNR):
  p(data | theta) ∝ A^(-a) sum_j (w_j / ln(hi_j / lo_j)) [P(a, A / s_min_j^2) - P(a, A / s_max_j^2)],
  pieces (w, SNR range) = (0.90, 2-60), (0.05, 60-200). Noise-free signals (sigma = 0; the posterior is a point mass at
  the truth on this identifiable PLD3 protocol): targets = truth.
Targets: posterior mean / variance of log(CBF + 1), CBF and ATT (variances + grid quantisation step^2 / 12), medians of
CBF and ATT.
Usage: python experiments/litecode/build_distill.py --time 10000   (timing only, first part)
       python experiments/litecode/build_distill.py --n 300000
       python experiments/litecode/build_distill.py --check-val 20000
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import lite_train as LT  # noqa: I001  (envguard first via sig_common)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import physics as ph  # noqa: E402
import sig_common as sc  # noqa: E402
import sig_train as ST  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments" / "E06_bayes_kira"))
import bayes_kira as BK  # noqa: E402

DEV = "cuda"
OUT = sc.DATA.parent / "distill_pld3"
PART = 10_000
NMAX = 300_000
SEED = 20261216
CG, AG = BK.CG, BK.AG
QC, QA = 0.25 ** 2 / 12, 0.0125 ** 2 / 12


def snr_pieces(scfg):
    p0, p1 = scfg["train_noise_free_share"], scfg["train_high_snr_share"]
    return [(1.0 - p0 - p1, *scfg["train_snr"]), (p1, *scfg["train_high_snr"])]


@torch.no_grad()
def posterior(y, s, n, w, logprior, pieces, chunk=32):
    """y, s [M, K] raw; n [M] averages; w [K] PLDs -> dict of posterior summaries (numpy float32)."""
    K = w.numel()
    tc, ta = torch.meshgrid(CG, AG, indexing="ij")
    S = ph.buxton(tc.reshape(-1, 1), ta.reshape(-1, 1), w[None]).double()            # [T, K]
    S2 = (S ** 2).sum(1)                                                              # [T]
    ref = sc.snr_ref()
    comps = [(wt / math.log(hi / lo), ref / hi, ref / lo) for wt, lo, hi in pieces]  # (c_j, s_min, s_max)
    lc_g = torch.log1p(CG).double()
    out = {k: [] for k in ("lc_mean", "lc_var", "cbf_mean", "cbf_var", "att_mean", "att_var", "cbf_median", "att_median")}
    for i in range(0, y.shape[0], chunk):
        yy, ss, nn = y[i:i + chunk].double(), s[i:i + chunk].double(), n[i:i + chunk].double()
        one = nn == 1
        d = torch.where(one, torch.full_like(nn, 26.0), nn - 1)
        c = torch.where(one, torch.full_like(nn, 26.0), nn * (nn - 1))
        a = (K * (1 + d) / 2)[:, None]
        sq = (yy ** 2).sum(1)[:, None] - 2 * yy @ S.t() + S2[None]                    # sum_k (y - S)^2 [n, T]
        A = 0.5 * (nn[:, None] * sq.clamp(min=0) + (c * (ss ** 2).sum(1))[:, None])
        win = sum(cj * (torch.special.gammainc(a, A / smin ** 2) - torch.special.gammainc(a, A / smax ** 2))
                  for cj, smin, smax in comps)
        lp = -a * torch.log(A) + torch.log(win.clamp(min=1e-300)) + logprior.double()[None]
        wgt = torch.softmax(lp, 1)                                                    # float64 throughout
        w3 = wgt.reshape(-1, 601, 281)
        pc, pa = w3.sum(2), w3.sum(1)
        cg, ag = CG.double(), AG.double()
        pc, pa = pc / pc.sum(1, keepdim=True), pa / pa.sum(1, keepdim=True)
        for nm, p, g, q in (("cbf", pc, cg, QC), ("att", pa, ag, QA)):
            mu = (p * g).sum(1)
            out[f"{nm}_mean"].append(mu)
            out[f"{nm}_var"].append((p * (g - mu[:, None]) ** 2).sum(1) + q)          # centred (two-pass) variance
            out[f"{nm}_median"].append(BK._median(p.float(), g.float()).double())
        ml = (pc * lc_g).sum(1)
        out["lc_mean"].append(ml)
        qlc = QC / (1.0 + cg) ** 2                                                    # quantisation on the log1p scale
        out["lc_var"].append((pc * ((lc_g - ml[:, None]) ** 2 + qlc)).sum(1))
    return {k: torch.cat(v).clamp(min=0 if "var" not in k else 1e-12).float().cpu().numpy() for k, v in out.items()}


def make_signals(tr, scfg, plds):
    """All NMAX signals, deterministic (part i = rows i*PART ... ); same order for any final size."""
    g = torch.Generator(device=DEV).manual_seed(SEED)
    idx = torch.randperm(tr["cbf"].numel(), generator=g, device=DEV)[:NMAX]
    cbf, att = tr["cbf"][idx], tr["att"][idx]
    outs = [LT.draw(cbf[i:i + 50_000], att[i:i + 50_000], plds, scfg, sc.snr_ref(), g) for i in range(0, NMAX, 50_000)]
    y, s, sp, sgt, n, snr = (torch.cat([o[j] for o in outs]) for j in range(6))
    return dict(y=y, s=s, sp_norm=sp, sig_true=sgt, n=n, snr=snr, cbf=cbf, att=att)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--time", type=int, default=None)
    ap.add_argument("--check-val", type=int, default=None)
    a = ap.parse_args()
    scfg = sc.cfg_signal()
    plds = torch.tensor(sc.plds_of(3), device=DEV)
    pieces = snr_pieces(scfg)
    logprior, n_prior = BK.prior()
    if a.check_val:
        v = sc.load_signal_set("val", DEV)
        y, s = v["ybar6"][:a.check_val][:, sc.IDX3].float(), v["sig6"][:a.check_val][:, sc.IDX3].float()
        cbf, att = v["cbf"][:a.check_val].cpu().numpy(), v["att"][:a.check_val].cpu().numpy()
        t0 = time.time()
        mine = posterior(y, s, torch.full((y.shape[0],), 4.0, device=DEV), plds, logprior, pieces)
        t1 = time.time()
        e06 = BK.bayes(y, s, plds, logprior)
        t2 = time.time()

        def m(t, p):
            return dict(RMSE=float(np.sqrt(((p - t) ** 2).mean())), MAE=float(np.abs(p - t).mean()))
        res = dict(n=a.check_val, set="val (first signals; N = 4, SNR log-U 2-60)",
                   distill_posterior=dict(CBF_mean=m(cbf, mine["cbf_mean"]), CBF_median=m(cbf, mine["cbf_median"]),
                                          ATT_mean=m(att, mine["att_mean"]), ATT_median=m(att, mine["att_median"])),
                   e06_posterior=dict(CBF_mean=m(cbf, e06["mc"]), CBF_median=m(cbf, e06["dc"]),
                                      ATT_mean=m(att, e06["ma"]), ATT_median=m(att, e06["da"])),
                   max_abs_diff_mean=dict(CBF=float(np.abs(mine["cbf_mean"] - e06["mc"]).max()),
                                          ATT=float(np.abs(mine["att_mean"] - e06["ma"]).max())),
                   ms_per_signal=dict(distill=1e3 * (t1 - t0) / a.check_val, e06=1e3 * (t2 - t1) / a.check_val))
        (HERE / "distill_val_check.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    tr = ST.load_train(DEV)
    sig = make_signals(tr, scfg, plds)
    del tr
    OUT.mkdir(parents=True, exist_ok=True)
    n_tot = a.time or a.n or NMAX
    assert n_tot % PART == 0 and n_tot <= NMAX
    man_p = OUT / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else dict(files=[], sha256={})
    t_all = time.time()
    for pi in range(n_tot // PART):
        fn = f"part{pi:03d}.npz"
        if fn in man["files"] and (OUT / fn).exists():
            continue
        t0 = time.time()
        sl = slice(pi * PART, (pi + 1) * PART)
        d = {k: v[sl] for k, v in sig.items()}
        nf = ~torch.isfinite(d["snr"])
        post = posterior(d["y"], d["s"], d["n"], plds, logprior, pieces)
        cb, at = d["cbf"].cpu().numpy(), d["att"].cpu().numpy()
        nfm = nf.cpu().numpy()
        for k, tv, q in (("cbf", cb, QC), ("att", at, QA)):           # noise-free: point mass at the truth
            post[f"{k}_mean"][nfm] = tv[nfm]
            post[f"{k}_median"][nfm] = tv[nfm]
            post[f"{k}_var"][nfm] = q
        post["lc_mean"][nfm] = np.log1p(np.clip(cb[nfm], 0, None))
        post["lc_var"][nfm] = QC / (1 + np.clip(cb[nfm], 0, None)) ** 2
        arr = {k: v.float().cpu().numpy() for k, v in d.items()}
        arr["snr"] = np.where(np.isfinite(arr["snr"]), arr["snr"], np.float32(0)).astype(np.float32)  # 0 = noise-free
        arr.update({k: v.astype(np.float32) for k, v in post.items()})
        np.savez(OUT / fn, **arr)
        man["files"].append(fn)
        man["sha256"][fn] = sha(OUT / fn)
        dt = time.time() - t0
        man.setdefault("part_s", {})[fn] = dt
        man.update(seed=SEED, part=PART, n=len(man["files"]) * PART, n_prior=n_prior, snr_pieces=pieces,
                   grid="CBF 0-150 step 0.25 x ATT 0.3-3.8 step 0.0125", plds=sc.plds_of(3),
                   noise_free="targets = truth (var = step^2 / 12)", snr_zero_means="noise-free",
                   keys=sorted(arr), generated=time.strftime("%Y-%m-%d %H:%M"))
        h = hashlib.sha256("".join(man["sha256"][f] for f in man["files"]).encode()).hexdigest()
        man["sha256_all"] = h
        man_p.write_text(json.dumps(man, indent=1))
        print(f"{fn}: {dt:.1f} s ({1e3 * dt / PART:.2f} ms/signal), noise-free {int(nf.sum())}, total {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
