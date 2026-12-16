"""KIRA-Lite L3 Step D1: semi-analytic Bayes (SA-Bayes) = E06's posterior on a 1-D ATT grid with the CBF integral in
closed form (experiments/E129_sa_bayes/README.md; check rule written there before any run).
Model and prior exactly as E06 (bayes_kira): one sigma shared by the PLDs, N = 4, sigma log-U over SNR 2-60 integrated out
analytically, prior = the 601 x 281 training-truth histogram, raw sigma_hat. Buxton is linear in CBF (S = c k(ATT)), so per ATT
node j: sum_k (y_k - c k_jk)^2 = ||k_j||^2 (c - c_hat_j)^2 + R_j; log g(A) = -a log A + log[P(a, A/smin^2) - P(a, A/smax^2)] is
tabulated once (it depends on the signal only through A).
Usage: python experiments/litecode/l3_sa_bayes.py --check-val     (first 20k val vs the cached E06 val posterior)
       python experiments/litecode/l3_sa_bayes.py --time          (GPU s per 1M on the 100k test_signal subset; timing only)
       python experiments/litecode/l3_sa_bayes.py --test          (once: test_signal 100k + levels 10-50 vs E06's cached preds)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001,F401  (envguard first via sig_common)

sys.path.insert(0, str(HERE.parent / "e7code"))
sys.path.insert(0, str(ROOT / "experiments" / "E06_bayes_kira"))
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.special import gammainc, gammaincc  # noqa: E402

import bayes_kira as BK  # noqa: E402
import e7lib as E  # noqa: E402
import physics as ph  # noqa: E402
import sig_common as sc  # noqa: E402

OUT = E.EXP / "E129_sa_bayes"
N_AVG = 4
U0, U1, NT = -46.0, 2.0, 16384
N_CHECK = 20_000


class SABayes:
    def __init__(self, plds, logprior=None, dev="cuda", snr_range=(2.0, 60.0), n_avg=N_AVG):
        self.dev = dev
        w = torch.as_tensor(plds, dtype=torch.float64, device=dev)
        self.K = w.numel()
        self.N = float(n_avg)
        self.a = self.N * self.K / 2.0
        self.cg = BK.CG.to(dev)                                                   # [601] float32
        self.ag = BK.AG.to(dev)                                                   # [281]
        self.k = ph.buxton(torch.ones(281, 1, dtype=torch.float64, device=dev), self.ag.double()[:, None], w[None])  # [281, K]
        self.k2 = (self.k ** 2).sum(1)                                            # [281] float64
        if logprior is None:
            logprior, _ = BK.prior()
        self.lprior = logprior.reshape(601, 281).t().contiguous().to(dev)        # [ATT 281, CBF 601] float32
        ref = sc.snr_ref()
        smin, smax = ref / snr_range[1], ref / snr_range[0]
        u = np.linspace(U0, U1, NT)
        A = np.exp(u)
        x1, x2 = A / smin ** 2, A / smax ** 2                                     # x1 > x2
        p1, p2 = gammainc(self.a, x1), gammainc(self.a, x2)
        win = np.where(p1 < 0.5, p1 - p2, gammaincc(self.a, x2) - gammaincc(self.a, x1))
        self.tab = torch.tensor(-self.a * u + np.log(np.maximum(win, 1e-300)), dtype=torch.float32, device=dev)
        self.h = (U1 - U0) / (NT - 1)

    def logg(self, lA):
        x = ((lA - U0) / self.h).clamp(0, NT - 1 - 1e-3)
        i = x.floor()
        f = x - i
        i = i.long()
        t0 = self.tab[i]
        return t0 + f * (self.tab[i + 1] - t0)

    @torch.no_grad()
    def log_post(self, y, s):
        """y, s [n, K] (raw sigma_hat) -> unnormalised log posterior [n, 281 (ATT), 601 (CBF)] float32."""
        yy, ss = y.double(), s.double()
        yk = yy @ self.k.t()                                                       # [n, 281]
        chat = yk / self.k2
        base = ((yy ** 2).sum(1, keepdim=True) - yk * chat).clamp(min=0) + (self.N - 1) * (ss ** 2).sum(1, keepdim=True)
        q = (self.cg[None, None, :] - chat.float()[:, :, None]).square_()
        q.mul_(self.k2.float()[None, :, None]).add_(base.float()[:, :, None]).mul_(self.N / 2.0)
        lp = self.logg(q.log_())
        lp.add_(self.lprior[None])
        return lp

    @torch.no_grad()
    def __call__(self, y, s, chunk=64):
        out = {k: [] for k in ("mc", "ma", "dc", "da", "sc", "sa")}
        for i in range(0, y.shape[0], chunk):
            lp = self.log_post(y[i:i + chunk], s[i:i + chunk])
            n = lp.shape[0]
            lp.sub_(lp.reshape(n, -1).max(1).values[:, None, None]).exp_()
            z = lp.sum((1, 2))
            pa = lp.sum(2) / z[:, None]                                            # [n, 281]
            pc = lp.sum(1) / z[:, None]                                            # [n, 601]
            for nm, p, g in (("c", pc, self.cg), ("a", pa, self.ag)):
                mu = (p * g).sum(1)
                out[f"m{nm}"].append(mu)
                out[f"s{nm}"].append(((p * (g - mu[:, None]) ** 2).sum(1)).clamp(min=0).sqrt())
                out[f"d{nm}"].append(BK._median(p, g))
        return {k: torch.cat(v).double().cpu().numpy() for k, v in out.items()}


def summary(t, p):
    m = E.metrics(t, p)
    return dict(RMSE=m["RMSE"], MAE=m["MAE"], Bias=m["Bias"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-val", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sab = SABayes(sc.plds_of(3))
    if a.check_val:
        v = sc.load_signal_set("val", "cuda")
        y, s = v["ybar6"][:N_CHECK][:, sc.IDX3].float(), v["sig6"][:N_CHECK][:, sc.IDX3].float()
        t = {"CBF": v["cbf"][:N_CHECK].double().cpu().numpy(), "ATT": v["att"][:N_CHECK].double().cpu().numpy()}
        torch.cuda.synchronize()
        t0 = time.time()
        p = sab(y, s)
        torch.cuda.synchronize()
        dt = time.time() - t0
        with np.load(E.EXP / "E70_diag" / "bayes_val_pld3.npz") as z:
            e06 = {k: z[k][:N_CHECK].astype(np.float64) for k in ("mc", "ma", "dc", "da")}
        res = dict(n=N_CHECK, set="val first 20,000 (N = 4, SNR log-U 2-60), raw sigma_hat as E06", s_per_1M_shared_gpu=dt / N_CHECK * 1e6, agree={})
        ok = True
        for tg, mk, dk in (("CBF", "mc", "dc"), ("ATT", "ma", "da")):
            sa, eo = summary(t[tg], p[mk]), summary(t[tg], e06[mk])
            rel = sa["RMSE"] / eo["RMSE"] - 1
            ok &= abs(rel) <= 0.005
            res["agree"][tg] = dict(SA_mean=sa, E06_mean=eo, rel_RMSE_diff=rel, within_0p5pct=bool(abs(rel) <= 0.005),
                                    SA_median=summary(t[tg], p[dk]), E06_median=summary(t[tg], e06[dk]),
                                    max_abs_diff_mean=float(np.abs(p[mk] - e06[mk]).max()), mean_abs_diff_mean=float(np.abs(p[mk] - e06[mk]).mean()),
                                    max_abs_diff_median=float(np.abs(p[dk] - e06[dk]).max()),
                                    argmax_mean=int(np.abs(p[mk] - e06[mk]).argmax()))
        res["matches_E06"] = bool(ok)
        res["posterior_sd_rms"] = dict(CBF=float(np.sqrt((p["sc"] ** 2).mean())), ATT=float(np.sqrt((p["sa"] ** 2).mean())))
        (OUT / "check_val.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    if a.time:
        X = E.load_e06_sets()["test_signal"]
        y, s = X["ybar6"][:, sc.IDX3].float(), X["sig6"][:, sc.IDX3].float()
        sab(y[:2000], s[:2000])
        torch.cuda.synchronize()
        t0 = time.time()
        sab(y, s)
        torch.cuda.synchronize()
        dt = time.time() - t0
        r = dict(n=int(y.shape[0]), s_per_1M=dt / y.shape[0] * 1e6, ms_per_signal=dt / y.shape[0] * 1e3,
                 gpu=torch.cuda.get_device_name(0), when=time.strftime("%Y-%m-%d %H:%M"), note="timing only (no metrics computed)")
        (OUT / "timing.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
    if a.test:
        if (OUT / "results.json").exists():
            raise SystemExit("results.json exists: the test sets are evaluated once")
        chk = json.loads((OUT / "check_val.json").read_text())
        if not chk["matches_E06"]:
            raise SystemExit("SA-Bayes does not match E06 on val: not tested (README rule)")
        res = dict(sets={}, note="SA-Bayes = E06's estimator computed semi-analytically; E06 = its cached predictions")
        save = {}
        for sname, X in E.load_e06_sets().items():
            y, s = X["ybar6"][:, sc.IDX3].float(), X["sig6"][:, sc.IDX3].float()
            p = sab(y, s)
            bp = E.e06_preds(sname, 3)
            t = {"CBF": X["cbf"].double().cpu().numpy(), "ATT": X["att"].double().cpu().numpy()}
            r = {}
            for tg, mk, dk in (("CBF", "mc", "dc"), ("ATT", "ma", "da")):
                r[tg] = dict(SA_mean=summary(t[tg], p[mk]), E06_mean=summary(t[tg], bp[mk]), SA_median=summary(t[tg], p[dk]),
                             E06_median=summary(t[tg], bp[dk]), SA_minus_E06_RMSE=E.paired(t[tg], p[mk], bp[mk], seed=41)["RMSE"],
                             max_abs_diff_mean=float(np.abs(p[mk] - bp[mk]).max()))
            if sname == "test_signal":
                snr = X["snr"].double().cpu().numpy()
                r["bins"] = {}
                for nm, lo, hi in E.SNR_BINS:
                    m = (snr >= lo) & (snr < hi)
                    r["bins"][nm] = {tg: dict(SA=summary(t[tg][m], p[mk][m]), E06=summary(t[tg][m], bp[mk][m]))
                                     for tg, mk in (("CBF", "mc"), ("ATT", "ma"))}
            res["sets"][sname] = r
            for k_, v_ in p.items():
                save[f"{sname}__{k_}"] = v_.astype(np.float32)
        np.savez_compressed(OUT / "test_preds.npz", **save)
        (OUT / "results.json").write_text(json.dumps(res, indent=1))
        L = ["# E129 SA-Bayes: test (once). Posterior mean (RMSE) / median (MAE); E06 = cached E06 predictions on the same signals.", "",
             "| set | CBF RMSE SA | E06 | SA − E06 (CI) | CBF MAE (median) SA | E06 | ATT RMSE SA | E06 | ATT MAE (median) SA | E06 | max |ΔCBF| | max |ΔATT| |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for sname, r in res["sets"].items():
            c, at = r["CBF"], r["ATT"]
            d = c["SA_minus_E06_RMSE"]
            L.append(f"| {sname} | {c['SA_mean']['RMSE']:.4f} | {c['E06_mean']['RMSE']:.4f} | {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] | "
                     f"{c['SA_median']['MAE']:.4f} | {c['E06_median']['MAE']:.4f} | {at['SA_mean']['RMSE']:.4f} | {at['E06_mean']['RMSE']:.4f} | "
                     f"{at['SA_median']['MAE']:.4f} | {at['E06_median']['MAE']:.4f} | {c['max_abs_diff_mean']:.3f} | {at['max_abs_diff_mean']:.4f} |")
        L += ["", "test_signal by SNR bin (posterior mean):", "", "| bin | CBF RMSE SA | E06 | CBF bias SA | E06 | ATT RMSE SA | E06 |", "|---|---|---|---|---|---|---|"]
        for nm, q in res["sets"]["test_signal"]["bins"].items():
            L.append(f"| {nm} | {q['CBF']['SA']['RMSE']:.4f} | {q['CBF']['E06']['RMSE']:.4f} | {q['CBF']['SA']['Bias']:+.3f} | {q['CBF']['E06']['Bias']:+.3f} | "
                     f"{q['ATT']['SA']['RMSE']:.4f} | {q['ATT']['E06']['RMSE']:.4f} |")
        (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))


if __name__ == "__main__":
    main()
