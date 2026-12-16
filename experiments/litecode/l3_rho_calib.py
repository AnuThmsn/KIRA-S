"""KIRA-Lite L3 Step B: post-hoc rho-calibration of L0's CBF (no retraining). Method and decision rule fixed in
experiments/E128_rho_calib/README.md before this ran.
  c' = c_hat * exp(f(rho)), rho = the model's nu; f = cubic LSQ spline (6 interior knots at the rho quantiles 1/7..6/7,
  8 knots with the boundaries) fitted per E120 seed on val signals 0-99,999 with CBF_true >= 5, target log c - log c_hat;
  above the fit range f = f(rho_hi), below f(rho_lo) exp(2 (rho - rho_lo)).
  Judged on val signals 100,000-199,999 per SNR bin (paired 95 % block-bootstrap CIs, corrected - uncorrected).
Usage: python experiments/litecode/l3_rho_calib.py -> experiments/E128_rho_calib/results.json, tables.md, rho_calib.png"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

sys.path.insert(0, str(HERE.parent / "e7code"))
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.interpolate import BSpline, LSQUnivariateSpline  # noqa: E402

import common  # noqa: E402
import e7lib as E  # noqa: E402
import sig_common as sc  # noqa: E402

OUT = E.EXP / "E128_rho_calib"
SEEDS = {"s1": "E120_lite", "s2": "E120_lite_s2", "s3": "E120_lite_s3"}
HALF = 100_000
CMIN = 5.0
CLIP = 1e-3
SCALES = (3.7, 0.21, 40.0)


class RhoCal:
    """f(rho) from a fitted LSQ spline (t, c, k) and its fit range; numpy and torch."""

    def __init__(self, t, c, k, lo, hi):
        self.t, self.c, self.k, self.lo, self.hi = np.asarray(t), np.asarray(c), int(k), float(lo), float(hi)
        self.sp = BSpline(self.t, self.c, self.k, extrapolate=False)
        self.f_lo, self.f_hi = float(self.sp(self.lo)), float(self.sp(self.hi))

    def __call__(self, rho):
        r = np.asarray(rho, np.float64)
        f = self.sp(np.clip(r, self.lo, self.hi))
        f = np.where(r > self.hi, self.f_hi, f)
        return np.where(r < self.lo, self.f_lo * np.exp(2.0 * (r - self.lo)), f)

    def to_json(self):
        return dict(t=self.t.tolist(), c=self.c.tolist(), k=self.k, lo=self.lo, hi=self.hi)

    @classmethod
    def from_json(cls, d):
        return cls(d["t"], d["c"], d["k"], d["lo"], d["hi"])


def fit(rho, target):
    o = np.argsort(rho, kind="stable")
    x, y = rho[o], target[o]
    knots = np.quantile(x, np.arange(1, 7) / 7.0)
    sp = LSQUnivariateSpline(x, y, knots, k=3)
    t, c, k = sp._eval_args
    return RhoCal(t, c, k, x[0], x[-1])


@torch.no_grad()
def run(net, y, s):
    w = torch.tensor(sc.plds_of(3), device="cuda")
    c, a, nu = [], [], []
    for i in range(0, y.shape[0], 50_000):
        o = net(y[i:i + 50_000], s[i:i + 50_000], w)
        c.append(o["cbf"].double())
        a.append(o["att"].double())
        nu.append(o["nu"].double())
    return (torch.cat(x).cpu().numpy() for x in (c, a, nu))


def load(exp):
    net = LM.KiraLite().cuda().eval()
    common.load_weights(net, E.EXP / exp / "ckpt" / "best.pt")
    return net


def main():
    OUT.mkdir(exist_ok=True)
    v = sc.load_signal_set("val", "cuda")
    y, s = sc.inputs(v["ybar6"], v["sig6"], 3, med_frac=0.1)
    t = v["cbf"].double().cpu().numpy()
    ta = v["att"].double().cpu().numpy()
    snr = v["snr"].double().cpu().numpy()
    A, B = slice(0, HALF), slice(HALF, t.size)
    tb, tab_, snrb = t[B], ta[B], snr[B]
    bins = {"all": np.ones(tb.size, bool), **{nm: (snrb >= lo) & (snrb < hi) for nm, lo, hi in E.SNR_BINS}}
    res = dict(fit=dict(half="val 0-99,999", cbf_min=CMIN, method="cubic LSQ spline, 6 interior knots at rho quantiles 1/7..6/7",
                        below="f(lo) exp(2 (rho - lo))", above="f(hi)"), judge="val 100,000-199,999", seeds={})
    curves = {}
    for sk, exp in SEEDS.items():
        net = load(exp)
        c, a, nu = run(net, y, s)
        m = t[A] >= CMIN
        cal = fit(nu[A][m], np.log(np.clip(t[A][m], CLIP, None)) - np.log(np.clip(c[A][m], CLIP, None)))
        cc = c * np.exp(cal(nu))
        ac = a.copy()                                       # ATT untouched by construction
        r = {}
        for b, mm in bins.items():
            r[b] = dict(n=int(mm.sum()), CBF=dict(uncal=E.metrics(tb[mm], c[B][mm]), cal=E.metrics(tb[mm], cc[B][mm]),
                                                  diff=E.paired(tb[mm], cc[B][mm], c[B][mm], seed=31)),
                        ATT=dict(identical=bool(np.array_equal(ac[B][mm], a[B][mm])), RMSE=E.metrics(tab_[mm], a[B][mm])["RMSE"]))
        c1 = r["snr2-5"]["CBF"]["diff"]["RMSE"][2] < 0
        worse = [b for b in ("snr5-10", "snr10-20", "snr20-40", "snr40-60") if r[b]["CBF"]["diff"]["RMSE"][1] > 0]
        c3 = all(q["ATT"]["identical"] for q in r.values())
        # scale test on 10k val signals (float32 model)
        sc_err = {}
        y0, s0 = y[:10_000], s[:10_000]
        c0, _, nu0 = run(net, y0, s0)
        for k in SCALES:
            ck, _, nuk = run(net, y0 * k, s0 * k)
            e_un = np.abs(ck / (k * c0) - 1).max()
            e_cal = np.abs(ck * np.exp(cal(nuk)) / (k * c0 * np.exp(cal(nu0))) - 1).max()
            sc_err[str(k)] = dict(uncal=float(e_un), cal=float(e_cal), max_abs_dnu=float(np.abs(nuk - nu0).max()))
        sc_ok = all(q["cal"] <= q["uncal"] + 1e-6 for q in sc_err.values())
        res["seeds"][sk] = dict(exp=exp, cal=cal.to_json(), strata=r, scale_test=sc_err, scale_test_pass=bool(sc_ok),
                                rule=dict(cbf_2_5_better=bool(c1), worse_bins_above_5=worse, att_untouched=bool(c3)),
                                kept=bool(c1 and not worse and c3))
        grid = np.linspace(-6, 0, 241)
        curves[sk] = (grid, cal(grid), cal.lo, cal.hi)
    res["kept"] = all(q["kept"] for q in res["seeds"].values())
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    f = lambda x, n: f"{x[0]:+.{n}f} [{x[1]:+.{n}f}, {x[2]:+.{n}f}]"  # noqa: E731
    L = ["# E128_rho_calib: L0 + ρ-calibration (post-hoc), judged on val 100,000–199,999", "",
         "| seed | val SNR bin | n | CBF RMSE uncal | cal | diff (cal − uncal) | bias uncal | bias cal | ATT identical |", "|---|---|---|---|---|---|---|---|---|"]
    for sk, q in res["seeds"].items():
        for b, rr in q["strata"].items():
            L.append(f"| {sk} | {b} | {rr['n']} | {rr['CBF']['uncal']['RMSE']:.3f} | {rr['CBF']['cal']['RMSE']:.3f} | {f(rr['CBF']['diff']['RMSE'], 3)} | "
                     f"{rr['CBF']['uncal']['Bias']:+.3f} | {rr['CBF']['cal']['Bias']:+.3f} | {rr['ATT']['identical']} |")
    L += ["", "Scale test (max |ĉ(c·y)/(c·ĉ(y)) − 1| over 10,000 val signals, float32): " + "; ".join(
        f"{sk}: " + ", ".join(f"c={k} uncal {e['uncal']:.1e} cal {e['cal']:.1e}" for k, e in q["scale_test"].items())
        + f" (pass {q['scale_test_pass']})" for sk, q in res["seeds"].items()), ""]
    for sk, q in res["seeds"].items():
        ru = q["rule"]
        L.append(f"- {sk}: (1) SNR 2–5 better {ru['cbf_2_5_better']}; (2) worse bins above 5: {ru['worse_bins_above_5'] or 'none'}; "
                 f"(3) ATT untouched {ru['att_untouched']} → {'KEPT' if q['kept'] else 'NOT KEPT'}")
    L += ["", f"**Correction kept (all three seeds): {res['kept']}**", ""]
    (OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for (sk, (g, fv, lo, hi)), col in zip(curves.items(), ("#2a6fdb", "#d9822b", "#3a9a5b")):
        ax.plot(g, fv, color=col, lw=2, label=f"E120 {sk} (fit range {lo:.2f} to {hi:.2f})")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xlabel("ρ = log(σ̂_pool / ‖y‖)")
    ax.set_ylabel("f(ρ): log-CBF correction")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("ρ-calibration fitted on val 0–99,999 (CBF ≥ 5)")
    fig.tight_layout()
    fig.savefig(OUT / "rho_calib.png", dpi=120)
    plt.close(fig)
    print("\n".join(L))


if __name__ == "__main__":
    main()
