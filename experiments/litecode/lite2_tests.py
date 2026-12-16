"""KIRA-Lite L2 unit tests. Usage: python experiments/litecode/lite2_tests.py
  1 KiraLite2(cbf_space='log') == KiraLite exactly (same weights, all outputs)
  2 log1p variant [E124]: permutation invariance and K=3 vs masked K=6 exact; scale equivariance of CBF REPORTED (approximate
    by design), ATT invariance exact; finite forward / backward incl. sigma_hat -> 0; log(CBF + 1) NLL = scipy
  3 lite2 loss with no option set == lite_train.lite_loss exactly (loss and gradients), with / without distillation
  4 [E123] point loss is scale-equivariant: loss(c y, c sigma, c CBF) == loss(y, sigma, CBF) (log model)
  5 [E122] gate weights: 1 below SNR 8, linear to 0 at 15, 0 above / noise-free / CBF SD < 2 grid steps
  6 parameter count unchanged (24,861 + 49 aux) for both spaces
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_train as LT  # noqa: I001  (envguard first via sig_common)

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import norm  # noqa: E402

import lite2_model as L2M  # noqa: E402
import lite2_train as L2T  # noqa: E402
import lite_losses as LL  # noqa: E402
import lite_model as LM  # noqa: E402
import lite_tests as T1  # noqa: E402
import sig_common as sc  # noqa: E402
import sig_train as ST  # noqa: E402

DEV = "cuda"
FAIL = []
REPORT = {}


def check(name, ok, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name} {msg}")
    if not ok:
        FAIL.append(name)


def main():
    torch.manual_seed(0)
    p3 = torch.tensor(sc.plds_of(3), device=DEV, dtype=torch.float64)
    y, s = T1.signals(4096, p3.float())
    y, s = y.double(), s.double()
    base = T1.perturbed_net()
    # 1 log == KiraLite
    n2 = L2M.KiraLite2("log").to(DEV).double().eval()
    n2.load_state_dict(base.state_dict())
    with torch.no_grad():
        o, o2 = base(y, s, p3), n2(y, s, p3)
    d = max(float((o[k] - o2[k]).abs().max()) for k in o)
    check("1 KiraLite2(log) == KiraLite", d == 0.0, f"max abs diff {d:.1e}")
    # 2 log1p
    n1 = L2M.KiraLite2("log1p").to(DEV).double().eval()
    n1.load_state_dict(base.state_dict())
    with torch.no_grad():
        o = n1(y, s, p3)
        w = max(max(T1.rel(n1(y[:, pp], s[:, pp], p3[pp])[k], o[k]) for k in T1.KEYS) for pp in ([2, 0, 1], [1, 2, 0], [2, 1, 0]))
        check("2 log1p permutation invariance", w <= 1e-5, f"max rel {w:.2e}")
        p6 = torch.tensor(sc.plds_of(6), device=DEV, dtype=torch.float64)
        y6 = torch.randn(y.shape[0], 6, device=DEV, dtype=torch.float64)
        s6 = torch.rand(y.shape[0], 6, device=DEV, dtype=torch.float64)
        y6[:, sc.IDX3], s6[:, sc.IDX3] = y, s
        km = torch.zeros(1, 6, dtype=torch.bool, device=DEV)
        km[0, sc.IDX3] = True
        w6 = max(T1.rel(n1(y6, s6, p6, kmask=km)[k], o[k]) for k in T1.KEYS)
        check("2 log1p K=3 vs masked K=6", w6 <= 1e-5, f"max rel {w6:.2e}")
        eq, inv = {}, 0.0
        for c in (3.7, 0.21, 40.0):
            oc = n1(c * y, c * s, p3)
            r = ((oc["cbf"] - c * o["cbf"]).abs() / (c * o["cbf"]).clamp(min=1e-6))
            eq[str(c)] = dict(max_rel=float(r.max()), median_rel=float(r.median()), mean_rel=float(r.mean()))
            inv = max(inv, *(T1.rel(oc[k], o[k]) for k in ("att", "att_var", "pi", "mu", "logvar", "nu")))
        REPORT["E124_equivariance_error"] = eq
        print("      log1p CBF scale-equivariance error (expected, by design): " + "; ".join(
            f"c={c}: max rel {v['max_rel']:.3e}, median {v['median_rel']:.3e}" for c, v in eq.items()))
        check("2 log1p ATT scale invariance (exact)", inv <= 1e-5, f"max rel {inv:.2e}")
    nf = L2M.KiraLite2("log1p").to(DEV)
    yf, sf = T1.signals(512, p3.float())
    ok = True
    for ss in (sf, torch.zeros_like(sf), torch.full_like(sf, 1e-9)):
        nf.zero_grad()
        oo = nf(yf, ss, p3.float())
        loss = L2T.lcbf1p_nll(oo, 10 + 90 * torch.rand(512, device=DEV)).mean() + oo["cbf"].mean() + oo["lc_var"].mean()
        loss.backward()
        ok &= bool(torch.isfinite(loss)) and all(p.grad is None or torch.isfinite(p.grad).all() for p in nf.parameters())
    check("2 log1p forward / backward finite (incl. sigma_hat -> 0)", ok)
    B = 64
    t = torch.rand(B, dtype=torch.float64) * 100
    oc = dict(mix_logit=torch.randn(B, 2, dtype=torch.float64), mix_m=torch.randn(B, 2, dtype=torch.float64) + 3.5,
              mix_v=torch.rand(B, 2, dtype=torch.float64) * 0.3 + 0.01)
    wq = torch.softmax(oc["mix_logit"], 1).numpy()
    ref = -np.log((wq * norm.pdf(np.log1p(t.numpy())[:, None], oc["mix_m"].numpy(), np.sqrt(oc["mix_v"].numpy()))).sum(1))
    dn = float(np.abs(L2T.lcbf1p_nll(oc, t).numpy() - ref).max())
    check("2 log(CBF + 1) NLL vs scipy (target cast to fp32)", dn < 1e-5, f"max abs {dn:.1e}")
    # 3 lite2 loss with no options == lite_train loss (and with distillation, no gate)
    LT.CFG.clear()
    LT.CFG.update(sig_med_floor=0.0, beta_nll=1.0, resynth_sigma_floor_snr=200.0)
    LT.G.update(plds_list=sc.plds_of(3), wr=torch.tensor(ST.resynth_plds(3), device=DEV), clip=10.0, sd_cbf=18.1, sd_att=0.8, sd_lc=0.6)
    lam = dict(regime=0.2, aux=0.1, resynth=0.1, distill=1.0)
    torch.manual_seed(1)
    netA = L2M.KiraLite2("log").to(DEV)
    netB = L2M.KiraLite2("log").to(DEV)
    netB.load_state_dict(netA.state_dict())
    pf = p3.float()
    cbf = 5 + 90 * torch.rand(512, device=DEV)
    att = 0.4 + 3.2 * torch.rand(512, device=DEV)
    yy = T1.ph.buxton(cbf[:, None], att[:, None], pf[None])
    ss = 0.05 * yy.norm(dim=1, keepdim=True).expand_as(yy).contiguous()
    yy = yy + ss * torch.randn_like(yy)
    sp = torch.full((512,), 1e-3, device=DEV)
    sgt = torch.full((512,), 5e-4, device=DEV)
    b = dict(lc_mean=torch.log1p(cbf[:256]), lc_var=torch.full((256,), 0.01, device=DEV), att_mean=att[:256], att_var=torch.full((256,), 0.02, device=DEV))
    worst = 0.0
    for nd, bb in ((0, None), (256, b)):
        la, _, _ = LT.lite_loss(netA, yy, ss, pf, cbf, att, sp, sgt, lam, nd, bb)
        lb, _, _ = L2T.lite_loss(netB, yy, ss, pf, cbf, att, sp, sgt, lam, nd, bb)
        netA.zero_grad()
        netB.zero_grad()
        la.backward()
        lb.backward()
        gd = max(float((pa.grad - pb.grad).abs().max()) for pa, pb in zip(netA.parameters(), netB.parameters()))
        worst = max(worst, abs(float(la - lb)), gd)
    check("3 lite2 loss (no options) == lite_train loss and gradients", worst == 0.0, f"max diff {worst:.1e}")
    # 4 E123 point loss equivariance
    LT.CFG.update(point_lambda=0.2, point_kappa=3101.66, point_delta=1.0)
    netA.eval()
    with torch.no_grad():
        o = netA(yy, ss, pf)
        pt = L2T.point_term(o, cbf)
        we = 0.0
        for c in (3.7, 0.21):
            oc_ = netA(c * yy, c * ss, pf)
            we = max(we, float(((L2T.point_term(oc_, c * cbf) - pt).abs() / pt.abs().clamp(min=1e-6)).max()))
    check("4 E123 point loss scale-equivariant", we <= 1e-4, f"max rel {we:.2e} (fp32)")
    l0, _, _ = L2T.lite_loss(netA, yy, ss, pf, cbf, att, sp, sgt, lam)
    check("4 E123 loss finite", bool(torch.isfinite(l0)), f"loss {float(l0):.4f}, mean point term {float(pt.mean()):.4f}")
    LT.CFG.pop("point_lambda")
    # 5 gate
    snr = torch.tensor([0.0, 2.0, 7.9, 8.0, 11.5, 15.0, 30.0, 5.0])
    var = torch.tensor([1e-4, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 0.2 ** 2])
    wg = L2T.gate_weights(snr, var, dict(snr_full=8, snr_zero=15, min_cbf_sd_steps=2))
    exp_w = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0])
    check("5 E122 gate weights", torch.allclose(wg, exp_w), str([round(float(x), 3) for x in wg]))
    # 6 params
    r1, r2 = LM.param_report(L2M.KiraLite2("log")), LM.param_report(L2M.KiraLite2("log1p"))
    check("6 params unchanged", r1 == r2 and r1["inference"] == 24_861 and r1["total"] == 24_910, str(r2))
    (HERE / "lite2_tests_report.json").write_text(json.dumps(REPORT, indent=1))
    print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
