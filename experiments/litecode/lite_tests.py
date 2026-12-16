"""KIRA-Lite unit tests (must pass before training). Usage: python experiments/litecode/lite_tests.py
  1 PLD-permutation invariance (max rel diff <= 1e-5)
  2 joint scale equivariance: (y, sigma_hat) x c -> CBF x c, ATT / variances unchanged (<= 1e-5)
  3 K = 3 vs K = 6 with the 3 extra PLDs masked (garbage values) give the same outputs (<= 1e-5)
  4 forward / backward finite, including sigma_hat -> 0 (0, 1e-9) and y -> 0
  5 mixture NLLs equal a numerical reference (scipy), and gradcheck in float64
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import norm  # noqa: E402

import lite_losses as LL  # noqa: E402
import physics as ph  # noqa: E402
import sig_common as sc  # noqa: E402

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ("cbf", "att", "att_var", "pi", "mu", "logvar", "mix_v", "mix_logit", "lc_var", "cbf_var", "log_cbf", "nu")
FAIL = []


def rel(a, b):
    return float(((a - b).abs() / (b.abs() + 1e-6)).max())


def check(name, ok, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name} {msg}")
    if not ok:
        FAIL.append(name)


def signals(n, plds):
    cbf = 10 + 90 * torch.rand(n, device=DEV)
    att = 0.4 + 3.2 * torch.rand(n, device=DEV)
    y = ph.buxton(cbf[:, None], att[:, None], plds[None]).float()
    s = (0.02 + 0.2 * torch.rand(n, len(plds), device=DEV)) * y.norm(dim=1, keepdim=True)
    y = y + s * torch.randn_like(y)
    return y, s


def perturbed_net():
    net = LM.KiraLite().to(DEV).double()
    with torch.no_grad():                       # non-trivial values in the zero-initialised layers
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return net.eval()


def main():
    net = perturbed_net()
    p3 = torch.tensor(sc.plds_of(3), device=DEV, dtype=torch.float64)
    y, s = signals(4096, p3.float())
    y, s = y.double(), s.double()
    with torch.no_grad():
        o = net(y, s, p3)
        # 1 permutation
        worst = 0.0
        for perm in ([2, 0, 1], [1, 2, 0], [2, 1, 0]):
            op = net(y[:, perm], s[:, perm], p3[perm])
            worst = max(worst, max(rel(op[k], o[k]) for k in KEYS))
        check("1 PLD-permutation invariance", worst <= 1e-5, f"max rel {worst:.2e}")
        # 2 scale equivariance
        worst_c = worst_i = 0.0
        for c in (3.7, 0.21, 40.0):
            oc = net(c * y, c * s, p3)
            worst_c = max(worst_c, rel(oc["cbf"], c * o["cbf"]), rel(oc["cbf_var"], c ** 2 * o["cbf_var"]),
                          rel(oc["log_cbf"] - np.log(c), o["log_cbf"]))
            worst_i = max(worst_i, *(rel(oc[k], o[k]) for k in ("att", "att_var", "pi", "mu", "logvar", "mix_v", "nu")))
        check("2 CBF scale equivariance", worst_c <= 1e-5, f"max rel {worst_c:.2e}")
        check("2 ATT / variance scale invariance", worst_i <= 1e-5, f"max rel {worst_i:.2e}")
        # 3 K = 3 vs masked K = 6
        p6 = torch.tensor(sc.plds_of(6), device=DEV, dtype=torch.float64)
        idx = sc.IDX3
        y6 = torch.randn(y.shape[0], 6, device=DEV, dtype=torch.float64)          # garbage at the masked PLDs
        s6 = torch.rand(y.shape[0], 6, device=DEV, dtype=torch.float64)
        y6[:, idx], s6[:, idx] = y, s
        km = torch.zeros(1, 6, dtype=torch.bool, device=DEV)
        km[0, idx] = True
        o6 = net(y6, s6, p6, kmask=km)
        assert torch.allclose(p6[idx], p3)
        w6 = max(rel(o6[k], o[k]) for k in KEYS)
        check("3 K=3 vs masked K=6", w6 <= 1e-5, f"max rel {w6:.2e}")
    # 4 finite forward / backward, sigma_hat -> 0, y -> 0 (float32, training precision)
    netf = LM.KiraLite().to(DEV)
    p3f = p3.float()
    yf, sf = signals(512, p3f)
    ok = True
    for nm, (yy, ss) in dict(normal=(yf, sf), sig0=(yf, torch.zeros_like(sf)), sig1e9=(yf, torch.full_like(sf, 1e-9)),
                             y0=(torch.zeros_like(yf), sf), floored=(yf, sc.floor_sig(yf, torch.zeros_like(sf)))).items():
        netf.zero_grad()
        oo = netf(yy, ss, p3f)
        cbf_t = 10 + 90 * torch.rand(512, device=DEV)
        att_t = 0.4 + 3.2 * torch.rand(512, device=DEV)
        tt = LL.truth_terms(oo, cbf_t, att_t, sc.regime(att_t, sc.plds_of(3)), beta=1.0)
        e2, m = LL.aux_term(oo, torch.full_like(cbf_t, 1e-3))
        b = dict(lc_mean=torch.log1p(cbf_t), lc_var=torch.full_like(cbf_t, 0.01), att_mean=att_t, att_var=torch.full_like(att_t, 0.01))
        loss = sum(v.mean() for v in tt.values()) + (e2 * m).mean() + LL.distill_terms(oo, b, 0.5, 0.7).mean() \
            + ((netf.resynth(oo, p3f) - yy) ** 2).mean()
        loss.backward()
        fin = all(torch.isfinite(v).all() for v in oo.values() if torch.is_tensor(v)) and bool(torch.isfinite(loss))
        gfin = all(p.grad is None or torch.isfinite(p.grad).all() for p in netf.parameters())
        print(f"      {nm}: loss {float(loss):.4f} outputs finite {fin} grads finite {gfin}")
        ok = ok and fin and gfin
    check("4 forward / backward finite (incl. sigma_hat -> 0, y -> 0)", ok)
    # 5 mixture NLL vs numerical reference
    B = 64
    t = torch.randn(B, dtype=torch.float64) + 1.5
    lg = torch.randn(B, 3, dtype=torch.float64)
    mu = torch.randn(B, 3, dtype=torch.float64) + 1.5
    var = torch.rand(B, 3, dtype=torch.float64) * 0.5 + 0.01
    nll = LL.mix_nll(t, lg, mu, var).numpy()
    w = torch.softmax(lg, 1).numpy()
    ref = -np.log((w * norm.pdf(t.numpy()[:, None], mu.numpy(), np.sqrt(var.numpy()))).sum(1))
    d = float(np.abs(nll - ref).max())
    check("5 ATT mixture NLL vs scipy", d < 1e-10, f"max abs {d:.1e}")
    oo = dict(router_logits=lg, mu=mu, logvar=var.log())
    d2 = float(np.abs(LL.att_nll(oo, t).numpy() - ref).max())
    oc = dict(mix_logit=lg[:, :2], mix_m=mu[:, :2], mix_v=var[:, :2])
    cbf = torch.exp(t) + 0.5
    w2 = torch.softmax(lg[:, :2], 1).numpy()
    ref2 = -np.log((w2 * norm.pdf(np.log(cbf.numpy())[:, None], mu[:, :2].numpy(), np.sqrt(var[:, :2].numpy()))).sum(1))
    d3 = float(np.abs(LL.lcbf_nll(oc, cbf).numpy() - ref2).max())
    # numerical integral: the log-CBF mixture density integrates to 1 over log CBF
    grid = torch.linspace(-10, 12, 200001, dtype=torch.float64)
    dens = torch.exp(-LL.mix_nll(grid, lg[:1, :2].expand(grid.numel(), 2), mu[:1, :2].expand(grid.numel(), 2),
                                 var[:1, :2].expand(grid.numel(), 2)))
    integ = float(torch.trapezoid(dens, grid))
    check("5 att_nll / lcbf_nll vs scipy (targets cast to fp32), density integrates to 1", d2 < 1e-5 and d3 < 1e-5 and abs(integ - 1) < 1e-6,
          f"{d2:.1e} {d3:.1e} integral {integ:.8f}")
    lg_, mu_, var_ = (x.clone().requires_grad_() for x in (lg[:8], mu[:8], var[:8]))
    gc = torch.autograd.gradcheck(lambda a, b, c: LL.mix_nll(t[:8], a, b, c), (lg_, mu_, var_))
    kl_ok = torch.autograd.gradcheck(lambda a, b: LL.gauss_kl(t[:8], var[:8, 0], a, b),
                                     (mu[:8, 0].clone().requires_grad_(), var[:8, 1].clone().requires_grad_()))
    # KL vs Monte-Carlo
    g = torch.Generator().manual_seed(1)
    x = 0.3 + 0.5 * torch.randn(2_000_000, generator=g, dtype=torch.float64)
    mc = float((torch.distributions.Normal(0.3, 0.5).log_prob(x) - torch.distributions.Normal(-0.1, 0.8).log_prob(x)).mean())
    kl = float(LL.gauss_kl(torch.tensor(0.3), torch.tensor(0.25), torch.tensor(-0.1), torch.tensor(0.64)))
    check("5 gradchecks (NLL, KL) and KL vs Monte-Carlo", gc and kl_ok and abs(mc - kl) < 2e-3, f"KL {kl:.5f} MC {mc:.5f}")
    rep = LM.param_report(LM.KiraLite())
    check("params <= 25k", rep["total"] <= 25_000, str(rep))
    print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
