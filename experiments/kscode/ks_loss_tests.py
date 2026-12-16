"""Unit tests for the Part-A losses (ks_losses.py, ks_train.ks_loss_a). PASS/FAIL at the end.
 1 crps_gmm: single Gaussian = closed form sigma[z(2 Phi - 1) + 2 phi - 1/sqrt(pi)]; random mixtures = Monte-Carlo CRPS
   (E|X - y| - E|X - X'| / 2 with 4M samples); torch.autograd.gradcheck (float64)
 2 att_nll_ps / cbf_mix_nll_ps: equal to the original losses (losses.att_nll, ks_train.mix_nll); gradcheck;
   beta-weighted NLL gradcheck with the weight held fixed; beta = 0 weight is exactly 1
 3 full ks_loss on an E78 network and a real training batch: Part-A path with every flag neutral (beta 0, no split,
   NLL, no SNR weights) == original path exactly (loss and every gradient)
 4 split_mv: model outputs identical with / without the switch; NLL term gives zero gradient to the point path
   (r head, g output layer) and the MSE term gives zero gradient to the variance heads
 5 SNR-decade weights: masses sum to 1, E[w] = 1 on drawn training batches, w constant within a decade
Usage: python experiments/kscode/ks_loss_tests.py"""
import ks_train as KT  # noqa: I001  (envguard via ks_model)

import math

import torch

import ks_losses as KL
import losses as L
import sig_common as sc
import sig_train as ST

torch.manual_seed(0)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"[{'ok' if cond else 'FAIL'}] {name} {info}")


def mc_crps(y, w, mu, var, n=4_000_000):
    g = torch.Generator().manual_seed(1)
    comp = torch.multinomial(w, n, replacement=True, generator=g)
    x = mu[comp] + var[comp].sqrt() * torch.randn(n, generator=g, dtype=torch.float64)
    comp2 = torch.multinomial(w, n, replacement=True, generator=g)
    x2 = mu[comp2] + var[comp2].sqrt() * torch.randn(n, generator=g, dtype=torch.float64)
    return float((x - y).abs().mean() - 0.5 * (x - x2).abs().mean())


def main():
    d = torch.float64
    # 1 CRPS
    y = torch.tensor([0.3], dtype=d)
    s = torch.tensor(0.7, dtype=d)
    z = (y - 0.1) / s
    phi = torch.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    exact = float(s * (z * (2 * Phi - 1) + 2 * phi - 1 / math.sqrt(math.pi)))
    got = float(KL.crps_gmm(y, torch.ones(1, 1, dtype=d), torch.full((1, 1), 0.1, dtype=d), (s ** 2).reshape(1, 1)))
    check("CRPS single Gaussian vs closed form", abs(got - exact) < 1e-12, f"{got:.10f} vs {exact:.10f}")
    worst = 0.0
    for t in range(6):
        R = 2 + t % 2
        w = torch.softmax(torch.randn(R, dtype=d), 0)
        mu = torch.randn(R, dtype=d)
        var = torch.exp(torch.randn(R, dtype=d))
        yy = torch.randn(1, dtype=d)
        cf = float(KL.crps_gmm(yy, w[None], mu[None], var[None]))
        mc = mc_crps(yy, w, mu, var)
        worst = max(worst, abs(cf - mc) / abs(mc))
    check("CRPS mixture closed form vs Monte-Carlo (6 random mixtures, R 2-3)", worst < 3e-3, f"max rel diff {worst:.2e}")
    B, R = 7, 3
    args = (torch.randn(B, dtype=d, requires_grad=True), torch.softmax(torch.randn(B, R, dtype=d), 1).requires_grad_(),
            torch.randn(B, R, dtype=d, requires_grad=True), torch.exp(torch.randn(B, R, dtype=d)).requires_grad_())
    check("CRPS gradcheck", torch.autograd.gradcheck(lambda a, b, c, e: KL.crps_gmm(a, b, c, e), args))
    # 2 NLL pieces
    pi = torch.softmax(torch.randn(B, R, dtype=d), 1).requires_grad_()
    mu = torch.randn(B, R, dtype=d, requires_grad=True)
    lv = torch.randn(B, R, dtype=d, requires_grad=True)
    att = torch.rand(B, dtype=d) * 3
    o = dict(pi=pi, mu=mu, logvar=lv)
    check("att_nll_ps mean == losses.att_nll", torch.allclose(KL.att_nll_ps(pi, mu, lv, att).mean(),
                                                               L.att_nll(o, att, torch.ones(B, dtype=torch.bool)), rtol=0, atol=1e-12))
    check("att_nll_ps gradcheck", torch.autograd.gradcheck(lambda p, m, v: KL.att_nll_ps(p, m, v, att), (pi, mu, lv)))
    mm = torch.randn(B, 2, dtype=d, requires_grad=True)
    vv = torch.exp(torch.randn(B, 2, dtype=d)).requires_grad_()
    lg = torch.randn(B, 2, dtype=d, requires_grad=True)
    cbf = torch.rand(B, dtype=d) * 100
    oc = dict(mix_m=mm, mix_v=vv, mix_logit=lg)
    check("cbf_mix_nll_ps mean == ks_train.mix_nll", torch.allclose(KL.cbf_mix_nll_ps(mm, vv, lg, cbf).mean(), KT.mix_nll(oc, cbf),
                                                                     rtol=0, atol=1e-12))
    check("cbf_mix_nll_ps gradcheck", torch.autograd.gradcheck(lambda a, b, c: KL.cbf_mix_nll_ps(a, b, c, cbf), (mm, vv, lg)))
    wfix = KL.beta_w(torch.exp(torch.randn(B, dtype=d)), 0.5)
    check("beta-NLL (weight fixed) gradcheck", torch.autograd.gradcheck(lambda p, m, v: KL.att_nll_ps(p, m, v, att) * wfix, (pi, mu, lv)))
    check("beta = 0 weight is exactly 1", bool((KL.beta_w(torch.rand(B), 0.0) == 1).all()))
    w5 = KL.beta_w(torch.tensor([0.01, 0.04, 0.09]), 0.5)
    check("beta = 0.5 weight = sigma / mean(sigma)", torch.allclose(w5, torch.tensor([0.1, 0.2, 0.3]) / 0.2))
    # 3 full loss, neutral Part-A path == original path
    dev = "cuda"
    scfg = sc.cfg_signal()
    KT.CFG.clear()
    KT.CFG.update(dict(scfg, k=3, abl=dict(cbf_mix=True, pool_feat=True), sigma_pool=True, lin_cbf_lambda=0.02,
                       sig_med_floor=0.0, true_n=False))
    tr = ST.load_train(dev)
    k = 3
    plds = torch.tensor(sc.plds_of(k), device=dev)
    KT.G.update(plds_list=sc.plds_of(k), wr=torch.tensor(ST.resynth_plds(k), device=dev), clip=float(scfg["resynth_clip_sigma"]),
                sd_cbf=float(tr["cbf"].std()), sd_att=float(tr["att"].std()), sd_lc=float(torch.log1p(tr["cbf"].clamp(min=0)).std()))
    lam = dict(scfg["lam"])
    g = torch.Generator(device=dev).manual_seed(5)
    idx = torch.randint(0, tr["cbf"].numel(), (4096,), device=dev, generator=g)
    cbf, att = tr["cbf"][idx], tr["att"][idx]
    yb, sg, sp, n, snr = KT.draw(cbf, att, plds, KT.CFG, sc.snr_ref(), g, 0.0)
    torch.manual_seed(3)
    net = KT.make_net(KT.CFG).to(dev)
    l0, t0, _ = KT.ks_loss(net, yb, sg, plds, cbf, att, sp, n, lam)
    g0 = torch.autograd.grad(l0, list(net.parameters()), allow_unused=True)
    l1, t1, _ = KT.ks_loss(net, yb, sg, plds, cbf, att, sp, n, lam, force_a=True)
    g1 = torch.autograd.grad(l1, list(net.parameters()), allow_unused=True)
    dg = max(float((a - b).abs().max()) for a, b in zip(g0, g1) if a is not None)
    check("Part-A path (neutral flags) == original loss", float(l0) == float(l1), f"{float(l0):.7f} vs {float(l1):.7f}")
    check("Part-A path (neutral flags) == original gradients", dg == 0.0, f"max |dgrad| {dg:.2e}")
    for kk in t0:
        check(f"  term {kk} identical", float(t0[kk]) == float(t1[kk]), f"{float(t0[kk]):.6g}")
    # 4 split_mv
    net2 = KT.KM.KiraSX(abl=dict(cbf_mix=True, pool_feat=True, split_mv=True), k=3).to(dev)
    net2.load_state_dict(net.state_dict())
    with torch.no_grad():
        oa, ob = net(yb, sg, plds, n_avg=4.0), net2(yb, sg, plds, n_avg=4.0)
    dmax = max(float((oa[x] - ob[x]).abs().max()) for x in ("cbf", "att", "mix_m", "mix_v", "mix_logit", "att_var"))
    check("split_mv: outputs unchanged", dmax == 0.0, f"max diff {dmax:.2e}")
    KT.CFG.update(split_mv=True, lin_cbf_lambda=0)
    o = net2(yb, sg, plds, n_avg=4.0)
    pw = torch.softmax(o["mix_logit"], 1)
    nll = KL.cbf_mix_nll_ps(o["mix_m"].detach(), o["mix_v"], o["mix_logit"], cbf).mean() + \
        KL.att_nll_ps(o["pi"], o["mu"].detach(), o["logvar"], att).mean()
    gr = torch.autograd.grad(nll, [net2.r[-1].weight, net2.g[-1].weight, net2.cbf_var[-1].weight], allow_unused=True, retain_graph=True)
    zero_pt = all(x is None or float(x.abs().max()) == 0.0 for x in gr[:2])
    check("split: NLL (means detached) -> zero grad on r and g output layers", zero_pt)
    check("split: NLL -> nonzero grad on the CBF variance head", gr[2] is not None and float(gr[2].abs().max()) > 0)
    cbf_pt = (pw.detach() * (torch.exp((o["mix_m"] + 0.5 * o["mix_v"].detach()).clamp(max=8.0)) - 1.0)).sum(1)
    mse = (((cbf_pt - cbf) / KT.G["sd_cbf"]) ** 2).mean() + ((((o["pi"].detach() * o["mu"]).sum(1) - att) / KT.G["sd_att"]) ** 2).mean()
    gv = torch.autograd.grad(mse, [net2.cbf_var[-1].weight, net2.g[-1].weight], allow_unused=True)
    check("split: MSE -> zero grad on the CBF variance head", gv[0] is None or float(gv[0].abs().max()) == 0.0)
    check("split: MSE -> nonzero grad on g", gv[1] is not None and float(gv[1].abs().max()) > 0)
    for fl in (dict(split_mv=True), dict(crps=True), dict(beta_nll=0.5), dict(snr_balance=True), dict(split_mv=True, beta_nll=0.5)):
        for kk in ("split_mv", "crps", "beta_nll", "snr_balance"):
            KT.CFG.pop(kk, None)
        KT.CFG.update(fl, lin_cbf_lambda=0.02)
        nt = KT.make_net(KT.CFG).to(dev)
        w = KL.snr_decade_weights(snr, KT.CFG)
        lx, tx, _ = KT.ks_loss(nt, yb, sg, plds, cbf, att, sp, n, lam, w=w)
        lx.backward()
        fin = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in nt.parameters())
        check(f"ks_loss {fl}: finite loss and grads", bool(torch.isfinite(lx)) and fin, f"loss {float(lx):.4f} terms {sorted(tx)}")
    # 5 SNR-decade weights
    m = KL.snr_decade_masses(KT.CFG)
    check("SNR decade masses sum to 1", abs(sum(m) - 1) < 1e-12, f"masses {[round(x, 4) for x in m]}, "
          f"weights {[round(1 / (3 * x), 4) for x in m]}")
    ws = []
    for i in range(20):
        gg = torch.Generator(device=dev).manual_seed(100 + i)
        _, _, _, _, sn = KT.draw(cbf, att, plds, KT.CFG, sc.snr_ref(), gg, 0.0)
        ws.append(float(KL.snr_decade_weights(sn, KT.CFG).mean()))
    check("E[w] = 1 on drawn training batches", abs(sum(ws) / len(ws) - 1) < 0.01, f"mean {sum(ws) / len(ws):.4f}")
    t = torch.tensor([2.0, 9.99, 10.0, 99.0, 100.0, float("inf")], device=dev)
    wt = KL.snr_decade_weights(t, KT.CFG)
    check("w constant within a decade, inf in the top decade", float(wt[0]) == float(wt[1]) and float(wt[2]) == float(wt[3])
          and float(wt[4]) == float(wt[5]), str([round(float(x), 4) for x in wt]))
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
