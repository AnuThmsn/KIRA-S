"""KiraSX checks: (1) no switches = KiraS exactly (kiras3 / kiras6 best weights, real val signals);
(2) every switch builds, runs forward + backward with finite outputs; (3) per-signal n_avg = scalar n_avg when equal."""
import ks_model as KM  # noqa: I001

import torch

import common
import sig_common as sc
import sig_model as SM

SW = dict(E21=dict(cbf_in="h_desc"), E22=dict(cbf_in="h_detach"), E23=dict(cbf_in="own_trunk"), E24=dict(cbf_in="own_branch"),
          E25=dict(cbf_in="raw_branch"), E31=dict(m2=False), E32=dict(m1="flat"), E33=dict(fourier=False), E34=dict(sigma=False),
          E35=dict(trunk=False), E36=dict(single_head=True), E38=dict(r_term=False), E39=dict(att_var_prop=False), E42=dict(desc=False),
          E71b=dict(m2_w="equal"), E71c=dict(pool_feat=True), E73=dict(cbf_mix=True))


def main():
    torch.manual_seed(0)
    v = sc.load_signal_set("val")
    ok = True
    for run, k in (("kiras3", 3), ("kiras6", 6)):
        y, s = sc.inputs(v["ybar6"][:20000], v["sig6"][:20000], k, med_frac=0.1)
        w = torch.tensor(sc.plds_of(k), device="cuda")
        a, b = SM.KiraS().cuda().eval(), KM.KiraSX(k=k).cuda().eval()
        common.load_weights(a, sc.CKPT / run / "best.pt")
        common.load_weights(b, sc.CKPT / run / "best.pt")
        with torch.no_grad():
            oa, ob = a(y, s, w), b(y, s, w)
            on = b(y, s, w, n_avg=torch.full((y.shape[0],), 4.0, device="cuda"))
        d = max(float((oa[x] - ob[x]).abs().max()) for x in ("cbf", "att", "var_log_cbf", "att_var"))
        dn = max(float((ob[x] - on[x]).abs().max()) for x in ("cbf", "att"))
        print(f"{run}: KiraSX(no switch) vs KiraS max diff {d:.2e}; per-signal n_avg vs scalar {dn:.2e}")
        ok &= d == 0.0 and dn < 1e-5
    y, s = sc.inputs(v["ybar6"][:4096], v["sig6"][:4096], 3, med_frac=0.1)
    w = torch.tensor(sc.plds_of(3), device="cuda")
    base = sum(p.numel() for p in KM.KiraSX(k=3).parameters())
    for name, sw in SW.items():
        net = KM.KiraSX(abl=sw, k=3, r_bound=2.0).cuda()
        o = net(y, s, w, n_avg=torch.randint(1, 9, (y.shape[0],), device="cuda"))
        loss = o["log_cbf"].mean() + o["att"].mean() + o["var_log_cbf"].mean() + 1e-3 * o["cbf"].mean()
        loss.backward()
        fin = all(torch.isfinite(o[x]).all() for x in ("cbf", "att", "var_log_cbf"))
        ng = sum(p.grad is not None for p in net.parameters())
        npar = sum(p.numel() for p in net.parameters())
        print(f"{name} {sw}: finite {fin}, params {npar} ({npar - base:+d}), params with grad {ng}/{len(list(net.parameters()))}")
        ok &= bool(fin)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
