"""Invariance tests for KIRA-S (permutation, joint scale, K = 3 / 6) and parameter counts.
Usage: python signal/sig_tests.py   (exit 0 = all pass)"""
import sig_common as sc  # noqa: I001

import json
import sys

import torch

import physics as ph
import sig_model as SM


def main() -> None:
    torch.manual_seed(0)
    net = SM.KiraS().cuda().eval()
    # random weights in the zero-initialised r head so that the shape term is tested too
    torch.nn.init.normal_(net.r[-1].weight, std=0.1)
    res, ok = {}, True
    Mn = 4096
    cbf = 20 + 80 * torch.rand(Mn, device="cuda")
    att = 0.3 + 3.2 * torch.rand(Mn, device="cuda")
    with torch.no_grad():
        for K in (6, 3):
            plds = torch.tensor(sc.plds_of(K), device="cuda")
            y = ph.buxton(cbf[:, None], att[:, None], plds[None]) + 2e-4 * torch.randn(Mn, K, device="cuda")
            s = 2e-4 * (1 + torch.rand(Mn, K, device="cuda"))
            o = net(y, s, plds)
            perm = torch.randperm(K)
            op = net(y[:, perm], s[:, perm], plds[perm])
            res[f"perm_K{K}_cbf_rel"] = float(((op["cbf"] - o["cbf"]).abs() / o["cbf"]).max())
            res[f"perm_K{K}_att_abs"] = float((op["att"] - o["att"]).abs().max())
            a = 7.3
            os_ = net(a * y, a * s, plds)
            res[f"scale_K{K}_cbf_rel"] = float(((os_["cbf"] / a - o["cbf"]).abs() / o["cbf"]).max())
            res[f"scale_K{K}_att_abs"] = float((os_["att"] - o["att"]).abs().max())
        # K = 3 alone vs K = 3 padded to 6 with a token mask
        p3 = torch.tensor(sc.PLD3, device="cuda")
        y3 = ph.buxton(cbf[:, None], att[:, None], p3[None]) + 2e-4 * torch.randn(Mn, 3, device="cuda")
        s3 = 2e-4 * (1 + torch.rand(Mn, 3, device="cuda"))
        o3 = net(y3, s3, p3)
        pp = torch.cat([p3, torch.tensor([0.7, 1.1, 2.9], device="cuda")])
        yp = torch.cat([y3, torch.rand(Mn, 3, device="cuda") * 1e-3], 1)
        sp = torch.cat([s3, torch.ones(Mn, 3, device="cuda")], 1)
        km = torch.tensor([[True] * 3 + [False] * 3], device="cuda")
        om = net(yp, sp, pp, km)
        res["mask_K3_vs_K6pad_cbf_rel"] = float(((om["cbf"] - o3["cbf"]).abs() / o3["cbf"]).max())
        res["mask_K3_vs_K6pad_att_abs"] = float((om["att"] - o3["att"]).abs().max())
        # noise-free input with the sigma floor: finite outputs
        y0 = ph.buxton(cbf[:, None], att[:, None], p3[None])
        o0 = net(y0, sc.floor_sig(y0, torch.zeros_like(y0)), p3)
        res["noise_free_finite"] = bool(torch.isfinite(o0["cbf"]).all() and torch.isfinite(o0["att"]).all())
    for k, v in res.items():
        if isinstance(v, bool):
            ok &= v
        elif "cbf_rel" in k:
            ok &= v < 1e-4
        else:
            ok &= v < 1e-4
    res["params_KIRA_S"] = SM.param_report(net)
    res["params_MLP6"] = SM.n_params(SM.MLP(6))
    res["params_MLP3"] = SM.n_params(SM.MLP(3))
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1))
    sc.RES.mkdir(parents=True, exist_ok=True)
    (sc.RES / "invariance_tests.json").write_text(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
