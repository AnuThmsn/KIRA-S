"""KIRA-Lite-2D unit tests (docs/KIRA-Lite-2D_Prompt.md section 4). All must pass before training.
Run: python code/tests_lite2d.py  -> prints each check and ALL PASS; writes results/lite2d_3/unit_tests.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envguard  # noqa: E402,F401  (must be first)

import json  # noqa: E402

import torch  # noqa: E402

import model_lite2d as L  # noqa: E402
import preprocess as PP  # noqa: E402
from envguard import KIRA_ROOT  # noqa: E402

DEV = "cuda"
SHAPE = (6, 16, 16)
KEYS = ("att", "pi", "flag", "att_var", "logvar_cbf", "var_log_cbf", "mu", "logvar", "nu")
REP = {}


def _net(seed=0, attn="einsum") -> L.KiraLite2D:
    torch.manual_seed(seed)
    net = L.KiraLite2D({"arch": {"attn": attn}}).to(DEV).eval()
    with torch.no_grad():   # random weights everywhere, including zero-initialised layers
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return net


def _inputs(B=2, K=3, seed=1, shape=SHAPE) -> dict:
    g = torch.Generator(device=DEV).manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g, device=DEV)  # noqa: E731
    ybar = 0.01 * r(B, K, *shape) + 0.002
    sig = 0.002 * r(B, K, *shape) + 0.0005
    inv = 1 / sig ** 2
    plds = torch.tensor([1.525, 2.025, 3.025, 0.5, 1.0, 2.5][:K], device=DEV)[None].expand(B, K).clone()
    return dict(ybar=ybar, sig=sig, w=inv / inv.mean(1, keepdim=True), plds=plds,
                kmask=torch.ones(B, K, dtype=torch.bool, device=DEV), tau=torch.full((B,), 1.8, device=DEV),
                n_avg=torch.full((B,), 4.0, device=DEV), pv=torch.softmax(r(B, 3, *shape) * 3, 1),
                m0rel=0.8 + 0.4 * r(B, *shape))


def _maxdiff(o1, o2, keys=KEYS):
    d = max((o1[k] - o2[k]).abs().max().item() for k in keys)
    c = ((o1["cbf"] - o2["cbf"]).abs() / o2["cbf"].abs().clamp(min=1e-12)).max().item()
    return d, c


def check(name, ok, **info):
    REP[name] = dict(ok=bool(ok), **{k: (float(v) if isinstance(v, float) else v) for k, v in info.items()})
    print(f"{'PASS' if ok else 'FAIL'}  {name} {info}")
    return ok


@torch.no_grad()
def t_permutation():
    net, x = _net(), _inputs()
    o = net(x)
    perm = torch.tensor([2, 0, 1], device=DEV)
    xp = dict(x, ybar=x["ybar"][:, perm], sig=x["sig"][:, perm], w=x["w"][:, perm], plds=x["plds"][:, perm])
    d, c = _maxdiff(net(xp), o)
    return check("PLD-order permutation invariance", d < 1e-5 and c < 1e-5, max_abs=d, cbf_rel=c)


@torch.no_grad()
def t_scale():
    net, x = _net(), _inputs()
    o = net(x)
    ok, worst = True, {}
    for cc in (0.21, 3.7, 40.0):
        oc = net(dict(x, ybar=x["ybar"] * cc, sig=x["sig"] * cc))
        cbf_rel = ((oc["cbf"] - cc * o["cbf"]).abs() / (cc * o["cbf"])).max().item()
        inv = max(((oc[k] - o[k]).abs() / o[k].abs().clamp(min=1e-6)).max().item() for k in KEYS)
        # y, sigma_hat and M0 scaled together in scanner units, through the input preprocessing (preprocess.finish:
        # normalisation by the brain-median M0): the model inputs and so CBF and ATT must not change
        B = x["ybar"].shape[0]
        raw = dict(ybar=x["ybar"] * 800.0, sig=x["sig"] * 800.0, m0=x["m0rel"] * 800.0)
        brain = torch.ones_like(x["m0rel"], dtype=torch.bool)
        p1 = PP.finish(raw["ybar"], raw["sig"], x["n_avg"], raw["m0"], brain)
        p2 = PP.finish(raw["ybar"] * cc, raw["sig"] * cc, x["n_avg"], raw["m0"] * cc, brain)
        o1 = net(dict(x, ybar=p1["ybar"], sig=p1["sig"], w=p1["w"], m0rel=p1["m0rel"]))
        om = net(dict(x, ybar=p2["ybar"], sig=p2["sig"], w=p2["w"], m0rel=p2["m0rel"]))
        cbf_m0 = ((om["cbf"] - o1["cbf"]).abs() / o1["cbf"]).max().item()
        inv_m0 = max(((om[k] - o1[k]).abs() / o1[k].abs().clamp(min=1e-6)).max().item() for k in ("att", "pi", "att_var"))
        del B
        worst[str(cc)] = dict(cbf_rel_y_sig=cbf_rel, invariants=inv, cbf_rel_y_sig_m0=cbf_m0, att_rel_y_sig_m0=inv_m0)
        ok &= cbf_rel < 1e-4 and inv < 1e-4 and cbf_m0 < 1e-4 and inv_m0 < 1e-4
    return check("CBF scale equivariance / ATT invariance (model inputs y, sigma x c: CBF x c, rest unchanged; scanner-unit y, sigma, M0 x c through preprocess.finish: CBF and ATT unchanged)", ok, **worst)


@torch.no_grad()
def t_slices():
    net, x = _net(), _inputs()
    o = net(x)
    z = 2
    x2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in x.items()}
    g = torch.Generator(device=DEV).manual_seed(9)
    x2["ybar"][:, :, z] = 0.02 * torch.rand(x2["ybar"][:, :, z].shape, generator=g, device=DEV)
    x2["sig"][:, :, z] = 0.004 * torch.rand(x2["sig"][:, :, z].shape, generator=g, device=DEV) + 1e-4
    x2["pv"][:, :, z] = torch.softmax(torch.rand(x2["pv"][:, :, z].shape, generator=g, device=DEV) * 5, 1)
    x2["m0rel"][:, z] = 1.5
    o2 = net(x2)
    other = [i for i in range(SHAPE[0]) if i != z]
    d = max((o2[k][..., other, :, :] - o[k][..., other, :, :]).abs().max().item() for k in ("att", "pi", "att_var", "cbf", "var_log_cbf"))
    dn = (o2["nu"][:, other] - o["nu"][:, other]).abs().max().item()
    changed = (o2["att"][:, z] - o["att"][:, z]).abs().max().item()
    return check("per-slice independence (change slice 2: other slices unchanged)", d == 0.0 and dn == 0.0 and changed > 0,
                 max_abs_other_slices=d, nu_other=dn, slice_z_changed_by=changed)


@torch.no_grad()
def t_masked_k6():
    net = _net()
    x3 = _inputs(B=2, K=3, seed=4)
    x6 = _inputs(B=2, K=6, seed=5)
    pad = lambda t: torch.nn.functional.pad(t, (0, 0, 0, 0, 0, 0, 0, 3))  # noqa: E731
    xm = dict(x3)
    for k in ("ybar", "sig", "w"):
        xm[k] = torch.cat([x3[k], x6[k][:, 3:]], 1)      # 3 extra PLDs with real-looking data, masked off
    xm["plds"] = torch.cat([x3["plds"], x6["plds"][:, 3:]], 1)
    xm["kmask"] = torch.tensor([[True] * 3 + [False] * 3] * 2, device=DEV)
    d, c = _maxdiff(net(xm), net(x3))
    xz = dict(x3, **{k: pad(x3[k]) for k in ("ybar", "sig", "w")})
    xz["plds"] = torch.nn.functional.pad(x3["plds"], (0, 3))
    xz["kmask"] = xm["kmask"]
    dz, cz = _maxdiff(net(xz), net(x3))
    return check("masked K = 6 (3 active) == K = 3", max(d, dz) < 1e-5 and max(c, cz) < 1e-5, max_abs=max(d, dz), cbf_rel=max(c, cz))


def t_finite():
    net = _net()
    net.train()
    ok, info = True, {}
    for nm, mod in (("sigma_hat -> 0", lambda x: dict(x, sig=torch.zeros_like(x["sig"]))),
                    ("zero-signal voxels", lambda x: dict(x, ybar=x["ybar"] * (torch.rand_like(x["ybar"][:, :1]) > 0.3))),
                    ("all-zero patch", lambda x: dict(x, ybar=torch.zeros_like(x["ybar"]), sig=torch.zeros_like(x["sig"])))):
        for amp in (False, True):
            x = mod(_inputs())
            net.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                o = net(x)
            loss = sum(o[k].float().sum() for k in ("att", "log_cbf", "var_log_cbf", "att_var")) + o["router_logits"].float().sum()
            loss.backward()
            fo = all(torch.isfinite(o[k]).all().item() for k in KEYS + ("cbf", "log_cbf"))
            fg = all(torch.isfinite(p.grad).all().item() for p in net.parameters() if p.grad is not None)
            info[f"{nm}{' amp' if amp else ''}"] = dict(outputs_finite=fo, grads_finite=fg)
            ok &= fo and fg
    return check("forward / backward finite (sigma_hat -> 0, zero-signal voxels, all-zero patch; fp32 and AMP)", ok, **info)


def t_params():
    rep = L.param_report(L.KiraLite2D())
    return check("inference parameters <= 40,000", rep["inference"] <= 40_000, **rep)


@torch.no_grad()
def t_attn_modes():
    net, x = _net(), _inputs()
    ref = net(x, attn="einsum")
    e_ref = net.m1(*_enc_args(net, x), attn="einsum")
    info, ok = {}, True
    for mode in ("pad4", "sdpa", "bcast"):
        o = net(x, attn=mode)
        d, c = _maxdiff(o, ref)
        de = (net.m1(*_enc_args(net, x), attn=mode) - e_ref).abs().max().item()
        info[mode] = dict(encoder_max_abs=de, outputs_max_abs=d, cbf_rel=c)
        ok &= de < 1e-6 and d < 1e-5 and c < 1e-5
    return check("attention variants identical to einsum (pad4 / sdpa / bcast; encoder to 1e-6)", ok, **info)


def _enc_args(net, x):
    ybar, sig, kmask = x["ybar"], x["sig"], x["kmask"]
    m = kmask[:, :, None, None, None].float()
    norm = torch.sqrt((ybar ** 2 * m).sum(1, keepdim=True)) + L.EPS
    spool = torch.sqrt((sig ** 2 * m).sum(1, keepdim=True) / m.sum(1, keepdim=True))
    return ybar / norm * m, torch.log(spool / norm + L.EPS) * m, x["plds"], x["tau"], kmask


def main():
    res = [t_permutation(), t_scale(), t_slices(), t_masked_k6(), t_finite(), t_params(), t_attn_modes()]
    out = KIRA_ROOT / "results" / "lite2d_3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "unit_tests.json").write_text(json.dumps(dict(all_pass=all(res), checks=REP), indent=1, default=str))
    print("ALL PASS" if all(res) else "SOME FAILED")
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
