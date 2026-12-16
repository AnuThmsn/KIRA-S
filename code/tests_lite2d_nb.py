"""LK2D-NB unit tests (user brief 2026-12-16, section 1). All must pass before training. New file; tests_lite2d.py unchanged
(its input generator and check() are reused). Run: python code/tests_lite2d_nb.py -> results/lite2d_nb_3/unit_tests.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envguard  # noqa: E402,F401  (must be first)

import json  # noqa: E402

import torch  # noqa: E402

import model_lite2d_nb as NB  # noqa: E402
import preprocess as PP  # noqa: E402
import tests_lite2d as T  # noqa: E402
from envguard import KIRA_ROOT  # noqa: E402

DEV = T.DEV
KEYS = ("att", "pi", "flag", "att_var", "logvar_cbf", "var_log_cbf", "mu", "logvar")
ALL = KEYS + ("cbf", "log_cbf", "router_logits")
check, _inputs = T.check, T._inputs


def _net(seed=0, attn="einsum"):
    torch.manual_seed(seed)
    net = NB.KiraLite2DNB({"arch": {"attn": attn}}).to(DEV).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return net


@torch.no_grad()
def t_sigma_ignored():
    """Changing sigma_hat (and w) in the input batch changes no output, to the last bit (fp32 and AMP, every attention mode)."""
    ok, info = True, {}
    for attn in ("einsum", "bcast"):
        net = _net(attn=attn)
        x = _inputs()
        g = torch.Generator(device=DEV).manual_seed(77)
        variants = dict(random=torch.rand(x["sig"].shape, generator=g, device=DEV) * 0.05, zero=torch.zeros_like(x["sig"]),
                        huge=x["sig"] * 1e6, nan=torch.full_like(x["sig"], float("nan")))
        for amp in (False, True):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                o = net(x)
                for nm, s in variants.items():
                    inv = 1 / s ** 2
                    o2 = net(dict(x, sig=s, w=inv / inv.mean(1, keepdim=True)))
                    same = all(torch.equal(o[k], o2[k]) for k in ALL)
                    info[f"{attn}{' amp' if amp else ''} sig={nm}"] = same
                    ok &= same
    return check("sigma_hat / w in the input change no output (bit-exact; fp32 + AMP; einsum + bcast; random / 0 / x1e6 / NaN)", ok, **info)


@torch.no_grad()
def t_permutation():
    net, x = _net(), _inputs()
    o = net(x)
    perm = torch.tensor([2, 0, 1], device=DEV)
    xp = dict(x, ybar=x["ybar"][:, perm], sig=x["sig"][:, perm], w=x["w"][:, perm], plds=x["plds"][:, perm])
    d, c = T._maxdiff(net(xp), o, KEYS)
    return check("PLD-order permutation invariance", d < 1e-5 and c < 1e-5, max_abs=d, cbf_rel=c)


@torch.no_grad()
def t_scale():
    """y x c (model inputs): CBF x c, the rest unchanged. y and M0 x c in scanner units through preprocess.finish: unchanged.
    No sigma scaling (the model has no sigma input)."""
    net, x = _net(), _inputs()
    o = net(x)
    ok, worst = True, {}
    brain = torch.ones_like(x["m0rel"], dtype=torch.bool)
    for cc in (0.21, 3.7, 40.0):
        oc = net(dict(x, ybar=x["ybar"] * cc))
        cbf_rel = ((oc["cbf"] - cc * o["cbf"]).abs() / (cc * o["cbf"])).max().item()
        inv = max(((oc[k] - o[k]).abs() / o[k].abs().clamp(min=1e-6)).max().item() for k in KEYS)
        y0, m00 = x["ybar"] * 800.0, x["m0rel"] * 800.0
        p1 = PP.finish(y0, x["sig"] * 800.0, x["n_avg"], m00, brain)
        p2 = PP.finish(y0 * cc, x["sig"] * 800.0, x["n_avg"], m00 * cc, brain)          # sigma deliberately NOT scaled
        o1 = net(dict(x, ybar=p1["ybar"], sig=p1["sig"], w=p1["w"], m0rel=p1["m0rel"]))
        om = net(dict(x, ybar=p2["ybar"], sig=p2["sig"], w=p2["w"], m0rel=p2["m0rel"]))
        cbf_m0 = ((om["cbf"] - o1["cbf"]).abs() / o1["cbf"]).max().item()
        inv_m0 = max(((om[k] - o1[k]).abs() / o1[k].abs().clamp(min=1e-6)).max().item() for k in ("att", "pi", "att_var"))
        worst[str(cc)] = dict(cbf_rel_y=cbf_rel, invariants=inv, cbf_rel_y_m0=cbf_m0, att_rel_y_m0=inv_m0)
        ok &= cbf_rel < 1e-4 and inv < 1e-4 and cbf_m0 < 1e-4 and inv_m0 < 1e-4
    return check("scale equivariance without sigma (y x c: CBF x c, rest unchanged; scanner-unit y and M0 x c through preprocess.finish: CBF and ATT unchanged)", ok, **worst)


@torch.no_grad()
def t_slices():
    net, x = _net(), _inputs()
    o = net(x)
    z = 2
    x2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in x.items()}
    g = torch.Generator(device=DEV).manual_seed(9)
    x2["ybar"][:, :, z] = 0.02 * torch.rand(x2["ybar"][:, :, z].shape, generator=g, device=DEV)
    x2["pv"][:, :, z] = torch.softmax(torch.rand(x2["pv"][:, :, z].shape, generator=g, device=DEV) * 5, 1)
    x2["m0rel"][:, z] = 1.5
    o2 = net(x2)
    other = [i for i in range(T.SHAPE[0]) if i != z]
    d = max((o2[k][..., other, :, :] - o[k][..., other, :, :]).abs().max().item() for k in ("att", "pi", "att_var", "cbf", "var_log_cbf"))
    changed = (o2["att"][:, z] - o["att"][:, z]).abs().max().item()
    return check("per-slice independence (change slice 2: other slices unchanged)", d == 0.0 and changed > 0,
                 max_abs_other_slices=d, slice_z_changed_by=changed)


@torch.no_grad()
def t_masked_k6():
    net = _net()
    x3, x6 = _inputs(B=2, K=3, seed=4), _inputs(B=2, K=6, seed=5)
    pad = lambda t: torch.nn.functional.pad(t, (0, 0, 0, 0, 0, 0, 0, 3))  # noqa: E731
    xm = dict(x3)
    for k in ("ybar", "sig", "w"):
        xm[k] = torch.cat([x3[k], x6[k][:, 3:]], 1)
    xm["plds"] = torch.cat([x3["plds"], x6["plds"][:, 3:]], 1)
    xm["kmask"] = torch.tensor([[True] * 3 + [False] * 3] * 2, device=DEV)
    d, c = T._maxdiff(net(xm), net(x3), KEYS)
    xz = dict(x3, **{k: pad(x3[k]) for k in ("ybar", "sig", "w")})
    xz["plds"] = torch.nn.functional.pad(x3["plds"], (0, 3))
    xz["kmask"] = xm["kmask"]
    dz, cz = T._maxdiff(net(xz), net(x3), KEYS)
    return check("masked K = 6 (3 active) == K = 3", max(d, dz) < 1e-5 and max(c, cz) < 1e-5, max_abs=max(d, dz), cbf_rel=max(c, cz))


def t_finite():
    net = _net()
    net.train()
    ok, info = True, {}
    for nm, mod in (("zero-signal voxels", lambda x: dict(x, ybar=x["ybar"] * (torch.rand_like(x["ybar"][:, :1]) > 0.3))),
                    ("all-zero patch", lambda x: dict(x, ybar=torch.zeros_like(x["ybar"]))),
                    ("tiny signal 1e-9", lambda x: dict(x, ybar=x["ybar"] * 1e-7))):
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
    return check("forward / backward finite (zero-signal voxels, all-zero patch, tiny signal; fp32 and AMP)", ok, **info)


def t_params():
    rep = NB.param_report(NB.KiraLite2DNB())
    import model_lite2d as L
    ref = L.param_report(L.KiraLite2D())
    return check("parameter count (expected ~36k; <= 40,000)", rep["inference"] <= 40_000, **rep, lite2d_3_total=ref["total"],
                 removed=ref["total"] - rep["total"])


@torch.no_grad()
def t_attn_modes():
    net, x = _net(), _inputs()
    ref = net(x, attn="einsum")
    info, ok = {}, True
    for mode in ("pad4", "sdpa", "bcast"):
        d, c = T._maxdiff(net(x, attn=mode), ref, KEYS)
        info[mode] = dict(outputs_max_abs=d, cbf_rel=c)
        ok &= d < 1e-5 and c < 1e-5
    return check("attention variants identical to einsum (pad4 / sdpa / bcast)", ok, **info)


def main():
    res = [t_sigma_ignored(), t_permutation(), t_scale(), t_slices(), t_masked_k6(), t_finite(), t_params(), t_attn_modes()]
    out = KIRA_ROOT / "results" / "lite2d_nb_3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "unit_tests.json").write_text(json.dumps(dict(all_pass=all(res), checks=T.REP), indent=1, default=str))
    print("ALL PASS" if all(res) else "SOME FAILED")
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
