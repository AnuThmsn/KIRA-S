"""Model unit tests (brief v2, section 6). Run: python tests/test_model.py (also pytest-compatible)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import torch  # noqa: E402

import model as M  # noqa: E402

DEV = "cuda"
SHAPE = (6, 16, 16)
KEYS = ("att", "pi", "flag", "att_var", "logvar_cbf", "var_log_cbf", "mu", "logvar", "c")


def _net(seed=0) -> M.KiraNet:
    torch.manual_seed(seed)
    net = M.KiraNet().to(DEV).eval()
    with torch.no_grad():   # random weights everywhere, including zero-initialised layers
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return net


def _inputs(B=2, K=6, seed=1) -> dict:
    g = torch.Generator(device=DEV).manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g, device=DEV)  # noqa: E731
    ybar = 0.01 * r(B, K, *SHAPE) + 0.002
    sig = 0.002 * r(B, K, *SHAPE) + 0.0005
    inv = 1 / sig ** 2
    plds = torch.sort(0.5 + 2.5 * r(B, K), 1).values
    return dict(ybar=ybar, sig=sig, w=inv / inv.mean(1, keepdim=True), plds=plds,
                kmask=torch.ones(B, K, dtype=torch.bool, device=DEV), tau=torch.full((B,), 1.8, device=DEV),
                n_avg=torch.full((B,), 4.0, device=DEV), pv=torch.softmax(r(B, 3, *SHAPE) * 3, 1),
                m0rel=0.8 + 0.4 * r(B, *SHAPE))


def _close(a, b, tol):
    return ((a - b).abs() / b.abs().clamp(min=1e-6)).max().item() <= tol


@torch.no_grad()
def test_permutation_invariance():
    net, x = _net(), _inputs()
    o = net(x)
    perm = torch.tensor([3, 0, 5, 1, 4, 2], device=DEV)
    xp = dict(x)
    for k in ("ybar", "sig", "w"):
        xp[k] = x[k][:, perm]
    xp["plds"] = x["plds"][:, perm]
    op = net(xp)
    errs = {k: (op[k] - o[k]).abs().max().item() for k in KEYS + ("cbf",)}
    rel = ((op["cbf"] - o["cbf"]).abs() / o["cbf"].abs().clamp(min=1e-12)).max().item()
    print(f"  permutation: max abs diff {max(errs.values()):.2e}, CBF rel {rel:.2e}")
    assert max(v for k, v in errs.items() if k != "cbf") < 1e-5 and rel < 1e-5


@torch.no_grad()
def test_scale_equivariance():
    net, x = _net(), _inputs()
    o = net(x)
    for c in (0.5, 2.0, 10.0):
        xs = dict(x, ybar=x["ybar"] * c, sig=x["sig"] * c)
        oc = net(xs)
        cbf_rel = ((oc["cbf"] - c * o["cbf"]).abs() / (c * o["cbf"]).abs()).max().item()
        inv = {k: ((oc[k] - o[k]).abs() / o[k].abs().clamp(min=1e-6)).max().item() for k in KEYS if k != "c"}
        print(f"  scale c={c}: CBF rel err {cbf_rel:.2e}; max rel change of invariants {max(inv.values()):.2e}")
        assert cbf_rel < 1e-4 and max(inv.values()) < 1e-4, inv


@torch.no_grad()
def test_variable_k_and_mixed():
    net = _net()
    for K in (3, 6):
        o = net(_inputs(K=K))
        assert torch.isfinite(o["att"]).all() and torch.isfinite(o["cbf"]).all()
    x3, x6 = _inputs(B=1, K=3, seed=4), _inputs(B=1, K=6, seed=5)
    pad = lambda t: torch.nn.functional.pad(t, (0, 0, 0, 0, 0, 0, 0, 3))  # noqa: E731
    mixed = {k: torch.cat([x6[k], x3[k]]) for k in ("tau", "n_avg", "pv", "m0rel")}
    for k in ("ybar", "sig", "w"):
        mixed[k] = torch.cat([x6[k], pad(x3[k])])
    mixed["plds"] = torch.cat([x6["plds"], torch.nn.functional.pad(x3["plds"], (0, 3))])
    mixed["kmask"] = torch.tensor([[True] * 6, [True] * 3 + [False] * 3], device=DEV)
    om, o3 = net(mixed), net(x3)
    d = max((om[k][1] - o3[k][0]).abs().max().item() for k in ("att", "pi", "flag"))
    dc = ((om["cbf"][1] - o3["cbf"][0]).abs() / o3["cbf"][0].abs()).max().item()
    print(f"  K=3, K=6 run; mixed batch vs K=3 alone: max diff {d:.2e}, CBF rel {dc:.2e}")
    assert d < 1e-5 and dc < 1e-5


@torch.no_grad()
def test_zero_patch():
    net, x = _net(), _inputs()
    x = dict(x, ybar=torch.zeros_like(x["ybar"]), sig=torch.zeros_like(x["sig"]), w=torch.ones_like(x["w"]))
    o = net(x)
    bad = [k for k in KEYS + ("cbf", "log_cbf") if not torch.isfinite(o[k]).all()]
    print(f"  all-zero patch: non-finite outputs: {bad or 'none'}")
    assert not bad


CFG_2D = {"arch": {"m3_kernel": [1, 7, 7], "cbf_kernel": [1, 3, 3]}}


def _zperm_outputs(net, x, perm):
    """Run net on x and on x with its slices permuted; return (outputs of permuted x, outputs of x permuted)."""
    xp = dict(x)
    for k in ("ybar", "sig", "w", "pv"):
        xp[k] = x[k][:, :, perm]
    xp["m0rel"] = x["m0rel"][:, perm]
    o, op = net(x), net(xp)
    return op, {k: o[k].index_select(o[k].dim() - 3, perm) for k in KEYS + ("cbf",)}


@torch.no_grad()
def test_2d_slice_permutation():
    """A (1, k, k) model treats every slice independently: permuting the slices of a slab permutes the outputs."""
    torch.manual_seed(0)
    net = M.KiraNet(CFG_2D).to(DEV).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    x = _inputs()
    perm = torch.tensor([4, 2, 0, 5, 1, 3], device=DEV)
    op, ref = _zperm_outputs(net, x, perm)
    d = max((op[k] - ref[k]).abs().max().item() for k in KEYS)
    rel = ((op["cbf"] - ref["cbf"]).abs() / ref["cbf"].abs().clamp(min=1e-12)).max().item()
    # control: the default 3-D model must NOT be slice-permutation equivariant
    op3, ref3 = _zperm_outputs(_net(), x, perm)
    d3 = max((op3[k] - ref3[k]).abs().max().item() for k in KEYS)
    print(f"  2-D slice permutation: max abs diff {d:.2e}, CBF rel {rel:.2e} (3-D control: {d3:.2e})")
    assert d == 0.0 and rel == 0.0 and d3 > 1e-4


def test_kernel_defaults():
    net = M.KiraNet()
    assert net.m3.blocks[0].dw.kernel_size == (3, 7, 7) and net.cbf_stream[0].kernel_size == (3, 3, 3)
    n2 = M.KiraNet(CFG_2D)
    assert n2.m3.blocks[0].dw.kernel_size == (1, 7, 7) and n2.cbf_stream[0].kernel_size == (1, 3, 3)
    assert n2.m3.blocks[0].dw._pad[4:] == (0, 0) and n2.cbf_stream[0]._pad[4:] == (0, 0)


def test_size():
    rep = M.param_report(M.KiraNet())
    print("  parameters:", rep)
    assert 120_000 <= rep["total"] <= 220_000


if __name__ == "__main__":
    test_permutation_invariance()
    test_scale_equivariance()
    test_variable_k_and_mixed()
    test_zero_patch()
    test_2d_slice_permutation()
    test_kernel_defaults()
    test_size()
    print("ALL MODEL TESTS PASSED")
