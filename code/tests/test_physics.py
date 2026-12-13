"""Step 1 (4b) physics tests. Run: python tests/test_physics.py (also pytest-compatible)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402

import physics as ph  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
F64 = dict(dtype=torch.float64, device=DEV)


def numpy_reference(cbf, att, w, tau=ph.TAU):
    """Straightforward NumPy float64 implementation of the section 1a single expression."""
    f = cbf / 6000.0
    r1a = 1.0 / ph.T1B
    return (2 * ph.ALPHA * (f / ph.LMBDA) * (1 / r1a) * np.exp(-att * r1a)
            * (np.exp(-np.maximum(0, w - att) * r1a) - np.exp(-np.maximum(0, tau + w - att) * r1a)))


def _draws(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 150, n), rng.uniform(0.1, 4.5, n), rng.uniform(0.0, 3.5, n)


def test_closed_form_vs_numpy():
    cbf, att, w = _draws(10_000, 0)
    ref = numpy_reference(cbf, att, w)
    got = ph.buxton(torch.tensor(cbf, **F64), torch.tensor(att, **F64), torch.tensor(w, **F64)).cpu().numpy()
    err = np.abs(got - ref).max() / np.abs(ref).max()
    print(f"  closed form vs NumPy: max abs err / max signal = {err:.2e}")
    assert err < 1e-10


def test_three_cases():
    cbf, att, w = (torch.tensor(a, **F64) for a in _draws(10_000, 1))
    single, cases = ph.buxton(cbf, att, w), ph.buxton_cases(cbf, att, w)
    err = ((single - cases).abs().max() / single.abs().max()).item()
    n = {"before": int((w + ph.TAU <= att).sum()), "inflow": int(((w < att) & (att < w + ph.TAU)).sum()),
         "after": int((att <= w).sum())}
    print(f"  case formulas vs single expression: max rel err {err:.2e}; counts {n}")
    assert err < 1e-12 and min(n.values()) > 1000


def test_att_independence_after_arrival():
    cbf, att, w = (torch.tensor(a, **F64) for a in _draws(10_000, 2))
    att = (w * torch.rand_like(w)).requires_grad_(True)   # ATT <= w
    y = ph.buxton(cbf, att, w)
    (g,) = torch.autograd.grad(y.sum(), att)
    print(f"  after arrival: max |dM/dATT| = {g.abs().max().item():.2e}")
    assert g.abs().max().item() < 1e-8


def test_gradcheck():
    rng = np.random.default_rng(3)
    w = torch.tensor(rng.uniform(0.5, 2.5, 8), **F64)
    for name, d in (("inflow", rng.uniform(0.2, 1.4, 8)), ("after", -rng.uniform(0.2, 0.4, 8))):
        cbf = torch.tensor(rng.uniform(20, 90, 8), **F64).requires_grad_(True)
        att = (w + torch.tensor(d, **F64)).requires_grad_(True)
        assert torch.autograd.gradcheck(lambda c, a: ph.buxton(c, a, w), (cbf, att), eps=1e-6, atol=1e-9), name
        k, th = torch.full_like(w, 3.0), torch.full_like(w, 0.15)
        assert torch.autograd.gradcheck(lambda c, a: ph.buxton_dispersed(c, a, w, k, th), (cbf, att),
                                        eps=1e-6, atol=1e-9), name
    print("  gradcheck w.r.t. CBF and ATT (plain and dispersed, inflow and after-arrival): passed")


def test_dispersion_limit():
    rng = np.random.default_rng(4)
    B = 512
    cbf, att = torch.tensor(rng.uniform(10, 150, B), **F64), torch.tensor(rng.uniform(0.3, 3.8, B), **F64)
    w = torch.linspace(0.0, 3.025, 40, **F64)[None].expand(B, -1)   # tau + w <= 5 s grid
    plain = ph.buxton(cbf[:, None], att[:, None], w)
    scale = plain.abs().amax(1, keepdim=True).clamp(min=1e-12)
    num0 = ph.buxton_dispersed_numeric(cbf, att, w, torch.full_like(cbf, 2.0), torch.full_like(cbf, 1e-5))
    ana0 = ph.buxton_dispersed(cbf[:, None], att[:, None], w, 2.0, 1e-6)
    e_num, e_ana = ((num0 - plain).abs() / scale).max().item(), ((ana0 - plain).abs() / scale).max().item()
    k, th = torch.tensor(rng.uniform(1, 5, B), **F64), torch.tensor(rng.uniform(0.05, 0.5, B), **F64)
    num = ph.buxton_dispersed_numeric(cbf, att, w, k, th)
    ana = ph.buxton_dispersed(cbf[:, None], att[:, None], w, k[:, None], th[:, None])
    e_agree = ((num - ana).abs() / scale).max().item()
    print(f"  theta->0 vs plain: conv1d {e_num:.2e}, closed form {e_ana:.2e}; "
          f"closed form vs conv1d (theta 0.05-0.5): {e_agree:.2e}")
    assert e_num < 1e-4 and e_ana < 1e-4 and e_agree < 5e-3


def plot_curves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import diskguard
    w = torch.linspace(0, 3.5, 351, dtype=torch.float64)
    fig, ax = plt.subplots(figsize=(8, 5))
    for att in (0.7, 1.2, 1.8, 2.5, 3.2):
        y = ph.buxton(torch.tensor(60.0, dtype=torch.float64), torch.tensor(att, dtype=torch.float64), w)
        ax.plot(w, y * 100, label=f"ATT {att} s")
    pld3 = ph.PHYS["pld3"] or []
    for i, p in enumerate(ph.PHYS["pld6"]):
        ax.axvline(p, color="0.6", ls=":", lw=1, label="PLD6" if i == 0 else None)
    for i, p in enumerate(pld3):
        ax.axvline(p, color="k", ls="--", lw=1, ymax=0.15, label="PLD3" if i == 0 else None)
    ax.set_xlabel("PLD w (s)")
    ax.set_ylabel("dM/M0 (%)")
    ax.set_title(f"Single-T1 Buxton pCASL, CBF 60, tau {ph.TAU} s, T1b {ph.T1B} s")
    ax.legend(fontsize=8)
    diskguard.check("figure")
    out = envguard.KIRA_ROOT / "results" / "physics_curves.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  wrote {out}")


if __name__ == "__main__":
    test_closed_form_vs_numpy()
    test_three_cases()
    test_att_independence_after_arrival()
    test_gradcheck()
    test_dispersion_limit()
    plot_curves()
    print("ALL PHYSICS TESTS PASSED")
