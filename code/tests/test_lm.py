"""LM solver and analytic Jacobian tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import torch  # noqa: E402

import lm  # noqa: E402
import physics as ph  # noqa: E402

DEV = "cuda"


def test_jacobian():
    g = torch.Generator(device=DEV).manual_seed(0)
    cbf = (150 * torch.rand(5000, generator=g, device=DEV, dtype=torch.float64)).requires_grad_(True)
    att = (0.1 + 4 * torch.rand(5000, generator=g, device=DEV, dtype=torch.float64)).requires_grad_(True)
    w = 3.2 * torch.rand(5000, generator=g, device=DEV, dtype=torch.float64)
    y, jc, ja = ph.buxton_jac(cbf, att, w)
    gc, ga = torch.autograd.grad(ph.buxton(cbf, att, w).sum(), (cbf, att))
    e = max((jc - gc).abs().max().item(), (ja - ga).abs().max().item())
    print(f"  analytic Jacobian vs autograd: {e:.2e}")
    assert e < 1e-12


def test_noiseless_recovery():
    g = torch.Generator(device=DEV).manual_seed(1)
    M = 20000
    cbf = 10 + 120 * torch.rand(M, generator=g, device=DEV)
    w6 = torch.tensor(ph.PHYS["pld6"], device=DEV)
    att = 0.6 + 3.0 * torch.rand(M, generator=g, device=DEV)
    y = ph.buxton(cbf[:, None], att[:, None], w6)
    c, a, e = lm.fit(y, w6)
    ident = att > w6[0] + 0.05
    ec = ((c - cbf).abs() / cbf).max().item()
    ea = (a - att)[ident].abs().max().item()
    print(f"  noiseless 6-PLD fit: max CBF rel err {ec:.2e}, max ATT err (ATT > w1) {ea:.2e}")
    assert ec < 1e-3 and ea < 1e-3


if __name__ == "__main__":
    test_jacobian()
    test_noiseless_recovery()
    print("ALL LM TESTS PASSED")
