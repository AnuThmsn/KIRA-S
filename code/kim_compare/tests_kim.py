"""Unit tests for KimHCNNPaper (kim-compare Step A.7). CPU only. Writes results/kim_compare/tests.json.
Usage: python code/kim_compare/tests_kim.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

import json  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kim_hcnn as KH  # noqa: E402

WT = Path(__file__).resolve().parents[2]          # results summaries are committed from the kim-compare worktree
OUT = WT / "results" / "kim_compare"


def main():
    torch.manual_seed(0)
    res, ok = {}, True

    def check(name, cond, **info):
        nonlocal ok
        ok &= bool(cond)
        res[name] = dict(passed=bool(cond), **info)
        print(f"{'PASS' if cond else 'FAIL'} {name} {info}")

    # 1. parameter counts: paper model (6 PLDs + timing) and our PLD3 adaptation (no timing)
    m6 = KH.KimHCNNPaper(K=6, timing_channel=True)
    m3 = KH.KimHCNNPaper(K=3)
    check("params_paper_6pld_timing", KH.param_count(m6) == 18992 == KH.expected_params(7), params=KH.param_count(m6))
    check("params_pld3_no_timing", KH.param_count(m3) == 14132 == KH.expected_params(3), params=KH.param_count(m3))

    # 2. shapes on 6x48x48 and 24x64x64
    for shp in ((6, 48, 48), (24, 64, 64)):
        x = dict(ybar=torch.rand(2, 3, *shp) * 0.02, m0rel=torch.rand(2, *shp) + 0.5)
        o = m3(x)
        check(f"shapes_{'x'.join(map(str, shp))}", o["cbf"].shape == o["att"].shape == (2, *shp),
              cbf=list(o["cbf"].shape), att=list(o["att"].shape))

    # 3. ATT depends only on layers 1-3 (+ ATT head): gradient of ATT w.r.t. c4..c6 and the CBF head is exactly 0;
    #    and CBF does depend on them
    #    (test copy with output biases 1.0 so the ReLU outputs are active; dependency structure unchanged)
    import copy
    mt = copy.deepcopy(m3)
    with torch.no_grad():
        mt.att_out.bias.fill_(1.0)
        mt.cbf_out.bias.fill_(1.0)
    pin = torch.randn(1, 3, 6, 16, 16)
    mt.zero_grad()
    mt.trunk(pin)[0].sum().backward()  # trunk()[0] = ATT
    deep = [mt.c4, mt.c5, mt.c6, mt.cbf_out]
    gmax_deep = max(float(p.grad.abs().max()) if p.grad is not None else 0.0 for mod in deep for p in mod.parameters())
    gmax_shallow = max(float(p.grad.abs().max()) for mod in (mt.c1, mt.c2, mt.c3, mt.att_out) for p in mod.parameters())
    check("att_independent_of_layers_4_6", gmax_deep == 0.0 and gmax_shallow > 0, max_grad_deep=gmax_deep,
          max_grad_shallow=gmax_shallow)
    mt.zero_grad()
    mt.trunk(pin)[1].sum().backward()
    gcbf = max(float(p.grad.abs().max()) for mod in deep for p in mod.parameters())
    gatt_head = float(mt.att_out.weight.grad.abs().max()) if mt.att_out.weight.grad is not None else 0.0
    check("cbf_uses_layers_4_6_not_att_head", gcbf > 0 and gatt_head == 0.0, max_grad_deep=gcbf, max_grad_att_head=gatt_head)

    # 4. patch equivalence: fully convolutional (replicate padding) == official patch mode (3x3x3 patch, valid conv)
    #    at interior voxels; ReLU outputs need non-trivial weights, so test on a random-input volume with several voxels
    with torch.no_grad():
        p = torch.randn(1, 3, 6, 12, 12)
        a_full, c_full = m3.trunk(p, pad=True)
        diffs = []
        for (z, y, xx) in ((1, 1, 1), (2, 5, 7), (4, 10, 3), (3, 6, 6)):
            patch = p[:, :, z - 1:z + 2, y - 1:y + 2, xx - 1:xx + 2]
            a_p, c_p = m3.trunk(patch, pad=False)
            diffs += [abs(float(a_p.flatten()[0] - a_full[0, 0, z, y, xx])), abs(float(c_p.flatten()[0] - c_full[0, 0, z, y, xx]))]
        nz = float((a_full > 0).float().mean()), float((c_full > 0).float().mean())
    check("patch_equivalence_interior", max(diffs) < 1e-5, max_abs_diff=max(diffs), share_att_pos=nz[0], share_cbf_pos=nz[1])

    # 5. initialisation: Xavier uniform bound sqrt(6 / (fan_in + fan_out)) and zero biases
    w = m3.c1.weight
    fan_in, fan_out = w.shape[1] * 27, w.shape[0] * 27
    bound = (6.0 / (fan_in + fan_out)) ** 0.5
    check("init_xavier_uniform_zero_bias", float(w.abs().max()) <= bound + 1e-7 and all(float(m.bias.abs().max()) == 0
          for m in m3.modules() if isinstance(m, torch.nn.Conv3d)), bound=bound, max_w=float(w.abs().max()))

    # 6. whitening: x / mean - 1 with the stored scalar
    m3.whiten_mean.fill_(0.01)
    xi = dict(ybar=torch.full((1, 3, 3, 4, 4), 0.02), m0rel=torch.ones(1, 3, 4, 4))
    check("whitening", torch.allclose(m3.inputs(xi), torch.ones(1, 3, 3, 4, 4)), value=float(m3.inputs(xi).mean()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tests.json").write_text(json.dumps(dict(all_passed=ok, tests=res), indent=1))
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
