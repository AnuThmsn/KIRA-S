"""Amendment 7 gate for code/kim_compare/model_nbs.py (CPU, fp32; no GPU needed).

1. Defaults == KIRA-NB: KiraLite2DNBS(cfg) and KiraLite2DNB(cfg) load checkpoints/{lite2d_nb_3, kira_nb_c3_s1}/best.pt with
   strict=True and give bit-identical outputs (every tensor in the output dict, torch.equal) on random inputs; the same seed gives
   the same initial weights (state_dict equal).
2. Every simplification flag (S1-S5, S7, S8) builds, runs forward, and back-propagates the training loss (losses.total) with finite
   gradients; parameter counts reported.
Writes results/kim_compare/simplify/nbs_check.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import copy  # noqa: E402
import json  # noqa: E402

import torch  # noqa: E402

import config  # noqa: E402
import losses as LS  # noqa: E402
import model_lite2d_nb as NB  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_nbs as S  # noqa: E402

WT = Path(__file__).resolve().parents[2]
CK = envguard.KIRA_ROOT / "checkpoints"
FLAGS = {"S1_no_film": dict(film=False), "S2_single_gauss": dict(att_mix=1), "S3_two_blocks": dict(blocks=2),
         "S4_no_cbf_stream": dict(cbf_stream=False), "S5_g_h_att": dict(g_mode="h_att"), "S7_no_attention": dict(token_mixer="none"),
         "S8_one_head": dict(heads=1), "ALL": dict(film=False, att_mix=1, blocks=2, cbf_stream=False, g_mode="h_att",
                                                     token_mixer="none", heads=1)}


def inputs(seed=0, B=2, K=3, Z=6, Y=48, X=48):
    g = torch.Generator().manual_seed(seed)
    pv = torch.rand(B, 3, Z, Y, X, generator=g)
    pv = pv / pv.sum(1, keepdim=True)
    return dict(ybar=torch.rand(B, K, Z, Y, X, generator=g) * 0.01 + 1e-4, kmask=torch.ones(B, K, dtype=torch.bool), pv=pv,
                m0rel=0.5 + torch.rand(B, Z, Y, X, generator=g), plds=torch.tensor([[1.525, 2.025, 3.025]] * B),
                tau=torch.full((B,), 1.8), n_avg=torch.full((B,), 4.0), sig=torch.full((B, Z, Y, X), 1e-4))


def main():
    cfg = config.load(str(envguard.KIRA_ROOT / "configs" / "lite2d_nb_3.yaml"))
    out = dict(defaults={}, flags={})
    torch.manual_seed(1234)
    a = NB.KiraLite2DNB(cfg)
    torch.manual_seed(1234)
    b = S.KiraLite2DNBS(cfg)
    sa, sb = a.state_dict(), b.state_dict()
    out["defaults"]["same_init"] = bool(sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa))
    x = inputs()
    for run in ("lite2d_nb_3", "kira_nb_c3_s1"):
        d = torch.load(CK / run / "best.pt", map_location="cpu", weights_only=False)["model"]
        for m in (a, b):
            sd = m.state_dict()
            m.load_state_dict({k: v.to(sd[k].dtype) for k, v in d.items()}, strict=True)
            m.eval()
        with torch.no_grad():
            oa, ob = a(x), b(x)
        diff = {k: (bool(torch.equal(oa[k], ob[k])) if torch.is_tensor(oa[k]) else None) for k in oa}
        out["defaults"][run] = dict(strict_load=True, keys_equal=sorted(oa) == sorted(ob), identical=all(v for v in diff.values() if v is not None),
                                    per_key=diff)
    lam = dict(router=0.2, grad=0.1, resynth=0.5, resid=0.0)
    B, Z, Y, X = 2, 6, 48, 48
    g = torch.Generator().manual_seed(1)
    batch = dict(brain=torch.ones(B, Z, Y, X, dtype=torch.bool), att=0.5 + 3 * torch.rand(B, Z, Y, X, generator=g),
                 cbf=60 * torch.rand(B, Z, Y, X, generator=g), regime=torch.randint(0, 3, (B, Z, Y, X), generator=g))
    for name, fl in FLAGS.items():
        c = copy.deepcopy(cfg)
        c["arch"].update(fl)
        torch.manual_seed(1234)
        m = S.KiraLite2DNBS(c).train()
        o = m(x)
        lm = dict(lam, router=0.0 if fl.get("att_mix") == 1 else lam["router"])
        loss, terms = LS.total(o, batch, lm, edge_axes=(2, 3))
        loss.backward()
        gf = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        nograd = [n for n, p in m.named_parameters() if p.grad is None]
        out["flags"][name] = dict(flags=fl, params=S.param_report(m), loss=float(loss), terms=terms, finite_grads=bool(gf),
                                  params_without_grad=nograd, att_range=[float(o["att"].min()), float(o["att"].max())])
    od = WT / "results" / "kim_compare" / "simplify"
    od.mkdir(parents=True, exist_ok=True)
    (od / "nbs_check.json").write_text(json.dumps(out, indent=1))
    ok = out["defaults"]["same_init"] and all(out["defaults"][r]["identical"] for r in ("lite2d_nb_3", "kira_nb_c3_s1")) and \
        all(v["finite_grads"] and not v["params_without_grad"] for v in out["flags"].values())
    print(json.dumps(dict(same_init=out["defaults"]["same_init"],
                          identical={r: out["defaults"][r]["identical"] for r in ("lite2d_nb_3", "kira_nb_c3_s1")},
                          params={k: v["params"]["total"] for k, v in out["flags"].items()},
                          no_grad={k: v["params_without_grad"] for k, v in out["flags"].items() if v["params_without_grad"]},
                          finite={k: v["finite_grads"] for k, v in out["flags"].items()}, ok=ok), indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
