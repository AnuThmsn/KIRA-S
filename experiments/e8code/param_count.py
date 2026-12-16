"""Per-module parameter count of KIRA-S models built from experiment configs (lite/loss job, Part B).
Usage: python experiments/e8code/param_count.py E78_combined [EXP ...]   (prints a markdown table)
       python experiments/e8code/param_count.py --variants                (B_REF-style size variants, forward/backward check)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "kscode"))
import ks_train as KT  # noqa: E402,I001  (envguard)

import torch  # noqa: E402
import yaml  # noqa: E402

GROUPS = [("token encoder M1", ("m1.",)), ("trunk", ("trunk_in.", "trunk.")), ("router", ("m4.router.",)),
          ("ATT experts", ("m4.experts.",)), ("CBF head g", ("g.",)), ("r term", ("r.",)),
          ("CBF variance head", ("cbf_var.",)), ("CBF mixture head", ("mix.",))]
EXP = ROOT / "experiments"
BASE = dict(k=3, abl=dict(cbf_mix=True, pool_feat=True))
VARIANTS = {"B_REF (E78)": {}, "E90 width 48": dict(width=48), "E91 width 32": dict(width=32), "E92 blocks 2": dict(blocks=2),
            "E93 M1 1 layer": dict(tok_layers=1), "E94 token d 24": dict(tok_d=24), "E95 expert hidden 32": dict(exp_hidden=32),
            "E96 g hidden 48": dict(g_hidden=48), "E97 Fourier 4": dict(tok_nf=4)}


def counts(net):
    out, seen = {}, 0
    for name, pref in GROUPS:
        n = sum(p.numel() for k, p in net.named_parameters() if k.startswith(pref))
        out[name] = n
        seen += n
    tot = sum(p.numel() for p in net.parameters())
    out["other"] = tot - seen
    out["total"] = tot
    return out


def table(rows):
    cols = [g for g, _ in GROUPS] + ["other", "total"]
    L = ["| Model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for nm, c in rows.items():
        L.append(f"| {nm} | " + " | ".join(f"{c[x]:,}" for x in cols) + " |")
    return "\n".join(L)


def main():
    rows = {}
    if sys.argv[1:] == ["--variants"]:
        import sig_common as sc
        v = sc.load_signal_set("val")
        y, s = sc.inputs(v["ybar6"][:2048], v["sig6"][:2048], 3, med_frac=0.1)
        w = torch.tensor(sc.plds_of(3), device="cuda")
        for nm, kw in VARIANTS.items():
            net = KT.make_net(dict(BASE, **kw)).cuda()
            o = net(y, s, w)
            (o["cbf"].mean() + o["att"].mean() + o["mix_v"].mean()).backward()
            fin = all(bool(torch.isfinite(o[x]).all()) for x in ("cbf", "att", "mix_v"))
            nog = [k for k, p in net.named_parameters() if p.grad is None]
            assert fin and not nog, (nm, fin, nog)
            rows[nm] = counts(net)
        print(table(rows))
        print("variants: forward/backward finite, every parameter has a gradient: PASS")
        return
    for e in sys.argv[1:]:
        cfg = yaml.safe_load((EXP / e / "config.yaml").read_text())
        rows[e] = counts(KT.make_net(cfg))
    print(table(rows))


if __name__ == "__main__":
    main()
