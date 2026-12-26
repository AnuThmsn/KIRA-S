"""Write Amendment 7 configs into configs/kim_compare/ (refuses to overwrite).

python code/kim_compare/make_nbs_configs.py screen
    nbs_S{1..8}_s1: kira_nb_c3_s1 (seed 1234, 8 epochs, SNR 2-30) + one simplification.
python code/kim_compare/make_nbs_configs.py combo <name> S3,S1,...
    <name>: kira_nb_c3_s1 + the listed simplifications together (greedy step; seed 1234, 8 epochs).
python code/kim_compare/make_nbs_configs.py min S3,S1,...
    kira_nbmin_f20_s{1,2,3}: kira_nb_f20_s{1,2,3} (S3 budget 90,000 / 56,250, seeds 1234 / 4321 / 5678) + the listed set.
"""
import copy
import sys
from pathlib import Path

import yaml

WT = Path(__file__).resolve().parents[2]
CD = WT / "configs" / "kim_compare"
SIMP = {"S1": ("no FiLM", dict(arch=dict(film=False))),
        "S2": ("single-Gaussian ATT head, no router loss", dict(arch=dict(att_mix=1), lam=dict(router=0.0))),
        "S3": ("2 M3 blocks", dict(arch=dict(blocks=2))),
        "S4": ("no CBF stream (r and CBF variance from h)", dict(arch=dict(cbf_stream=False))),
        "S5": ("g([h, ATT]) without pi and descriptor", dict(arch=dict(g_mode="h_att"))),
        "S6": ("no edge loss", dict(lam=dict(grad=0.0))),
        "S7": ("no token attention (Deep Sets)", dict(arch=dict(token_mixer="none"))),
        "S8": ("1 attention head", dict(arch=dict(heads=1)))}


def load(name):
    return yaml.safe_load((CD / f"{name}.yaml").read_text(encoding="utf-8"))


def apply(c, keys):
    c = copy.deepcopy(c)
    c["arch"]["nbs"] = True
    for k in keys:
        ch = SIMP[k][1]
        c["arch"].update(ch.get("arch", {}))
        if "lam" in ch:
            c["train"].setdefault("lam", {}).update(ch["lam"])
    return c


def write(name, c, note):
    p = CD / f"{name}.yaml"
    if p.exists():
        raise SystemExit(f"{p} exists: not overwritten")
    c["train"]["name"] = name
    p.write_text(f"# {name} (PREREG Amendment 7): {note}\n# Train: python code/kim_compare/train_nbs.py <absolute path of this file>\n"
                 + yaml.safe_dump(c, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("wrote", p.name)


def main(a):
    if a[0] == "screen":
        base = load("kira_nb_c3_s1")
        for k, (desc, _) in SIMP.items():
            write(f"nbs_{k}_s1", apply(base, [k]), f"kira_nb_c3_s1 (seed 1234, 8 epochs, SNR 2-30) + {k}: {desc}")
    elif a[0] == "combo":
        keys = a[2].split(",")
        write(a[1], apply(load("kira_nb_c3_s1"), keys), f"kira_nb_c3_s1 + {' + '.join(keys)} (greedy step)")
    elif a[0] == "min":
        keys = a[1].split(",")
        for s in (1, 2, 3):
            write(f"kira_nbmin_f20_s{s}", apply(load(f"kira_nb_f20_s{s}"), keys),
                  f"KIRA-NB-min = kira_nb_f20_s{s} (S3 budget, frozen data) + {' + '.join(keys)}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
