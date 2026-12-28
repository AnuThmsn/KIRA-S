"""kim-explore (EXPLORATORY): write the setting-ALL configs from the frozen final configs (PREREG_EXPLORE.md 2.1-2.2).
Text copy of configs/kim_compare/{kira_nbmin_f20,kim_f20}_s{k}.yaml with only: train.name, train.plds pld3 -> plds_base, and for
H-CNN arch.kim_whiten_mean from results/kim_explore/train_stats_all.json. Refuses to overwrite.
Usage: python code/kim_explore/make_configs.py"""
import json
import re
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
SRC, DST = WT / "configs" / "kim_compare", WT / "configs" / "kim_explore"


def main():
    c_all = json.loads((WT / "results" / "kim_explore" / "train_stats_all.json").read_text())
    assert c_all["plds"] == [1.525, 2.025, 2.525, 3.025], c_all["plds"]
    DST.mkdir(parents=True, exist_ok=True)
    for fam, new in (("kira_nbmin_f20", "kira_nbmin_all"), ("kim_f20", "kim_all")):
        for k in (1, 2, 3):
            s = (SRC / f"{fam}_s{k}.yaml").read_text()
            out = DST / f"{new}_s{k}.yaml"
            if out.exists():
                raise SystemExit(f"{out} exists: refusing to overwrite")
            hdr = (f"# {new}_s{k} (kim-explore, EXPLORATORY, PREREG_EXPLORE.md 2): copy of configs/kim_compare/{fam}_s{k}.yaml with\n"
                   f"# only train.name, train.plds = plds_base (1.525/2.025/2.525/3.025 s)"
                   + (" and arch.kim_whiten_mean (ALL) changed.\n" if fam == "kim_f20" else " changed.\n"))
            s, n1 = re.subn(rf"name: {fam}_s{k}\n", f"name: {new}_s{k}\n", s)
            s, n2 = re.subn(r"plds: pld3\n", "plds: plds_base\n", s)
            n3 = 1
            if fam == "kim_f20":
                s, n3 = re.subn(r"kim_whiten_mean: [0-9.eE+-]+\n", f"kim_whiten_mean: {c_all['whiten_mean']!r}\n", s)
            assert (n1, n2, n3) == (1, 1, 1), (fam, k, n1, n2, n3)
            out.write_text(hdr + s)
            print("wrote", out.name)


if __name__ == "__main__":
    main()
