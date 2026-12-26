"""PREREG Amendment 7, S2 flag (validation only). On val (brain voxels), the current KIRA-NB flag is pi0 + pi2 > 0.5 (baseline
kira_nb_c3_s1, or the run given as --base). The single-Gaussian variant flags predicted ATT SD > t, with t chosen on val so the
flagged voxel share equals the baseline's share. Reports t, both shares and Cohen's kappa between the two flags.
python code/kim_compare/s7_flag.py <single-gaussian run> [--base RUN]   -> results/kim_compare/simplify/flag_<run>.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import eval_sets as es  # noqa: E402
import health as HH  # noqa: E402

WT = Path(__file__).resolve().parents[2]


def main(run, base="kira_nb_c3_s1"):
    torch.backends.cudnn.benchmark = True
    cfg = config.load()
    Mb, Ms = HH.Model(base), HH.Model(run)
    fb, sd = [], []
    for db in HH.iter_patches("val", cfg):
        x = es.model_inputs(db, HH.PLD3)
        b = db["brain"]
        ob, os_ = Mb(x), Ms(x)
        fb.append((ob["pi"][:, 0] + ob["pi"][:, 2] > 0.5)[b].cpu().numpy())
        sd.append(os_["att_var"].sqrt()[b].cpu().numpy())
    fb, sd = np.concatenate(fb), np.concatenate(sd)
    share = float(fb.mean())
    t = float(np.quantile(sd, 1.0 - share))
    fs = sd > t
    po = float((fb == fs).mean())
    pe = float(fb.mean() * fs.mean() + (1 - fb.mean()) * (1 - fs.mean()))
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    out = dict(run=run, base=base, voxels=int(fb.size), base_flag_share=share, threshold_att_sd_s=t, single_flag_share=float(fs.mean()),
               agreement=po, cohen_kappa=kappa, att_sd_quantiles={q: float(np.quantile(sd, q)) for q in (0.1, 0.5, 0.9, 0.99)})
    od = WT / "results" / "kim_compare" / "simplify"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"flag_{run}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[a.index("--base") + 1] if "--base" in a else "kira_nb_c3_s1")
