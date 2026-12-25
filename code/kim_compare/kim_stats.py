"""Training-distribution statistics for the Kim runs (results/kim_compare/README.md, A3 and addition 2), computed once before training:
- whitening mean c = mean dM/M0 (ybar / m0rel, all 3 PLD channels) over brain voxels;
- training-target means over training-mask voxels (brain & ATT < 3.025 s): CBF, ATT in ms, CBF / 60, ATT[s] / 1.5.
200 slabs of 6x48x48 from the training simulator (phase B options, PLD3), seed stream 77 (separate from the training seeds
1234/4321/5678 x 1e7 + patches). Output: results/kim_compare/train_stats.json (worktree). Usage: python code/kim_compare/kim_stats.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

import json  # noqa: E402

import torch  # noqa: E402

import config  # noqa: E402
import kira_sim as ks  # noqa: E402
import physics as ph  # noqa: E402
import preprocess as pp  # noqa: E402
import train as T  # noqa: E402

WT = Path(__file__).resolve().parents[2]
OUT = WT / "results" / "kim_compare" / "train_stats.json"
N, B, SEED, LIMIT = 200, 8, 77, 3.025


@torch.no_grad()
def main():
    cfg = config.load(str(WT / "configs" / "lite2d_nb_3.yaml"))
    t = cfg["train"]
    plds = list(ph.PHYS[t["plds"]])
    sim = ks.KiraSim(cfg, shape=tuple(t["patch"]))
    s = dict(x=0.0, nx=0, cbf=0.0, att=0.0, nt=0)
    for i in range(N // B):
        batch = sim.sample(B, plds, T.sample_opts("B", cfg), seed=SEED * 10**6 + i * B)
        x = pp.model_inputs(batch)
        p = x["ybar"].float() / x["m0rel"][:, None].float().clamp(min=0.05)
        br = batch["brain"].bool()
        s["x"] += float(p.permute(1, 0, 2, 3, 4)[:, br].sum())
        s["nx"] += int(br.sum()) * p.shape[1]
        m = br & (batch["att"].float() < LIMIT)
        s["cbf"] += float(batch["cbf"].float()[m].sum())
        s["att"] += float(batch["att"].float()[m].sum())
        s["nt"] += int(m.sum())
    c, cbf, att = s["x"] / s["nx"], s["cbf"] / s["nt"], s["att"] / s["nt"]
    res = dict(n_slabs=N, patch=t["patch"], plds=plds, seed_stream=SEED, att_limit_s=LIMIT, whiten_mean=c,
               n_brain_values=s["nx"], n_target_voxels=s["nt"],
               target_means=dict(raw=dict(cbf=cbf, att=att * 1000.0), scaled=dict(cbf=cbf / 60.0, att=att / 1.5)),
               note="ybar is dM normalised by the slab's brain-median M0; / m0rel gives voxel dM/M0 (the model input before whitening)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
