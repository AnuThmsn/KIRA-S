"""Pre-registered checks for Kim runs (results/kim_compare/README.md), validation set only.
  stall <run>      after epoch 1 / 3: share of validation brain voxels with CBF output exactly 0 and ATT output exactly 0 (latest
                   epoch checkpoint) + validation-loss history; verdict "stalled" / "ok" / "diverged"
  select r1 r2     mean normalised RMSE = (CBF RMSE / 60 + ATT RMSE[s] / 1.5) / 2 over all validation brain voxels (best.pt)
Output: results/kim_compare/checks/<run>_e<epoch>.json, results/kim_compare/checks/select.json (worktree).
Usage: python code/kim_compare/kim_check.py stall kim_paper3_s1 | select kim_paper3_s1 kim_paper3_scaled_s1"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402
import math  # noqa: E402

import torch  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import eval_sets as es  # noqa: E402
import physics as ph  # noqa: E402
import train_kim as TK  # noqa: E402

WT = Path(__file__).resolve().parents[2]
OUT = WT / "results" / "kim_compare" / "checks"
CK = envguard.KIRA_ROOT / "checkpoints"


def cfg_of(run):
    return config.load(str(WT / "configs" / "kim_compare" / f"{run}.yaml"))


@torch.no_grad()
def val_pass(run, ckpt):
    cfg = cfg_of(run)
    net = TK.build_kim(cfg).cuda().eval()
    d = common.load_weights(net, ckpt)
    plds = list(ph.PHYS[cfg["train"]["plds"]])
    s = dict(n=0, z_cbf=0, z_att=0, se_c=0.0, se_a=0.0)
    for ch in es.iter_chunks(cfg, "val"):
        for b in range(ch["cbf"].shape[0]):
            db = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == ch["cbf"].shape[0] else v) for k, v in ch.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                o = net(es.model_inputs(db, plds))
            m = db["brain"].bool()
            s["n"] += int(m.sum())
            s["z_cbf"] += int((o["out_cbf"][m] == 0).sum())
            s["z_att"] += int((o["out_att"][m] == 0).sum())
            s["se_c"] += float(((o["cbf"] - db["cbf"].float())[m] ** 2).sum())
            s["se_a"] += float(((o["att"] - db["att"].float())[m] ** 2).sum())
    rc, ra = math.sqrt(s["se_c"] / s["n"]), math.sqrt(s["se_a"] / s["n"])
    return d, dict(n_voxels=s["n"], zero_cbf=s["z_cbf"] / s["n"], zero_att=s["z_att"] / s["n"], rmse_cbf=rc, rmse_att=ra,
                   norm_rmse=(rc / 60.0 + ra / 1.5) / 2)


def stall(run):
    last = common.latest_ckpt(CK / run)
    d, v = val_pass(run, last)
    hist = d["state"]["history"]
    ep = d["state"]["epoch"]
    vl = [h["val_loss"] for h in hist]
    verdict, why = "ok", []
    if ep == 1 and (v["zero_cbf"] > 0.5 or v["zero_att"] > 0.5):
        verdict = "stalled"
        why.append(f"epoch 1 zero outputs: CBF {v['zero_cbf']:.3f}, ATT {v['zero_att']:.3f} (> 0.5)")
    if ep >= 3 and not vl[2] < vl[0]:
        verdict = "stalled"
        why.append(f"val loss did not fall between epochs 1 and 3 ({vl[0]:.4g} -> {vl[2]:.4g})")
    if any(not math.isfinite(x) for x in vl):
        verdict = "diverged" if verdict == "ok" else verdict
        why.append("non-finite val loss")
    above = [i for i in range(2, len(vl)) if vl[i] > vl[0]]
    if any(i - 1 in above for i in above):
        verdict = "diverged" if verdict == "ok" else verdict
        why.append(f"val loss above epoch 1's on two consecutive epochs >= 3 (epochs {[i + 1 for i in above]})")
    res = dict(run=run, checkpoint=last.name, epoch=ep, val_loss_history=vl, verdict=verdict, reasons=why, **v)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run}_e{ep}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return verdict


def select(r1, r2):
    out = {}
    for r in (r1, r2):
        _, v = val_pass(r, CK / r / "best.pt")
        out[r] = v
    chosen = min(out, key=lambda r: out[r]["norm_rmse"])
    res = dict(rule="mean normalised RMSE = (CBF RMSE / 60 + ATT RMSE[s] / 1.5) / 2, all validation brain voxels, best.pt",
               runs=out, chosen=chosen)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "select.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return chosen


if __name__ == "__main__":
    if sys.argv[1] == "stall":
        stall(sys.argv[2])
    else:
        select(sys.argv[2], sys.argv[3])
