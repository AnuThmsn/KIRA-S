"""1d (results/realdata/seg2/README.md): KIRA inference on sub-15/16/17 with the chosen seg2 tissue fractions
(results/realdata/seg2/<sub>/pv.nii.gz). Inputs exactly as code/realdata/run_inference.py (option-A sigma, 3 PLDs, AMP fp16);
only pv changes. NLLS-3 / NLLS-4 do not use pv: their maps are reused from results/realdata/<sub>/.
Maps -> results/realdata/seg2/<sub>/<tag>_{cbf,att,cbf_sd,att_sd,flag}.nii.gz
Usage: python code/realdata/seg2/infer2.py lk2d kira3_fix [lk2d_s2 lk2d_s3]"""
from __future__ import annotations

import json
import sys
import time

import s2common as S  # noqa: I001

import numpy as np
import torch

import run_inference as RI
import common
import config
import methods as MT
import model_lite2d as LK

R = S.R
LK_RUNS = {"lk2d": "lite2d_3", "lk2d_s2": "lite2d_3_s2", "lk2d_s3": "lite2d_3_s3"}


def load_lk(run, dev="cuda"):
    cfg = config.load(str(R.ROOT / "configs" / f"{run}.yaml"))
    net = LK.KiraLite2D(cfg).to(dev).eval()
    common.load_weights(net, MT.CK / run / "best.pt")
    return net


def save(sub, tag, out):
    od = S.OUT2 / sub["sid"]
    for k, v in out.items():
        a = RI.xyz(v[0])
        a[~sub["brain"]] = np.nan
        R.save_nii(a, sub, od / f"{tag}_{k}.nii.gz")


def main(tags):
    torch.backends.cudnn.benchmark = True
    nets = {}
    for t in tags:
        nets[t] = load_lk(LK_RUNS[t]) if t in LK_RUNS else RI.load_k3("cuda")
    log = {}
    for sid in R.subjects():
        sub = R.load_subject(sid)
        sig = {p: v["sigma"] for p, v in R.sigma_k(sub).items()}
        pv = S.load_pv(S.OUT2 / sid / "pv.nii.gz") * sub["mask"][None]
        x3 = RI.build_inputs(sub, R.MODEL_PLDS, sig, pv)
        old = json.loads((R.OUT / sid / "run.json").read_text())
        for t, net in nets.items():
            t0 = time.perf_counter()
            if t in LK_RUNS:
                o = RI.run_lk2d(net, x3)
            else:
                chunk = None if old.get("kira3_fix_mode", "whole volume") == "whole volume" else 16
                try:
                    o = RI.run_k3(net, x3, chunk)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    o = RI.run_k3(net, x3, 16)
            torch.cuda.synchronize()
            save(sub, t, o)
            log[f"{sid}/{t}"] = time.perf_counter() - t0
            print(sid, t, "%.2fs" % log[f"{sid}/{t}"], flush=True)
        del x3
        torch.cuda.empty_cache()
    p = S.OUT2 / "infer2_log.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev.update(log)
    p.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["lk2d", "kira3_fix"])
