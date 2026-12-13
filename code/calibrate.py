"""Conformal calibration (brief v2, section 9) for each KIRA model, on the calib set only.

Scores |truth - mu| / sigma for ATT and for log(CBF + 1) (the CBF head's Gaussian; +1 as in the loss),
grouped by (most-likely regime x dominant tissue). q_g = ceil((n_g + 1) 0.9) / n_g empirical quantile.
Metric voxels: brain with GM or WM fraction >= 0.5. Saves checkpoints/<run>/conformal.json.
"""
import envguard  # noqa: F401  (must be first)

import json
import math

import numpy as np
import torch

import config
import diskguard
import eval_sets as es
import methods as MT

LEVEL = 0.9
RUNS = (("KIRA-3", "kira3.yaml", "kira3/best.pt"), ("KIRA-3-D", "kira3_distill.yaml", "kira3_distill/best.pt"),
        ("KIRA-6", "kira6.yaml", "kira6/best.pt"))


def conformal_q(scores: np.ndarray, level: float = LEVEL) -> float:
    n = scores.size
    if n == 0:
        return float("nan")
    k = min(n, math.ceil((n + 1) * level))
    return float(np.sort(scores)[k - 1])


def calibrate(name: str, cfg_name: str, ckpt: str) -> dict:
    cfg = config.load()
    conf_p = MT.CK / ckpt.split("/")[0] / "conformal.json"
    if conf_p.exists():
        conf_p.unlink()                              # recompute from scratch, never reuse test data
    m = MT._kira(name, cfg_name, ckpt)
    sa = [[] for _ in range(9)]
    sc = [[] for _ in range(9)]
    for d in es.iter_chunks(cfg, "calib"):
        for b in range(d["cbf"].shape[0]):
            db = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == d["cbf"].shape[0] else v)
                  for k, v in d.items()}
            x = es.model_inputs(db, m.plds)
            o = m.predict(x)
            msk = db["brain"] & ((db["pv"][:, 0] >= 0.5) | (db["pv"][:, 1] >= 0.5))
            g = MT.group_index(o["pi"], db["pv"])[msk]
            s_att = ((db["att"] - o["att"]).abs() / o["att_sd"].clamp(min=1e-6))[msk]
            s_cbf = ((torch.log1p(db["cbf"].clamp(min=0)) - o["l1p_mu"]).abs() / o["l1p_sd"].clamp(min=1e-6))[msk]
            for gi in range(9):
                sel = g == gi
                if sel.any():
                    sa[gi].append(s_att[sel].half().cpu().numpy())
                    sc[gi].append(s_cbf[sel].half().cpu().numpy())
        del d
    cat = lambda lst: np.concatenate(lst).astype(np.float32) if lst else np.zeros(0, np.float32)  # noqa: E731
    all_a, all_c = cat([x for s in sa for x in s]), cat([x for s in sc for x in s])
    qa_all, qc_all = conformal_q(all_a), conformal_q(all_c)
    q_att, q_cbf, n_g = [], [], []
    for gi in range(9):
        a, c = cat(sa[gi]), cat(sc[gi])
        n_g.append(int(a.size))
        # groups with too few calibration voxels fall back to the pooled quantile
        q_att.append(conformal_q(a) if a.size >= 100 else qa_all)
        q_cbf.append(conformal_q(c) if c.size >= 100 else qc_all)
    rep = dict(model=name, level=LEVEL, groups="regime(argmax pi) x tissue(argmax pv): index = 3 r + t",
               q_att=q_att, q_cbf=q_cbf, n_per_group=n_g, q_att_pooled=qa_all, q_cbf_pooled=qc_all,
               raw_coverage_att_at_1sd_x1645=float((all_a <= 1.645).mean()),
               raw_coverage_cbf_at_1sd_x1645=float((all_c <= 1.645).mean()))
    diskguard.check("conformal write")
    conf_p.write_text(json.dumps(rep, indent=2))
    return rep


def main() -> None:
    for name, cf, ck in RUNS:
        if (MT.CK / ck).exists():
            rep = calibrate(name, cf, ck)
            print(name, "q_att", np.round(rep["q_att"], 3).tolist(), "q_cbf", np.round(rep["q_cbf"], 3).tolist(),
                  "raw Gaussian 90% coverage att/cbf", round(rep["raw_coverage_att_at_1sd_x1645"], 3),
                  round(rep["raw_coverage_cbf_at_1sd_x1645"], 3))


if __name__ == "__main__":
    main()
