"""Uniform prediction interface for every method evaluated (KIRA models, NLLS, learned baselines)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import torch

import config
import lm
import losses as L
import physics as ph
from envguard import KIRA_ROOT

CK = KIRA_ROOT / "checkpoints"


@dataclass
class Method:
    name: str
    plds: list[float]
    predict: Callable[[dict], dict]       # model inputs -> dict(cbf, att, ...) [B, Z, Y, X]
    kind: str                             # kira | nlls | learned
    net: torch.nn.Module | None = None


def _kira(name: str, cfg_name: str, ckpt: str) -> Method:
    import common
    import model as M
    cfg = config.load(cfg_name)
    net = M.KiraNet(cfg).cuda().eval()
    bp = KIRA_ROOT / "data" / "residual_basis.pt"
    if bp.exists():
        net.set_basis(bp)
    common.load_weights(net, CK / ckpt)
    conf_p = CK / ckpt.split("/")[0] / "conformal.json"
    conf = json.loads(conf_p.read_text()) if conf_p.exists() else None

    @torch.no_grad()
    def pred(x: dict) -> dict:
        with torch.autocast("cuda", dtype=torch.float16):
            o = net(x)
        m1, v1 = L.log1p_cbf_moments(o)
        out = dict(cbf=o["cbf"].float(), att=o["att"].float(), att_sd=o["att_var"].float().sqrt(),
                   l1p_mu=m1, l1p_sd=v1.sqrt(), flag=o["flag"].float(), pi=o["pi"].float(), o=o)
        if conf is not None:
            out.update(apply_conformal(out, x["pv"], conf))
        return out

    return Method(name, list(ph.PHYS[cfg["train"]["plds"]]), pred, "kira", net)


def group_index(pi: torch.Tensor, pv: torch.Tensor) -> torch.Tensor:
    """Conformal group = most-likely regime (0..2) x dominant tissue (0 GM, 1 WM, 2 CSF) -> 0..8."""
    return pi.argmax(1) * 3 + pv.argmax(1)


def apply_conformal(out: dict, pv: torch.Tensor, conf: dict) -> dict:
    g = group_index(out["pi"], pv)
    qa = torch.tensor(conf["q_att"], device=g.device)[g]
    qc = torch.tensor(conf["q_cbf"], device=g.device)[g]
    a_lo, a_hi = out["att"] - qa * out["att_sd"], out["att"] + qa * out["att_sd"]
    c_lo = (torch.exp(out["l1p_mu"] - qc * out["l1p_sd"]) - 1).clamp(min=0)
    c_hi = torch.exp(out["l1p_mu"] + qc * out["l1p_sd"]) - 1
    return dict(att_lo=a_lo, att_hi=a_hi, cbf_lo=c_lo, cbf_hi=c_hi, att_unidentified=out["flag"] > 0.5)


def _nlls(name: str, plds: list[float]) -> Method:
    @torch.no_grad()
    def pred(x: dict) -> dict:
        B, K = x["ybar"].shape[:2]
        sh = x["ybar"].shape[2:]
        y = x["ybar"].float().permute(0, 2, 3, 4, 1).reshape(-1, K)
        scale = x["m0rel"].float().reshape(-1, 1)
        wts = x["n_avg"].float().reshape(B, 1).expand(B, sh.numel()).reshape(-1, 1).expand(-1, K)
        brain = x["brain"].reshape(-1)
        cbf = torch.zeros(y.shape[0], device=y.device)
        att = torch.zeros(y.shape[0], device=y.device)
        w = torch.tensor(plds, device=y.device)
        c, a, _ = lm.fit(y[brain].double(), w.double(), wts[brain].double(), scale[brain].double())
        cbf[brain], att[brain] = c.float(), a.float()
        return dict(cbf=cbf.reshape(B, *sh), att=att.reshape(B, *sh))

    return Method(name, plds, pred, "nlls")


def _learned(name: str, cfg_name: str, ckpt: str, mc: int = 0) -> Method:
    import baselines
    import common
    cfg = config.load(cfg_name)
    net = baselines.build(cfg["train"]["model"], cfg).cuda().eval()
    common.load_weights(net, CK / ckpt)

    @torch.no_grad()
    def pred(x: dict) -> dict:
        if mc:
            return baselines.mc_dropout(net, x, mc)
        return net(x)

    return Method(name, list(ph.PHYS[cfg["train"]["plds"]]), pred, "learned", net)


# Fast plan (user, 2026-12-13): 16x32x32 training, plain single-T1 simulator. Switch back to the full runs later.
import os
_RUNSET = os.environ.get("KIRA_RUNSET", "fast")     # fast (preliminary) | final
if _RUNSET == "fix":       # kira3_fix (restricted re-synthesis) as KIRA-3, against the final KIRA-6; outputs go elsewhere
    KIRA_RUNS = [("KIRA-3", "kira3_fix.yaml", "kira3_fix/best.pt"), ("KIRA-6", "kira6_final.yaml", "kira6_final/best.pt")]
else:
    KIRA_RUNS = [("KIRA-3", f"kira3_{_RUNSET}.yaml", f"kira3_{_RUNSET}/best.pt"),
                 ("KIRA-6", f"kira6_{_RUNSET}.yaml", f"kira6_{_RUNSET}/best.pt"),
                 ("KIRA-3-D", "kira3_distill.yaml", "kira3_distill/best.pt"),
                 # pure 2-D variant (user, 2026-12-14): M3 (1,7,7), CBF stream (1,3,3), in-plane edge loss; used once trained
                 ("KIRA-6-2D", "kira6_2d.yaml", "kira6_2d/best.pt")]


def available() -> list[Method]:
    """Every method whose checkpoint exists (NLLS always)."""
    out = []
    for nm, cf, ck in KIRA_RUNS:
        if (CK / ck).exists():
            out.append(_kira(nm, cf, ck))
    out += [_nlls("NLLS-3", list(ph.PHYS["pld3"])), _nlls("NLLS-6", list(ph.PHYS["pld6"]))]
    for nm, cf, mc in (("Kim-3", "kim3", 0), ("Kim-6", "kim6", 0), ("Luciw-3", "luciw3", 50), ("Luciw-6", "luciw6", 50),
                       ("QTMnet-3", "qtmnet3", 0), ("QTMnet-6", "qtmnet6", 0)):
        if (CK / cf / "best.pt").exists():
            out.append(_learned(nm, f"{cf}.yaml", f"{cf}/best.pt", mc))
    return out


ABLATIONS = [("ABL-full", "abl_full"), ("ABL-M4-single", "abl_m4_single"), ("ABL-no-M2", "abl_no_m2"),
             ("ABL-no-M3", "abl_no_m3"), ("ABL-no-basis", "abl_no_basis"), ("ABL-no-sigma", "abl_no_sigma"),
             ("ABL-smooth-ATT", "abl_smooth_att")]


def ablations() -> list[Method]:
    return [_kira(nm, f"ablations/{rn}.yaml", f"{rn}/best.pt") for nm, rn in ABLATIONS if (CK / rn / "best.pt").exists()]
