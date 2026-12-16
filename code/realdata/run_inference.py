"""Real-data inference and timing (results/realdata/README.md sections 1-2). Inference only (no training).
For each subject: LK2D (lite2d_3), kira3_fix (3 PLDs), NLLS-3 (3 PLDs), NLLS-4 (4 PLDs incl. the held-out 2.525 s).
Maps (local): results/realdata/<sub>/<model>_{cbf,att,cbf_sd,att_sd,flag}.nii.gz with the original affine
(model = lk2d | kira3_fix | nlls3 | nlls4). LK2D sensitivity runs (σ × 0.5, × 2, / 0.655; no-anatomy pv) ->
results/realdata/<sub>/sens/lk2d_<tag>_{cbf,att}.nii.gz. Timing -> results/realdata/<sub>/run.json.
Usage: python code/realdata/run_inference.py [sub-15 ...]"""
from __future__ import annotations

import copy
import json
import sys
import time

import rd_common as R  # noqa: I001  (envguard first)

import nibabel as nib
import numpy as np
import torch

import common
import config
import losses as L
import methods as MT
import model_lite2d as LK
import physics as ph
import preprocess as pp

SLAB = 8
TRAIN_PV = (0.4324, 0.4659, 0.0984)
NAMES = {"LK2D": "lk2d", "kira3_fix": "kira3_fix", "NLLS-3": "nlls3", "NLLS-4": "nlls4"}


def zyx(a):
    """(.., x, y, z) numpy -> (.., z, y, x)."""
    return np.ascontiguousarray(np.swapaxes(a, -1, -3))


def xyz(t):
    return np.ascontiguousarray(np.swapaxes(t.detach().float().cpu().numpy(), -1, -3))


def build_inputs(sub, plds_ms, sig, pv, dev="cuda", sig_mult=1.0):
    K = len(plds_ms)
    y = np.stack([sub["dm"][p] for p in plds_ms])
    s = np.stack([np.full(sub["shape"], sig[p] * sig_mult) for p in plds_ms])
    t = lambda a, dt=torch.float32: torch.as_tensor(zyx(a), dtype=dt, device=dev)[None]   # noqa: E731
    ybar, sg, m0, brain, pvt = t(y), t(s), t(sub["m0"]), t(sub["brain"], torch.bool), t(pv)
    n_avg = torch.full((1,), 4.0, device=dev)
    pre = pp.finish(ybar, sg, n_avg, m0, brain)
    plds = torch.tensor([R.PLD_S[p] for p in plds_ms], device=dev)[None]
    return dict(ybar=pre["ybar"], sig=pre["sig"], w=pre["w"], m0rel=pre["m0rel"], m0med=pre["m0med"], plds=plds,
                kmask=torch.ones(1, K, dtype=torch.bool, device=dev), tau=torch.full((1,), ph.TAU, device=dev), n_avg=n_avg,
                pv=pvt, brain=brain)


def zslice(x, z0, z1):
    out = {}
    for k, v in x.items():
        if k in ("ybar", "sig", "w", "pv"):
            out[k] = v[:, :, z0:z1]
        elif k in ("m0rel", "brain"):
            out[k] = v[:, z0:z1]
        else:
            out[k] = v
    return out


def cbf_sd_from_l1p(mu, sd):
    return torch.sqrt((torch.exp(sd ** 2) - 1).clamp(min=0) * torch.exp(2 * mu + sd ** 2))


def kira_out(o):
    m1, v1 = L.log1p_cbf_moments(o)
    return dict(cbf=o["cbf"].float(), att=o["att"].float(), cbf_sd=cbf_sd_from_l1p(m1.float(), v1.float().sqrt()),
                att_sd=o["att_var"].float().sqrt(), flag=o["flag"].float())


def load_lk2d(dev):
    cfg = config.load(str(R.ROOT / "configs" / "lite2d_3.yaml"))
    net = LK.KiraLite2D(cfg).to(dev).eval()
    common.load_weights(net, MT.CK / "lite2d_3" / "best.pt")
    return net


def load_k3(dev):
    import model as M
    cfg = config.load(str(R.ROOT / "configs" / "kira3_fix.yaml"))
    net = M.KiraNet(cfg).to(dev).eval()
    bp = R.ROOT / "data" / "residual_basis.pt"
    if bp.exists():
        net.set_basis(bp)
    common.load_weights(net, MT.CK / "kira3_fix" / "best.pt")
    return net


@torch.no_grad()
def run_lk2d(net, x):
    dev = x["ybar"].device
    Z = x["ybar"].shape[2]
    parts = []
    for z0 in range(0, Z, SLAB):
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            o = net(zslice(x, z0, min(Z, z0 + SLAB)))
        parts.append(kira_out(o))
    return {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}


@torch.no_grad()
def run_k3(net, x, chunk=None, margin=8):
    dev = x["ybar"].device
    Z = x["ybar"].shape[2]
    if chunk is None:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            return kira_out(net(x))
    parts = []
    for z0 in range(0, Z, chunk):
        a, b = max(0, z0 - margin), min(Z, z0 + chunk + margin)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            o = kira_out(net(zslice(x, a, b)))
        parts.append({k: v[:, z0 - a:z0 - a + min(chunk, Z - z0)] for k, v in o.items()})
    return {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}


@torch.no_grad()
def run_nlls(x, plds_s, sig_norm):
    """methods._nlls (LM, bounds CBF 0-200, ATT 0.1-4.0) + Cramer-Rao SDs from the Jacobian at the fit; flag = ATT <= first
    PLD or ATT >= last PLD + tau."""
    m = MT._nlls("NLLS", plds_s)
    o = m.predict(x)
    cbf, att = o["cbf"].float(), o["att"].float()
    br = x["brain"]
    w = torch.tensor(plds_s, device=cbf.device, dtype=torch.float64)
    c, a, sc = cbf[br].double(), att[br].double(), x["m0rel"][br].double()
    s1 = sc[:, None] * ph.buxton(torch.ones_like(c)[:, None], a[:, None], w[None])             # dS/dCBF (linear)
    h = 1e-3
    da = sc[:, None] * (ph.buxton(c[:, None], (a + h)[:, None], w[None]) - ph.buxton(c[:, None], (a - h)[:, None], w[None])) / (2 * h)
    iv = 1.0 / torch.tensor(sig_norm, device=cbf.device, dtype=torch.float64) ** 2
    F11, F12, F22 = (s1 * s1 * iv).sum(1), (s1 * da * iv).sum(1), (da * da * iv).sum(1)
    det = (F11 * F22 - F12 ** 2).clamp(min=1e-30)
    cs, as_ = torch.full_like(cbf, float("nan")), torch.full_like(att, float("nan"))
    cs[br], as_[br] = (F22 / det).clamp(min=0).sqrt().float().clamp(max=1e4), (F11 / det).clamp(min=0).sqrt().float().clamp(max=1e2)
    flag = ((att <= min(plds_s)) | (att >= max(plds_s) + ph.TAU)).float()
    return dict(cbf=cbf, att=att, cbf_sd=cs, att_sd=as_, flag=flag)


def save_maps(sub, tag, out, folder=None):
    od = R.OUT / sub["sid"] / (folder or "")
    for k, v in out.items():
        a = xyz(v[0])
        a[~sub["brain"]] = np.nan
        R.save_nii(a, sub, od / f"{tag}_{k}.nii.gz")


def bench(fn, x, dev, warm=3, runs=10):
    for _ in range(warm):
        fn(x)
    if dev == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return dict(mean_s=float(np.mean(ts)), sd_s=float(np.std(ts, ddof=1)) if runs > 1 else 0.0, warmup=warm, runs=runs,
                peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None)


def subject(sid, lk, k3, k3_chunk):
    res = dict(sid=sid, timing={})
    t0 = time.perf_counter()
    sub = R.load_subject(sid)
    sig = {p: v["sigma"] for p, v in R.sigma_k(sub).items()}
    pv = np.moveaxis(np.asarray(nib.load(str(R.OUT / sid / "pv.nii.gz")).dataobj, dtype=np.float32), -1, 0)
    pv = pv * sub["mask"][None]
    x3 = build_inputs(sub, R.MODEL_PLDS, sig, pv)
    x4 = build_inputs(sub, R.PLD_MS, sig, pv)
    torch.cuda.synchronize()
    res["timing"]["load_preprocess_s"] = time.perf_counter() - t0
    res["timing"]["segmentation_s"] = json.loads((R.OUT / sid / "segment.json").read_text())["seconds"]
    nb = int(sub["brain"].sum())
    res.update(brain_voxels=nb, volume_voxels=int(np.prod(sub["shape"])), sigma=sig, m0med=float(x3["m0med"]))
    outs = {}
    # production runs + GPU timing
    outs["LK2D"] = run_lk2d(lk, x3)
    outs["kira3_fix"] = run_k3(k3, x3, k3_chunk)
    res["timing"]["LK2D_gpu"] = bench(lambda x: run_lk2d(lk, x), x3, "cuda")
    res["timing"]["kira3_fix_gpu"] = bench(lambda x: run_k3(k3, x, k3_chunk), x3, "cuda")
    for nm, x, pl in (("NLLS-3", x3, R.MODEL_PLDS), ("NLLS-4", x4, R.PLD_MS)):
        sn = [sig[p] / float(x["m0med"]) for p in pl]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        outs[nm] = run_nlls(x, [R.PLD_S[p] for p in pl], sn)
        torch.cuda.synchronize()
        res["timing"][f"{nm}_gpu"] = dict(mean_s=time.perf_counter() - t1, runs=1, note="LM fit + Jacobian SDs, one run")
    for nm, o in outs.items():
        save_maps(sub, NAMES[nm], o)
    # CPU timing (fp32): one timed run first; 3 warm-ups + 10 runs if it takes < 20 s, else 1 + 3
    cpu = {}
    for nm, net, fn in (("LK2D", lk, run_lk2d), ("kira3_fix", k3, lambda n, x: run_k3(n, x, k3_chunk))):
        nc = copy.deepcopy(net).cpu().float()
        xc = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in x3.items()}
        t1 = time.perf_counter()
        fn(nc, xc)
        one = time.perf_counter() - t1
        w, r = (3, 10) if one < 20 else (1, 3)
        cpu[nm] = bench(lambda x: fn(nc, x), xc, "cpu", w, r)
        cpu[nm]["first_run_s"] = one
        del nc, xc
    res["timing"]["cpu"] = cpu
    res["torch_threads"] = torch.get_num_threads()
    # LK2D sensitivity runs
    sens = {}
    for tag, mult in (("sigx0p5", 0.5), ("sigx2", 2.0), ("sigd0p655", 1 / 0.655)):
        sens[tag] = run_lk2d(lk, build_inputs(sub, R.MODEL_PLDS, sig, pv, sig_mult=mult))
    pv0 = np.stack([np.where(sub["mask"], f, 0.0) for f in TRAIN_PV]).astype(np.float32)
    sens["noanat"] = run_lk2d(lk, build_inputs(sub, R.MODEL_PLDS, sig, pv0))
    for tag, o in sens.items():
        save_maps(sub, f"lk2d_{tag}", {k: o[k] for k in ("cbf", "att")}, "sens")
    (R.OUT / sid / "run.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    torch.backends.cudnn.benchmark = True
    lk, k3 = load_lk2d("cuda"), load_k3("cuda")
    sids = sys.argv[1:] or list(R.subjects())
    # kira3_fix: whole volume if it fits, else overlapping z-slabs (chunk 16, margin 8)
    k3_chunk = None
    try:
        sub = R.load_subject(sids[0])
        pv = np.moveaxis(np.asarray(nib.load(str(R.OUT / sids[0] / "pv.nii.gz")).dataobj, dtype=np.float32), -1, 0)
        run_k3(k3, build_inputs(sub, R.MODEL_PLDS, {p: v["sigma"] for p, v in R.sigma_k(sub).items()}, pv))
    except torch.cuda.OutOfMemoryError:
        k3_chunk = 16
        torch.cuda.empty_cache()
    print("kira3_fix mode:", "whole volume" if k3_chunk is None else f"z-slabs {k3_chunk} + margin 8", flush=True)
    for sid in sids:
        r = subject(sid, lk, k3, k3_chunk)
        r["kira3_fix_mode"] = "whole volume" if k3_chunk is None else f"z-slabs {k3_chunk} + margin 8"
        (R.OUT / sid / "run.json").write_text(json.dumps(r, indent=1))
        t = r["timing"]
        print(sid, "brain", r["brain_voxels"], "load %.2fs seg %.0fs" % (t["load_preprocess_s"], t["segmentation_s"]),
              "LK2D gpu %.3f+-%.3f" % (t["LK2D_gpu"]["mean_s"], t["LK2D_gpu"]["sd_s"]),
              "k3 gpu %.3f+-%.3f" % (t["kira3_fix_gpu"]["mean_s"], t["kira3_fix_gpu"]["sd_s"]),
              "NLLS3 %.2f NLLS4 %.2f" % (t["NLLS-3_gpu"]["mean_s"], t["NLLS-4_gpu"]["mean_s"]),
              "cpu LK2D %.2f k3 %.2f" % (t["cpu"]["LK2D"]["mean_s"], t["cpu"]["kira3_fix"]["mean_s"]), flush=True)


if __name__ == "__main__":
    main()
