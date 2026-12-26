"""Stage S1 training-health and failure diagnostics (PREREG.md section 6), validation data only.

  python code/kim_compare/health.py make_val_snr          # validation probe: 20 phantoms x {noise-free, 3, 5, 10, 15, 20, 30}, seed 9311
  python code/kim_compare/health.py eval <run> [...]       # val, val_shift, val_ood, val_snr + invariance / physics / no-signal probes
  python code/kim_compare/health.py capacity <run> [...]   # 4.1b one-batch overfit (fresh init of <run>'s architecture)
Output: results/kim_compare/health/<run>.json, capacity_<run>.json, figures/gallery_<run>.png. No test set is read.
Probe seeds (all inside the audited 9301-9399 range, seed * 100,000 + i): 9301 capacity batch, 9311 val_snr, 9320 no-signal,
9330 pv shuffle permutation.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "signal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
import itertools  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import diskguard  # noqa: E402
import eval_sets as es  # noqa: E402
import evaluate as EVM  # noqa: E402
import kira_sim as ks  # noqa: E402
import metrics as MX  # noqa: E402
import model_lite2d as LK  # noqa: E402
import model_lite2d_nb as NB  # noqa: E402
import physics as ph  # noqa: E402
import preprocess as pp  # noqa: E402
import sig_eval as SE  # noqa: E402
import train as T  # noqa: E402
import train_kim as TK  # noqa: E402  (patches T.build_model / baselines.loss for Kim in this process)
import final_sets as FS  # noqa: E402
import sigfloor as SF  # noqa: E402

ROOT = envguard.KIRA_ROOT
WT = Path(__file__).resolve().parents[2]
OUT = WT / "results" / "kim_compare" / "health"
CK = ROOT / "checkpoints"
PLD3 = list(ph.PHYS["pld3"])
VAL_SNR = ROOT / "data" / "final" / "val_snr"
SNR_PROBE = [("noise_free", float("inf")), ("3", 3.0), ("5", 5.0), ("10", 10.0), ("15", 15.0), ("20", 20.0), ("30", 30.0)]
DIST_BINS = [("d0", 0, 0), ("d1", 1, 1), ("d2", 2, 2), ("d3_5", 3, 5), ("d6p", 6, 99)]
ATT_LO, ATT_HI = 0.1, 4.1


# ----------------------------------------------------------------------------------------------------- models
def cfg_path(run):
    p = WT / "configs" / "kim_compare" / f"{run}.yaml"
    return p if p.exists() else ROOT / "configs" / f"{run}.yaml"


class Model:
    def __init__(self, run, sigfloor=None):
        self.run = run
        self.sigfloor = sigfloor
        if run.startswith("kim_"):
            self.cfg = config.load(str(cfg_path(run)))
            self.kind = "kim"
            self.net = TK.build_model(self.cfg).cuda().eval()
        else:
            self.cfg = config.load(str(cfg_path(run)))
            self.kind = "kira_nb" if self.cfg["arch"].get("lite2d_nb") else "kira"
            if self.cfg["arch"].get("nbs"):                     # Amendment 7 simplification flags (model_nbs.py)
                import model_nbs as NBS
                self.net = NBS.KiraLite2DNBS(self.cfg).cuda().eval()
            else:
                self.net = (NB.KiraLite2DNB(self.cfg) if self.kind == "kira_nb" else LK.KiraLite2D(self.cfg)).cuda().eval()
        common.load_weights(self.net, CK / run / "best.pt")
        self.params = sum(p.numel() for p in self.net.parameters())

    @torch.no_grad()
    def __call__(self, x, amp=True):
        if self.kind == "kira" and self.sigfloor is not None:
            x = SF.apply(x, self.sigfloor)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            o = self.net(x)
        return {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in o.items()}


def family(run):
    if run.startswith("kim_paper3_scaled"):
        return "Kim"
    if run.startswith("kim_paper3_s"):
        return "Kim-raw"
    if run == "lite2d_3_e20":
        return "KIRA-σ-e20"
    return "KIRA-NB" if run.startswith("lite2d_nb_3") else "KIRA-σ"


# ----------------------------------------------------------------------------------------------------- data
def iter_patches(name, cfg):
    if name == "val":
        it = es.iter_chunks(cfg, "val")
    elif name.startswith("val_snr/"):
        it = SE.iter_dir(VAL_SNR / name.split("/", 1)[1])
    else:
        it = SE.iter_dir(ROOT / "data" / "final" / name)
    for d in it:
        Bc = d["cbf"].shape[0]
        for b in range(Bc):
            yield {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}
        del d


def make_val_snr():
    cfg = config.load()
    sim = ks.KiraSim(cfg)
    for nm, lv in SNR_PROBE:
        FS.write(sim, VAL_SNR / nm, "slab", 20, 9311, lambda i, lv=lv: ks.SampleOpts(robust_share=0.0, snr=lv, n_avg=4),
                 dict(set=f"val_snr/{nm}", snr=lv, n_avg=4, recipe="validation SNR probe: sig_data.build_slab recipe, robust 0, N 4"))


def edge_distance(brain):
    """[1, Z, Y, X] bool -> int distance class (0 = adjacent to non-brain or the patch border, 26-neighbourhood), capped at 6."""
    o = F.pad((~brain).float()[:, None], (1,) * 6, value=1.0)
    D = torch.full(brain.shape, 6, dtype=torch.long, device=brain.device)
    cur = o
    for k in range(6):
        cur = F.max_pool3d(cur, 3, stride=1, padding=1)
        hit = (cur[:, 0, 1:-1, 1:-1, 1:-1] > 0) & brain & (D == 6)
        D[hit] = k
    return D


def groups(db, dec_edges):
    S = EVM.strata(db, PLD3)
    base = S["all"]
    D = edge_distance(db["brain"])
    for nm, lo, hi in DIST_BINS:
        S[f"dist_{nm}"] = base & (D >= lo) & (D <= hi)
    if dec_edges is not None:
        c = db["cbf"]
        e = [-1e9] + list(dec_edges) + [1e9]
        for i in range(10):
            S[f"dec{i + 1}"] = base & (c > e[i]) & (c <= e[i + 1])
    return S


def metrics_of(s):
    """summed sufficient statistics [9] -> metric dict incl. slope / intercept / SD ratio."""
    n = s[0]
    if n < 2:
        return dict(n=int(n))
    m = MX.from_suff(np.asarray(s))
    mp, mt = s[4] / n, s[5] / n
    vp, vt = s[6] / n - mp ** 2, s[7] / n - mt ** 2
    cov = s[8] / n - mp * mt
    slope = cov / vt if vt > 0 else float("nan")
    return dict(n=int(n), rmse=float(m["rmse"]), mae=float(m["mae"]), bias=float(m["bias"]), ccc=float(m["ccc"]),
                slope=float(slope), intercept=float(mp - slope * mt), sd_ratio=float(math.sqrt(max(vp, 0) / vt)) if vt > 0 else float("nan"))


# ----------------------------------------------------------------------------------------------------- internals
class Recorder:
    def __init__(self, M):
        self.M, self.h = M, []
        self.brain_flat = None
        self.ent = None
        self.film = []
        self.kim_active = {}
        net = M.net
        if M.kind.startswith("kira"):
            enc = net.m1
            orig = enc._attend
            rec = self

            def _attend(this, q, k, v, km, mode):
                with torch.no_grad():
                    sc = (q.float() @ k.float().transpose(-1, -2)) * q.shape[-1] ** -0.5
                    sc = sc.masked_fill(~km[:, None, None, :], float("-inf"))
                    p = torch.softmax(sc, -1)
                    kv = km.sum(1).clamp(min=2).float()
                    e = -(p * torch.log(p.clamp(min=1e-12))).sum(-1).mean(-1) / torch.log(kv)[:, None]   # [N, H]
                    if rec.brain_flat is not None and rec.brain_flat.numel() == e.shape[0]:
                        sel = e[rec.brain_flat]
                        s = torch.stack([sel.sum(0), torch.full((e.shape[1],), float(sel.shape[0]), device=e.device)])
                        rec.ent = s if rec.ent is None else rec.ent + s
                return orig(q, k, v, km, mode)
            enc._attend = types.MethodType(_attend, enc)

            def film_hook(mod, inp, out):
                g, b = out
                self.film.append([float((g.float() - 1).abs().mean()), float(b.float().abs().mean())])
            if net.film is not None:                             # Amendment 7 S1 (no FiLM)
                self.h.append(net.film.register_forward_hook(film_hook))
        else:
            for nm in ("c1", "c2", "c3", "c4", "c5", "c6"):
                self.h.append(getattr(net, nm).register_forward_hook(self._kim_hook(nm)))

    def _kim_hook(self, nm):
        def f(mod, inp, out):
            if self.brain_flat is None:
                return
            br = self.brain_mask
            a = ((out.float() > 0) & br[:, None]).flatten(2).any(-1).any(0)
            self.kim_active[nm] = a if nm not in self.kim_active else (self.kim_active[nm] | a)
        return f

    def set_brain(self, brain):
        self.brain_mask = brain.bool()
        self.brain_flat = brain.bool().reshape(-1)

    def off(self):
        self.brain_flat = None


# ----------------------------------------------------------------------------------------------------- eval
def decile_edges(cfg):
    p = OUT / "cbf_decile_edges.json"
    if p.exists():
        return json.loads(p.read_text())["edges"]
    vals = []
    for db in iter_patches("val", cfg):
        S = EVM.strata(db, PLD3)
        vals.append(db["cbf"][S["all"]].float().cpu().numpy())
    e = np.quantile(np.concatenate(vals), np.linspace(0.1, 0.9, 9)).tolist()
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(edges=e, source="val (seed 9001) base voxels, true CBF")))
    return e


def kira_specific(o, db, acc):
    base = EVM.strata(db, PLD3)["all"]
    att = db["att"]
    reg = torch.where(att <= min(PLD3), 0, torch.where(att >= max(PLD3) + ph.TAU, 2, 1))
    pi = o["pi"]
    if pi.shape[1] != 3:                                        # Amendment 7 S2 single-Gaussian head: no pi / router
        b = db["brain"]
        acc["att_sd_median"] = acc.get("att_sd_median", []) + [float(o["att_var"].sqrt()[b].median())]
        acc["lv_cbf_floor"] = acc.get("lv_cbf_floor", 0) + int(((o["logvar_cbf"] + 9.0) < 0.01)[b].sum())
        acc["lv_cbf_n"] = acc.get("lv_cbf_n", 0) + int(b.sum())
        return
    pred = pi.argmax(1)
    b1, b2 = ph.PHYS["att_bands"]
    bands = dict(A=att < b1, B=(att >= b1) & (att <= b2), C=att > b2)
    for bn, bm in bands.items():
        m = base & bm
        n = int(m.sum())
        a = acc.setdefault(f"band{bn}", dict(n=0, pi_sum=[0.0] * 3, max_gt_099=0))
        a["n"] += n
        if n:
            for c in range(3):
                a["pi_sum"][c] += float(pi[:, c][m].sum())
            a["max_gt_099"] += int((pi.amax(1)[m] > 0.99).sum())
    cm = acc.setdefault("router_confusion", [[0] * 3 for _ in range(3)])
    for t in range(3):
        for p_ in range(3):
            cm[t][p_] += int(((reg == t) & (pred == p_) & base).sum())
    b = db["brain"]
    lv = o["logvar"]
    acc["lv_att_floor"] = acc.get("lv_att_floor", 0) + int(((lv + 9.0) < 0.01).permute(1, 0, 2, 3, 4)[:, b].sum())
    acc["lv_att_n"] = acc.get("lv_att_n", 0) + 3 * int(b.sum())
    acc["lv_cbf_floor"] = acc.get("lv_cbf_floor", 0) + int(((o["logvar_cbf"] + 9.0) < 0.01)[b].sum())
    acc["lv_cbf_n"] = acc.get("lv_cbf_n", 0) + int(b.sum())


def run_set(M, name, cfg, dec_edges, rec=None, extra=None, gallery_rmse=None):
    tot, per_patch, sat, nonfinite, nb = {}, [], dict(zero_cbf=0, zero_att=0, att_lo=0, att_hi=0), 0, 0
    kacc = {}
    pv_var = {"pv_uniform": {}, "pv_shuffle": {}} if (extra == "pv" and M.kind.startswith("kira")) else None
    g = torch.Generator(device="cuda").manual_seed(9330 * 100_000)
    for p, db in enumerate(iter_patches(name, cfg)):
        x = es.model_inputs(db, PLD3)
        if rec is not None:
            rec.set_brain(db["brain"])
        o = M(x)
        if rec is not None:
            rec.off()
        S = groups(db, dec_edges)
        for gname, m in S.items():
            a = tot.setdefault(gname, np.zeros((2, MX.NSTAT)))
            for ti, tg in enumerate(("cbf", "att")):
                a[ti] += MX.suff(o[tg], db[tg], m)
        pp_ = [MX.suff(o[tg], db[tg], S["all"]) for tg in ("cbf", "att")]
        per_patch.append(dict(i=p, snr=float(db["snr"]), cbf_rmse=float(np.sqrt(pp_[0][3] / max(pp_[0][0], 1))),
                              att_rmse=float(np.sqrt(pp_[1][3] / max(pp_[1][0], 1))), n=float(pp_[0][0]),
                              cbf_sse=float(pp_[0][3]), att_sse=float(pp_[1][3])))
        b = db["brain"]
        nb += int(b.sum())
        nonfinite += int((~torch.isfinite(o["cbf"])).sum() + (~torch.isfinite(o["att"])).sum())
        if M.kind == "kim":
            sat["zero_cbf"] += int((o["out_cbf"][b] == 0).sum())
            sat["zero_att"] += int((o["out_att"][b] == 0).sum())
        else:
            sat["att_lo"] += int(((o["att"] - ATT_LO).abs() < 1e-3)[b].sum())
            sat["att_hi"] += int(((o["att"] - ATT_HI).abs() < 1e-3)[b].sum())
            if name == "val":
                kira_specific(o, db, kacc)
        if pv_var is not None:
            pvu = torch.full_like(x["pv"], 1.0 / 3.0)
            pvs = x["pv"].clone()
            bi = b[0].nonzero(as_tuple=True)
            perm = torch.randperm(bi[0].numel(), generator=g, device="cuda")
            for c in range(3):
                v = pvs[0, c][bi]
                pvs[0, c][bi] = v[perm]
            for key, pvx in (("pv_uniform", pvu), ("pv_shuffle", pvs)):
                o2 = M({**x, "pv": pvx})
                a = pv_var[key].setdefault("all", np.zeros((2, MX.NSTAT)))
                for ti, tg in enumerate(("cbf", "att")):
                    a[ti] += MX.suff(o2[tg], db[tg], S["all"])
    res = dict(groups={k: dict(cbf=metrics_of(v[0]), att=metrics_of(v[1])) for k, v in tot.items()},
               per_patch=per_patch, brain_voxels=nb, nonfinite=nonfinite,
               saturation={k: v / max(nb, 1) for k, v in sat.items()})
    if kacc and "router_confusion" not in kacc:                 # Amendment 7 S2 single-Gaussian head
        kacc["att_sd_median"] = float(np.median(kacc["att_sd_median"]))
        kacc["lv_cbf_floor_share"] = kacc.pop("lv_cbf_floor") / max(kacc.pop("lv_cbf_n"), 1)
        res["kira"] = kacc
    elif kacc:
        for bn in ("bandA", "bandB", "bandC"):
            a = kacc[bn]
            a["pi_mean"] = [s / max(a["n"], 1) for s in a.pop("pi_sum")]
            a["share_max_pi_gt_099"] = a.pop("max_gt_099") / max(a["n"], 1)
        cm = np.array(kacc["router_confusion"], float)
        kacc["router_acc_per_true_regime"] = [float(cm[t, t] / cm[t].sum()) if cm[t].sum() else None for t in range(3)]
        kacc["lv_att_floor_share"] = kacc.pop("lv_att_floor") / max(kacc.pop("lv_att_n"), 1)
        kacc["lv_cbf_floor_share"] = kacc.pop("lv_cbf_floor") / max(kacc.pop("lv_cbf_n"), 1)
        res["kira"] = kacc
    if pv_var is not None:
        res["pv_reliance"] = {k: dict(cbf=metrics_of(v["all"][0]), att=metrics_of(v["all"][1])) for k, v in pv_var.items()}
    return res


def rel_maxdiff(a, b, m):
    a, b = a[m], b[m]
    return float(((a - b).abs() / b.abs().clamp(min=1.0)).max()) if a.numel() else float("nan")


@torch.no_grad()
def invariance(M, cfg, n=8):
    r = dict(m0=[], perm=[], shift=[], flip=[])
    for p, db in enumerate(iter_patches("val", cfg)):
        if p >= n:
            break
        x = es.model_inputs(db, PLD3)
        o = M(x, amp=False)
        b = db["brain"]
        # 4.4a M0 x 10 (dM fixed)
        o2 = M(es.model_inputs({**db, "m0": db["m0"] * 10}, PLD3), amp=False)
        m = b & (o["cbf"] > 1.0)
        rr = (o2["cbf"][m] / o["cbf"][m] / 0.1 - 1).abs()
        r["m0"].append(dict(median_rel_err=float(rr.median()), p99_rel_err=float(torch.quantile(rr, 0.99)),
                            att_p99_abs=float(torch.quantile((o2["att"][b] - o["att"][b]).abs(), 0.99)),
                            cbf_ratio_median=float((o2["cbf"][m] / o["cbf"][m]).median())))
        # 4.4b PLD order (KIRA)
        if M.kind.startswith("kira"):
            worst = 0.0
            for perm in itertools.permutations(range(3)):
                if perm == (0, 1, 2):
                    continue
                pi_ = list(perm)
                xp = dict(x)
                for k in ("ybar", "sig", "w"):
                    xp[k] = x[k][:, pi_]
                xp["plds"] = x["plds"][:, pi_]
                op = M(xp, amp=False)
                worst = max(worst, rel_maxdiff(op["cbf"], o["cbf"], b), rel_maxdiff(op["att"], o["att"], b))
            r["perm"].append(worst)
        # 4.4d shift by 4 voxels in y and x (roll), compare >= 10 voxels from every border and from the roll seam
        sp = ("ybar", "sig", "w", "m0rel", "pv", "brain")
        xs = dict(x)
        for k in sp:
            xs[k] = torch.roll(x[k], shifts=(4, 4), dims=(-2, -1))
        os_ = M(xs, amp=False)
        Y, X = b.shape[-2:]
        win = torch.zeros_like(b)
        win[..., 14:Y - 10, 14:X - 10] = True
        rb = torch.roll(b, (4, 4), (-2, -1)) & win
        r["shift"].append(max(rel_maxdiff(os_[t], torch.roll(o[t], (4, 4), (-2, -1)), rb) for t in ("cbf", "att")))
        # left-right flip
        xf = dict(x)
        for k in sp:
            xf[k] = torch.flip(x[k], dims=(-1,))
        of = M(xf, amp=False)
        wf = torch.zeros_like(b)
        wf[..., :, 10:X - 10] = True
        fb = torch.flip(b, (-1,)) & wf
        base = EVM.strata(db, PLD3)["all"]
        fbase = torch.flip(base, (-1,))
        rm = {t: float(torch.sqrt(((torch.flip(of[t], (-1,)) - db[t]) ** 2)[base].mean())) for t in ("cbf", "att")}
        r0 = {t: float(torch.sqrt(((o[t] - db[t]) ** 2)[base].mean())) for t in ("cbf", "att")}
        r["flip"].append(dict(maxrel=max(rel_maxdiff(of[t], torch.flip(o[t], (-1,)), fb) for t in ("cbf", "att")),
                              rmse_flipped=rm, rmse_normal=r0, _unused=int(fbase.sum() > 0)))
    out = dict(m0=dict(median_rel_err=float(np.median([d["median_rel_err"] for d in r["m0"]])),
                       p99_rel_err=float(np.max([d["p99_rel_err"] for d in r["m0"]])),
                       att_p99_abs=float(np.max([d["att_p99_abs"] for d in r["m0"]])),
                       cbf_ratio_median=float(np.median([d["cbf_ratio_median"] for d in r["m0"]]))),
               shift_maxrel=float(np.max(r["shift"])),
               flip_maxrel=float(np.max([d["maxrel"] for d in r["flip"]])),
               flip_rmse=dict(cbf_flipped=float(np.mean([d["rmse_flipped"]["cbf"] for d in r["flip"]])),
                              cbf_normal=float(np.mean([d["rmse_normal"]["cbf"] for d in r["flip"]])),
                              att_flipped=float(np.mean([d["rmse_flipped"]["att"] for d in r["flip"]])),
                              att_normal=float(np.mean([d["rmse_normal"]["att"] for d in r["flip"]]))),
               n_patches=n)
    if r["perm"]:
        out["perm_maxrel"] = float(np.max(r["perm"]))
    return out


def probe_batch(cbf, att, pv=(1.0, 0.0, 0.0), shape=(6, 32, 32), m0=0.86 * 1000.0):
    """Noise-free uniform single-tissue patches, one per (cbf, att) pair, eval-set dict format."""
    B = len(cbf)
    Z, Y, X = shape
    dev = "cuda"
    full = lambda v: torch.tensor(v, device=dev, dtype=torch.float32).reshape(B, 1, 1, 1).expand(B, Z, Y, X).contiguous()  # noqa: E731
    pvt = torch.tensor(pv, device=dev).reshape(1, 3, 1, 1, 1).expand(B, 3, Z, Y, X).contiguous()
    d = dict(pv=pvt, cbf_gm=full(cbf), cbf_wm=full(cbf), att_gm=full(att), att_wm=full(att), abv=torch.zeros(B, Z, Y, X, device=dev),
             disp_k=torch.ones(B, device=dev), disp_theta=torch.full((B,), 0.1, device=dev), att_a_frac=torch.full((B,), 0.6, device=dev),
             robust=torch.zeros(B, dtype=torch.bool, device=dev), m0=torch.full((B, Z, Y, X), m0, device=dev),
             brain=torch.ones(B, Z, Y, X, dtype=torch.bool, device=dev), n_avg=torch.full((B,), 4.0, device=dev),
             plds6=torch.tensor(ph.PHYS["pld6"], device=dev))
    d["cbf"] = (pvt[:, 0] + pvt[:, 1]) * full(cbf)
    d["att"] = full(att)
    y = es.dense_clean(d, ph.PHYS["pld6"])
    d["ybar"], d["sig"] = y, torch.zeros_like(y)
    return SE.floored(d, 3)


@torch.no_grad()
def physics_probes(M):
    c = lambda o: o[..., 2:4, 12:20, 12:20].reshape(o.shape[0], -1).median(1).values  # noqa: E731
    cb = list(range(10, 121, 5))
    o = M(es.model_inputs(probe_batch(cb, [1.2] * len(cb)), PLD3), amp=False)
    pc = c(o["cbf"]).tolist()
    at = [round(0.5 + 0.1 * i, 2) for i in range(31)]
    o2 = M(es.model_inputs(probe_batch([60.0] * len(at), at), PLD3), amp=False)
    pa, pac = c(o2["att"]).tolist(), c(o2["cbf"]).tolist()
    rec = [dict(att=a, cbf_rel_err=pac[i] / 60.0 - 1, att_pred=pa[i]) for i, a in enumerate(at) if 0.8 - 1e-9 <= a <= 2.0 + 1e-9 and
           abs(round(a * 10) % 2) == 0]
    mono = all(pc[i + 1] > pc[i] for i in range(len(pc) - 1))
    return dict(cbf_sweep=dict(true=cb, pred=pc, strictly_increasing=mono),
                att_sweep=dict(true=at, pred_att=pa, pred_cbf=pac),
                physics_recovery=dict(points=rec, max_abs_rel_err=float(max(abs(r["cbf_rel_err"]) for r in rec))))


@torch.no_grad()
def no_signal(M, snr=10.0, n=8):
    """Pure-noise CSF patches: dM = 0 + noise (4 averages, sigma of one PWI = GM reference signal / SNR), pv_CSF = 1."""
    ref = probe_batch([60.0], [1.2])
    i1525 = ph.PHYS["pld6"].index(1.525)
    s_ref = float(ref["ybar"][0, i1525].mean())          # GM CBF 60, ATT 1.2 s, M0_GM -> clean dM at PLD 1.525 s
    sigma1 = s_ref / snr
    shape = (6, 32, 32)
    d = probe_batch([0.0] * n, [1.2] * n, pv=(0.0, 0.0, 1.0), m0=1.0 * 1000.0)
    ys = []
    for i in range(n):
        g = torch.Generator(device="cuda").manual_seed(9320 * 100_000 + i)
        ys.append(torch.randn((4, 6) + shape, generator=g, device="cuda") * sigma1)
    ya = torch.stack(ys)                                    # [n, 4, 6, Z, Y, X]
    d["ybar"], d["sig"] = ya.mean(1), ya.std(1) / 2.0
    o = M(es.model_inputs(d, PLD3), amp=False)
    cb, at = o["cbf"].flatten(), o["att"].flatten()
    out = dict(snr=snr, sigma1_over_s_ref=1 / snr, cbf_median=float(cb.median()), cbf_p90=float(torch.quantile(cb, 0.9)),
               cbf_p10=float(torch.quantile(cb, 0.1)), att_median=float(at.median()),
               att_iqr=[float(torch.quantile(at, 0.25)), float(torch.quantile(at, 0.75))])
    if "flag" in o:
        out["flag_median"] = float(o["flag"].flatten().median())
    return out


def loss_mask_report(M):
    """What the training loss covers: mask, CSF voxels and their CBF target, from one training batch (seed 9301)."""
    cfg = M.cfg
    sim = ks.KiraSim(cfg, shape=tuple(cfg["train"]["patch"]))
    b = sim.sample(8, PLD3, T.sample_opts("B", cfg), seed=9301 * 100_000)
    br = b["brain"]
    csf = br & (b["pv"][:, 2] > 0.7)
    bg = ~br
    r = dict(mask="brain (losses._bmean)" if M.kind.startswith("kira") else "brain & true ATT < 3.025 s (kim_hcnn.loss)",
             brain_voxels=int(br.sum()), csf_dominant_in_mask=int(csf.sum()), csf_share_of_mask=float(csf.sum() / br.sum()),
             csf_target_cbf_median=float(b["cbf"][csf].median()) if csf.any() else None,
             background_in_mask=0, background_voxels=int(bg.sum()),
             regime_counts=[int(((b["regime"] == k) & br).sum()) for k in range(3)])
    if M.kind == "kim":
        lim = br & (b["att"] < 3.025)
        r["csf_dominant_in_mask"] = int((lim & (b["pv"][:, 2] > 0.7)).sum())
    return r


def gallery(M, cfg, per_patch, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc = sorted(per_patch, key=lambda r: -(r["cbf_rmse"] / 60 + r["att_rmse"] / 1.5))[:10]
    want = {r["i"]: r for r in sc}
    rows = []
    for p, db in enumerate(iter_patches("val", cfg)):
        if p in want:
            o = M(es.model_inputs(db, PLD3))
            z = 12
            b = db["brain"][0, z].cpu().numpy()
            mk = lambda a: np.where(b, a[0, z].cpu().numpy(), np.nan)  # noqa: E731
            rows.append((p, want[p], [mk(db["cbf"]), mk(o["cbf"]), mk(o["cbf"] - db["cbf"]), mk(db["att"]), mk(o["att"]),
                                      mk(o["att"] - db["att"])]))
    rows.sort(key=lambda r: -(r[1]["cbf_rmse"] / 60 + r[1]["att_rmse"] / 1.5))
    fig, ax = plt.subplots(len(rows), 6, figsize=(13, 2.1 * len(rows)))
    titles = ["true CBF", "pred CBF", "CBF error", "true ATT", "pred ATT", "ATT error"]
    lims = [(0, 100, "jet"), (0, 100, "jet"), (-30, 30, "RdBu_r"), (0.5, 3.0, "jet"), (0.5, 3.0, "jet"), (-1, 1, "RdBu_r")]
    for r, (p, info, ims) in enumerate(rows):
        for c in range(6):
            a = ax[r, c]
            im = a.imshow(ims[c], vmin=lims[c][0], vmax=lims[c][1], cmap=lims[c][2])
            a.set_xticks([]), a.set_yticks([])
            if r == 0:
                a.set_title(titles[c], fontsize=9)
            if c == 0:
                a.set_ylabel(f"val #{p}\nSNR {info['snr']:.1f}\nCBF {info['cbf_rmse']:.1f} / ATT {info['att_rmse']:.2f}", fontsize=7)
            if r == len(rows) - 1:
                fig.colorbar(im, ax=a, orientation="horizontal", fraction=0.05, pad=0.05)
    fig.suptitle(f"{M.run}: worst 10 val patches by (CBF RMSE/60 + ATT RMSE/1.5)/2, slice 12", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def evaluate_run(run, c1b=False):
    diskguard.check(f"health {run}")
    torch.backends.cudnn.benchmark = True
    cfg = config.load()
    dec = decile_edges(cfg)
    M = Model(run, sigfloor=SF.SNR_MAX if c1b else None)
    tag = "__c1b" if c1b else ""
    t0 = time.time()
    rec = Recorder(M)
    res = dict(run=run, variant="C1b sigma floor (SNR 30)" if c1b else "default", family=family(run), kind=M.kind, params=M.params, best_ckpt_sha256=common.sha256_file(CK / run / "best.pt"))
    res["val"] = run_set(M, "val", cfg, dec, rec=rec, extra="pv")
    if M.kind.startswith("kira"):
        e = rec.ent.cpu().numpy() if rec.ent is not None else None
        res["val"]["kira"]["attention_entropy_per_head"] = (e[0] / e[1]).tolist() if e is not None else None
        f = np.array(rec.film)
        res["val"]["kira"]["film"] = (dict(mean_abs_gamma_minus_1=float(f[:, 0].mean()), mean_abs_beta=float(f[:, 1].mean()))
                                      if len(f) else None)
    else:
        res["val"]["kim_dead_units"] = {k: float(1 - v.float().mean()) for k, v in rec.kim_active.items()}
    for h in rec.h:
        h.remove()
    rec.brain_flat = None
    for nm in ("val_shift", "val_ood"):
        res[nm] = run_set(M, nm, cfg, dec)
    res["val_snr"] = {}
    for nm, _ in SNR_PROBE:
        r = run_set(M, f"val_snr/{nm}", cfg, None)
        res["val_snr"][nm] = dict(groups={k: r["groups"][k] for k in ("all", "gm", "wm", "bandA", "bandB", "bandC")},
                                  saturation=r["saturation"], nonfinite=r["nonfinite"])
    res["invariance"] = invariance(M, cfg)
    res["physics"] = physics_probes(M)
    res["no_signal"] = {str(s): no_signal(M, s) for s in (3.0, 10.0, 30.0)}
    res["loss_mask"] = loss_mask_report(M)
    figs = OUT / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    if not c1b and run in ("lite2d_nb_3", "lite2d_3", "kim_paper3_scaled_s1", "kim_paper3_s1", "lite2d_3_e20"):
        gallery(M, cfg, res["val"]["per_patch"], figs / f"gallery_{run}.png")
    res["eval_time_s"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run}{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    v = res["val"]["groups"]["all"]
    print(f"{run}: val CBF RMSE {v['cbf']['rmse']:.3f} ATT {v['att']['rmse']:.4f} ({res['eval_time_s']:.0f} s)", flush=True)


def capacity(run, steps=500):
    """4.1b: fresh init (torch seed 1234) of <run>'s architecture, one fixed batch of 8 training slabs (seed 9301), 500 steps of
    the model's own loss and optimiser (constant LR, fp32, clip 1.0). L_ref = loss of the trained weights on the same batch."""
    M = Model(run)
    cfg = json.loads(json.dumps(M.cfg))
    cfg["train"]["amp"] = False
    t = cfg["train"]
    sim = ks.KiraSim(cfg, shape=tuple(t["patch"]))
    batch = sim.sample(8, PLD3, T.sample_opts("B", cfg), seed=9301 * 100_000)
    x = pp.model_inputs(batch)
    M.net.train()
    with torch.no_grad():
        l_ref = float(T.forward_loss(M.net, batch, x, cfg, "B")[0])
    torch.manual_seed(1234)
    net = (TK.build_model(cfg) if M.kind == "kim" else
           (NB.KiraLite2DNB(cfg) if M.kind == "kira_nb" else LK.KiraLite2D(cfg))).cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    hist = []
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = T.forward_loss(net, batch, x, cfg, "B")[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
        opt.step()
        hist.append(float(loss))
    l0, l_end = hist[0], hist[-1]
    if l0 > 0 and min(hist) >= 0:
        crit, ok = l_end / l0, l_end <= 0.1 * l0
        rule = "L500 <= 0.1 L0"
    else:
        crit = (l0 - l_end) / (l0 - l_ref) if l0 != l_ref else float("nan")
        ok = crit >= 0.9
        rule = "(L0 - L500) / (L0 - L_ref) >= 0.9"
    r = dict(run=run, kind=M.kind, steps=steps, L0=l0, L_end=l_end, L_min=min(hist), L_ref_trained=l_ref, rule=rule,
             criterion=float(crit), passed=bool(ok), history=hist[::10] + [hist[-1]])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"capacity_{run}.json").write_text(json.dumps(r, indent=1))
    print(f"capacity {run}: L0 {l0:.4f} -> L500 {l_end:.4f} (ref {l_ref:.4f}); {rule}: {crit:.3f} -> {'PASS' if ok else 'FAIL'}", flush=True)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "make_val_snr":
        make_val_snr()
    elif cmd == "eval":
        c1b = "--c1b" in args
        for r in [a for a in args if not a.startswith("--")]:
            evaluate_run(r, c1b)
    elif cmd == "capacity":
        for r in args:
            capacity(r)
