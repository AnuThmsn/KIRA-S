"""KIRA simulator (brief v2, 4c-4h): GPU, on-the-fly patches; nothing is written to disk.

`KiraSim.sample(...)` returns a dict of GPU tensors for a batch of patches.
Signals are in scanner units (M0 scale); preprocessing (preprocess.py) normalises by brain-median M0.
Lesion bit flags: 1 stenosis, 2 infarct, 4 hyperperfusion, 8 independent voxels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

import phantoms as pt
import preprocess as pp
import physics as ph
import vessel_tree as vt
from envguard import KIRA_ROOT

LESION_BITS = {"stenosis": 1, "infarct": 2, "hyper": 4, "independent": 8}


@dataclass
class SampleOpts:
    """Per-call options. None means "draw from the config prior"."""
    lesions: bool = True
    robust_share: float | None = None      # default: cfg robust.share
    snr: tuple[float, float] | float | None = None
    n_avg: int | tuple[int, int] | None = None
    hard_share: float = 0.0                # share of patches drawn as curriculum hard cases
    disp_theta: tuple[float, float] | None = None   # override (test_shift)
    abv: tuple[float, float] | None = None
    att_mode: str = "tree"                 # "tree" or "smooth" (ablation: random smooth ATT fields)
    shortcut_noise: bool = False           # N > 4: draw per-PLD mean and sigma_hat directly (training)
    keep_averages: bool = False            # also return y_avg (only possible when no shortcut is used)
    extra: dict = field(default_factory=dict)


class KiraSim:
    def __init__(self, cfg: dict, device: str = "cuda", bank: vt.TreeBank | None = None,
                 shape: tuple[int, int, int] | None = None):
        self.cfg, self.s, self.device = cfg, cfg["sim"], device
        self.shape = tuple(shape) if shape is not None else tuple(self.s["patch"])
        if bank is None:
            path = KIRA_ROOT / self.s["tree"]["bank_dir"] / "bank.pt"
            bank = vt.TreeBank(path, device) if path.exists() else None
        self.bank = bank
        self.voxel_cm = self.s["voxel_mm"] / 10.0

    # ------------------------------------------------------------ structure of one patch
    def _att_field(self, g: torch.Generator, pv: Tensor, brain: Tensor, hard: bool, mode: str) -> tuple[Tensor, Tensor]:
        """Healthy GM ATT field rescaled into a random range, and the territory map."""
        tc, pr = self.s["tree"], self.s["prior"]
        if mode == "tree":
            if self.bank is not None:
                tn, inl = self.bank.sample(g, self.shape, tc)
            else:
                t = vt.grow_tree(self.shape, tc, g, self.device)
                tn, inl = vt.rasterise(t, self.shape)
            v0 = pt.urand(g, *tc["v0_cm_s"], self.device)
            delays = torch.tensor([pt.urand(g, *tc["inlet_delay"], self.device) for _ in range(tc["n_inlets"])],
                                  device=self.device)
            raw = delays[inl.clamp(max=tc["n_inlets"] - 1)] + tn * self.voxel_cm / v0
        else:   # ablation: random smooth field, territories from a coarse Voronoi split
            raw = pt.gaussian_field(self.shape, pt.urand(g, 8.0, 20.0, self.device), g, self.device)
            inl = (pt.gaussian_field(self.shape, 30.0, g, self.device) * 1.5).round().clamp(-1, 1).long() + 1
        raw = vt.gaussian_smooth3d(raw, tc["smooth_sigma"])
        gm_vox = brain & (pv[0] >= 0.5)
        ref = raw[gm_vox] if gm_vox.sum() > 50 else raw[brain] if brain.sum() > 50 else raw.flatten()
        q_lo, q_hi = torch.quantile(ref, torch.tensor([0.01, 0.99], device=self.device))
        src = self.s["hard"] if hard else pr
        lo = pt.urand(g, *src["gm_att_lo"], self.device)
        hi = max(pt.urand(g, *src["gm_att_hi"], self.device), lo + 0.3)
        hi = min(hi, 2.5)
        att = lo + (raw - q_lo) / (q_hi - q_lo).clamp(min=1e-6) * (hi - lo)
        return att.clamp(0.5, 2.5), inl

    def _patch(self, g: torch.Generator, opts: SampleOpts, hard_kind: str | None) -> dict:
        s, pr, dev = self.s, self.s["prior"], self.device
        pv, brain = pt.tissue_maps(self.shape, s["tissue"], g, dev, s["fine_factor"])
        att_gm, terr = self._att_field(g, pv, brain, hard_kind == "att", opts.att_mode)
        att_wm = att_gm + pt.urand(g, *pr["wm_extra"], dev)
        corr = pt.urand(g, *pr["cbf_tex_corr_mm"], dev) / s["voxel_mm"]
        tex = 1.0 + pr["cbf_tex_amp"] * (pt.gaussian_field(self.shape, corr, g, dev) / 2).clamp(-1, 1)
        cbf_gm = pt.urand(g, *pr["cbf_gm"], dev) * tex
        cbf_wm = pt.urand(g, *pr["cbf_wm"], dev) * tex
        lesion = torch.zeros(self.shape, dtype=torch.uint8, device=dev)
        if opts.lesions:
            att_gm, att_wm, cbf_gm, cbf_wm, lesion = self._lesions(g, brain, terr, att_gm, att_wm, cbf_gm, cbf_wm,
                                                                   force_stenosis=hard_kind == "stenosis")
        att_gm, att_wm = att_gm.clamp(*pr["att_clip"]), att_wm.clamp(*pr["att_clip"])
        cbf_gm, cbf_wm = cbf_gm.clamp(*pr["cbf_clip"]), cbf_wm.clamp(*pr["cbf_clip"])
        return dict(pv=pv, brain=brain, terr=terr, att_gm=att_gm, att_wm=att_wm, cbf_gm=cbf_gm, cbf_wm=cbf_wm,
                    lesion=lesion)

    def _lesions(self, g, brain, terr, att_gm, att_wm, cbf_gm, cbf_wm, force_stenosis=False):
        L, dev = self.s["lesions"], self.device
        lesion = torch.zeros(self.shape, dtype=torch.uint8, device=dev)
        rnd = lambda: float(torch.rand(1, generator=g, device=dev))  # noqa: E731
        if force_stenosis or rnd() < L["stenosis"]["share"]:
            ids = torch.unique(terr[brain]) if brain.any() else torch.unique(terr)
            t = ids[int(torch.randint(0, ids.numel(), (1,), generator=g, device=dev))]
            m = (terr == t) & brain
            add = pt.urand(g, *L["stenosis"]["att_add"], dev)
            mul = pt.urand(g, *L["stenosis"]["cbf_mul"], dev)
            att_gm, att_wm = torch.where(m, att_gm + add, att_gm), torch.where(m, att_wm + add, att_wm)
            cbf_gm, cbf_wm = torch.where(m, cbf_gm * mul, cbf_gm), torch.where(m, cbf_wm * mul, cbf_wm)
            lesion |= m.to(torch.uint8) * LESION_BITS["stenosis"]
        for name in ("infarct", "hyper"):
            c = L[name]
            if rnd() < c["share"]:
                n = int(torch.randint(c["n"][0], c["n"][1] + 1, (1,), generator=g, device=dev))
                m = pt.blob_mask(self.shape, brain, n, tuple(c["radius"]), g, dev)
                mul = pt.urand(g, *c["cbf_mul"], dev)
                cbf_gm, cbf_wm = torch.where(m, cbf_gm * mul, cbf_gm), torch.where(m, cbf_wm * mul, cbf_wm)
                lesion |= m.to(torch.uint8) * LESION_BITS[name]
        if rnd() < L["independent"]["share"]:
            pr = self.s["prior"]
            m = brain & (torch.rand(self.shape, generator=g, device=dev) < L["independent"]["voxel_share"])
            cbf = pr["cbf_clip"][0] + (pr["cbf_clip"][1] - pr["cbf_clip"][0]) * torch.rand(self.shape, generator=g, device=dev)
            att = pr["att_clip"][0] + (pr["att_clip"][1] - pr["att_clip"][0]) * torch.rand(self.shape, generator=g, device=dev)
            cbf_gm, cbf_wm = torch.where(m, cbf, cbf_gm), torch.where(m, cbf, cbf_wm)
            att_gm, att_wm = torch.where(m, att, att_gm), torch.where(m, att, att_wm)
            lesion |= m.to(torch.uint8) * LESION_BITS["independent"]
        return att_gm, att_wm, cbf_gm, cbf_wm, lesion

    # ------------------------------------------------------------ batch
    def sample(self, B: int, plds: list[float], opts: SampleOpts | None = None, seed: int | None = None,
               seeds: list[int] | None = None) -> dict:
        """Generate B patches acquired at `plds`. Each patch uses its own generator (seed, or seeds[i])."""
        opts = opts or SampleOpts()
        dev, s = self.device, self.s
        if seeds is None:
            base = seed if seed is not None else int(torch.randint(0, 2**62, (1,)).item())
            seeds = [base + i for i in range(B)]
        patches, meta = [], []
        for sd in seeds:
            g = torch.Generator(device=dev).manual_seed(int(sd))
            hard_kind = None
            if opts.hard_share > 0 and float(torch.rand(1, generator=g, device=dev)) < opts.hard_share:
                hard_kind = ("snr", "att", "stenosis")[int(torch.randint(0, 3, (1,), generator=g, device=dev))]
            p = self._patch(g, opts, hard_kind)
            p.update(self._acq_params(g, opts, hard_kind))
            p["g"] = g
            patches.append(p)
            meta.append(hard_kind)
        self._shortcut, self._keep = opts.shortcut_noise, opts.keep_averages
        out = self._signals(patches, plds)
        out["hard_kind"] = meta
        out["seeds"] = torch.tensor(seeds)
        return out

    def _acq_params(self, g: torch.Generator, opts: SampleOpts, hard_kind: str | None) -> dict:
        n, r, dev = self.s["noise"], self.s["robust"], self.device
        if hard_kind == "snr":
            lo, hi = self.s["hard"]["snr"]
            snr = math.exp(pt.urand(g, math.log(lo), math.log(hi), dev))
        elif isinstance(opts.snr, (int, float)):
            snr = float(opts.snr)
        else:
            lo, hi = opts.snr if opts.snr is not None else n["snr"]
            snr = math.exp(pt.urand(g, math.log(lo), math.log(hi), dev))
        if isinstance(opts.n_avg, int):
            n_avg = opts.n_avg
        else:
            lo, hi = opts.n_avg if opts.n_avg is not None else n["n_avg"]
            n_avg = int(torch.randint(lo, hi + 1, (1,), generator=g, device=dev))
        share = r["share"] if opts.robust_share is None else opts.robust_share
        robust = float(torch.rand(1, generator=g, device=dev)) < share
        th = opts.disp_theta or r["disp_theta"]
        ab = opts.abv or r["abv"]
        return dict(snr=snr, n_avg=n_avg, robust=robust, bs=pt.urand(g, *n["bs"], dev),
                    gain_a=pt.urand(g, *n["gain_a"], dev), m0_scale=pt.urand(g, *n["m0_scale"], dev),
                    disp_k=pt.urand(g, *r["disp_k"], dev), disp_theta=pt.urand(g, *th, dev),
                    abv_max=pt.urand(g, *ab, dev), att_a_frac=pt.urand(g, *r["att_a_frac"], dev))

    def _signals(self, patches: list[dict], plds: list[float]) -> dict:
        dev, s, n = self.device, self.s, self.s["noise"]
        B, (Z, Y, X) = len(patches), self.shape
        V = Z * Y * X
        st = lambda k: torch.stack([p[k] for p in patches])  # noqa: E731
        pv, brain = st("pv"), st("brain")
        pgm, pwm = pv[:, 0].reshape(B, V, 1), pv[:, 1].reshape(B, V, 1)
        cg, cw = st("cbf_gm").reshape(B, V, 1), st("cbf_wm").reshape(B, V, 1)
        ag, aw = st("att_gm").reshape(B, V, 1), st("att_wm").reshape(B, V, 1)
        fg, fw = pgm * cg, pwm * cw
        cbf = (fg + fw).reshape(B, Z, Y, X)
        att = torch.where(fg + fw > 1e-6, (fg * ag + fw * aw) / (fg + fw).clamp(min=1e-6),
                          (pgm * ag + pwm * aw) / (pgm + pwm).clamp(min=1e-6))
        att = torch.where((pgm + pwm) > 1e-6, att, ag).reshape(B, Z, Y, X)
        # robustness extras (per patch)
        robust = torch.tensor([p["robust"] for p in patches], device=dev).reshape(B, 1, 1)
        k = torch.tensor([p["disp_k"] for p in patches], device=dev).reshape(B, 1, 1)
        theta = torch.tensor([p["disp_theta"] for p in patches], device=dev).reshape(B, 1, 1)
        abv = torch.stack([p["abv_max"] * (pt.gaussian_field(self.shape, 6.0, p["g"], dev) / 2.5 + 0.5).clamp(0, 1) ** 2
                           for p in patches]).reshape(B, V, 1)
        frac = torch.tensor([p["att_a_frac"] for p in patches], device=dev).reshape(B, 1, 1)
        par = dict(pgm=pgm, pwm=pwm, cbf_gm=cg, cbf_wm=cw, att_gm=ag, att_wm=aw, k=k, theta=theta,
                   abv=abv * brain.reshape(B, V, 1), att_a=frac * att.reshape(B, V, 1))
        m0 = torch.stack([p["m0_scale"] * (p["pv"][0] * n["m0_gm"] + p["pv"][1] * n["m0_wm"] + p["pv"][2] * n["m0_csf"]
                                           + (1 - p["pv"].sum(0)) * s["tissue"]["background_m0"]) for p in patches])
        w = torch.tensor(plds, device=dev).reshape(1, 1, -1)
        dm = ph.full_signal(par, w, robust) * m0.reshape(B, V, 1)                # [B, V, K]
        wd = torch.tensor(ph.PHYS["dense_plds"], device=dev).reshape(1, 1, -1)
        dense = ph.full_signal(par, wd, robust) * m0.reshape(B, V, 1)
        wref = torch.tensor([ph.PHYS["snr_ref_pld"]], device=dev).reshape(1, 1, 1)
        ref = (ph.full_signal(par, wref, robust) * m0.reshape(B, V, 1))[..., 0]
        # noise
        gmv = ((pv[:, 0] >= 0.5) & brain).reshape(B, V)
        ref_gm = torch.stack([ref[b][gmv[b]].mean() if gmv[b].any() else ref[b][brain[b].reshape(V)].mean().nan_to_num(1e-3)
                              for b in range(B)]).clamp(min=1e-9)
        snr = torch.tensor([p["snr"] for p in patches], device=dev)
        sig_pwi = ref_gm / snr                                       # sigma of one PWI at the centre
        zz, yy, xx = torch.meshgrid(*[torch.linspace(-1, 1, q, device=dev) for q in (Z, Y, X)], indexing="ij")
        d2 = ((zz ** 2 + yy ** 2 + xx ** 2) / 3.0).reshape(1, V)
        gain_a = torch.tensor([p["gain_a"] for p in patches], device=dev).reshape(B, 1)
        sig_n = (sig_pwi.reshape(B, 1) / math.sqrt(2.0)) * (1 + gain_a * d2)   # per-channel SD of each image
        n_avg = torch.tensor([p["n_avg"] for p in patches], device=dev)
        bs = torch.tensor([p["bs"] for p in patches], device=dev).reshape(B, 1)
        K = len(plds)
        ybar_l, sig_l, yavg_l = [], [], []
        for bi, p in enumerate(patches):
            n_i, g = int(p["n_avg"]), p["g"]
            sn = sig_n[bi][None, None]                                      # [1, 1, V]
            if self._shortcut and n_i > 4:
                # per-PLD mean and sigma_hat drawn directly (high-SNR Gaussian limit of |C+n1| - |L+n2|):
                # mean ~ N(dM, 2 sn^2 / N); sigma_hat^2 = (2 sn^2 / N) chi2_{N-1}/(N-1) (Wilson-Hilferty)
                sp = math.sqrt(2.0) * sn[0] / math.sqrt(n_i)                 # [1, V]
                z1 = torch.randn((K, V), generator=g, device=dev)
                z2 = torch.randn((K, V), generator=g, device=dev)
                nu = n_i - 1
                chi = (1 - 2 / (9 * nu) + z2 * math.sqrt(2 / (9 * nu))).clamp(min=0) ** 3
                ybar_l.append(dm[bi].t() + sp * z1)
                sig_l.append(sp * chi.sqrt())
            else:
                ctrl = (m0.reshape(B, V)[bi] * (1 - bs[bi]))[None, None, :]     # [1, 1, V]
                lab = ctrl - dm[bi].t()[:, None, :]                             # [K, 1, V]
                nz = torch.randn((4, K, n_i, V), generator=g, device=dev)
                c_mag = torch.sqrt((ctrl + sn * nz[0]) ** 2 + (sn * nz[1]) ** 2)
                l_mag = torch.sqrt((lab + sn * nz[2]) ** 2 + (sn * nz[3]) ** 2)
                ya = c_mag - l_mag                                              # [K, N, V]
                yb, sg = pp.summarise(ya.reshape(1, K, n_i, Z, Y, X), n_i)
                ybar_l.append(yb.reshape(K, V))
                sig_l.append(sg.reshape(K, V))
                if self._keep:
                    yavg_l.append(ya.reshape(K, n_i, Z, Y, X))
                del nz, c_mag, l_mag
        ybar = torch.stack(ybar_l).reshape(B, K, Z, Y, X)
        sig = torch.stack(sig_l).reshape(B, K, Z, Y, X)
        # regimes and masks
        w1, wK = min(plds), max(plds)
        regime = torch.ones_like(att, dtype=torch.long)
        regime = torch.where(att <= w1, 0, regime)
        regime = torch.where(att >= wK + ph.TAU, 2, regime)
        b1, b2 = ph.PHYS["att_bands"]
        band = torch.where(att < b1, 0, torch.where(att <= b2, 1, 2))
        edge = torch.stack([pt.edge_mask(brain[b]) for b in range(B)])
        outer = torch.zeros_like(brain)
        q = max(1, round(0.125 * Z))
        outer[:, :q] = True
        outer[:, Z - q:] = True
        shp = (B, Z, Y, X)
        extra = {}
        if self._keep and len(yavg_l) == B:
            Nmax = max(int(v.shape[1]) for v in yavg_l)
            extra["y_avg"] = torch.stack([torch.nn.functional.pad(v, (0, 0, 0, 0, 0, 0, 0, Nmax - v.shape[1]))
                                          for v in yavg_l])
        return dict(
            **extra, ybar=ybar, sig=sig, n_avg=n_avg, plds=torch.tensor(plds, device=dev), m0=m0, pv=pv, brain=brain,
            cbf=cbf, att=att, y_clean_dense=dense.permute(0, 2, 1).reshape(B, -1, Z, Y, X),
            y_clean=dm.permute(0, 2, 1).reshape(B, K, Z, Y, X),
            sigma_n=sig_n.reshape(shp), sigma_pwi1=(sig_n * math.sqrt(2.0)).reshape(shp), snr=snr,
            regime=regime, band=band, edge=edge & brain, interior=brain & ~edge, outer=outer & brain,
            gm=(pv[:, 0] >= 0.5) & brain, wm=(pv[:, 1] >= 0.5) & brain, lesion=st("lesion"), terr=st("terr"),
            robust=robust.reshape(B), cbf_gm=cg.reshape(shp), cbf_wm=cw.reshape(shp), att_gm=ag.reshape(shp),
            att_wm=aw.reshape(shp), abv=par["abv"].reshape(shp), disp_k=k.reshape(B), disp_theta=theta.reshape(B),
            att_a_frac=frac.reshape(B),
        )


def subset_acq(batch: dict, plds_sub: list[float]) -> dict:
    """Slice a paired acquisition to a PLD subset (shared PLDs keep the same noise draws)."""
    full = [round(float(p), 6) for p in batch["plds"].tolist()]
    idx = [full.index(round(p, 6)) for p in plds_sub]
    out = dict(batch)
    for k in ("y_avg", "ybar", "sig"):
        if k in batch:
            out[k] = batch[k][:, idx]
    out["y_clean"] = batch["y_clean"][:, idx]
    out["plds"] = batch["plds"][idx]
    w1, wK = min(plds_sub), max(plds_sub)
    att = batch["att"]
    regime = torch.ones_like(att, dtype=torch.long)
    regime = torch.where(att <= w1, 0, regime)
    out["regime"] = torch.where(att >= wK + ph.TAU, 2, regime)
    return out
