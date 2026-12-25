"""Final (never-seen) test sets and validation-sized shift/OOD copies for the publication-grade comparison (PREREG.md 3.3, 4.2).

Same generator, storage format and per-patch seeding as code/eval_sets.py (seed * 100,000 + i, PLD6 acquisition, N averages,
float16 chunks of 10 patches, manifest with SHA-256), written to <KIRA_ROOT>/data/final/<set>/. Refuses to overwrite.

  final_main   300 patches, seed 9101: eval_sets.options("test_main") (robust 0, SNR 3/5/10/15/20/30 cycled -> 50 each, N 4)
  final_snr    30 phantoms x {noise-free, 10, 20, 30, 40, 50}, seed 9107: sig_data.build_slab recipe (robust 0, N 4)
  final_shift  100 patches, seed 9103: eval_sets.options("test_shift") (robust 1: dispersion theta 0.05-0.5 s, aBV 0-3 %,
               SNR log-uniform 2-30, N 4)
  final_ood    100 patches, seed 9105: OOD simulator (see OOD below), robust 0, SNR 3/5/10/15/20/30 cycled, N = 1
  val_shift    64 patches, seed 9203: final_shift recipe        (validation copy for S1; never a final test)
  val_ood      64 patches, seed 9205: final_ood recipe          (validation copy for S1; never a final test)

Usage: python code/kim_compare/final_sets.py selftest | <set> [<set> ...] | all
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: F401,E402  (must be first)

import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import diskguard  # noqa: E402
import eval_sets as es  # noqa: E402
import kira_sim as ks  # noqa: E402
import physics as ph  # noqa: E402
import phantoms as pt  # noqa: E402
import vessel_tree as vt  # noqa: E402

OUT = envguard.KIRA_ROOT / "data" / "final"
SNR6 = [3.0, 5.0, 10.0, 15.0, 20.0, 30.0]
SNR_LEVELS = [float("inf"), 10.0, 20.0, 30.0, 40.0, 50.0]
LEVEL_NAMES = ["noise-free", "10", "20", "30", "40", "50"]
SETS = {"final_main": (9101, 300), "final_snr": (9107, 30), "final_shift": (9103, 100), "final_ood": (9105, 100),
        "val_shift": (9203, 64), "val_ood": (9205, 64)}
# what is out of distribution in final_ood / val_ood (training prior in brackets; configs/default.yaml sim)
OOD = dict(
    voxel_mm=1.8,                        # [3.5]  real-data voxel size; enters via vessel transit-time scale and CBF-texture corr.
    cbf_gm=[25.0, 110.0],                # [40, 90]
    gm_att_lo=[0.2, 1.3],                # [0.5, 1.3]   healthy GM ATT range low end, widened by 0.3 s downwards
    gm_att_hi=[1.7, 2.8],                # [1.7, 2.5]   high end, widened by 0.3 s upwards
    healthy_att_bounds=[0.2, 2.8],       # [0.5, 2.5]   hard clamp of the healthy GM ATT field (kira_sim._att_field)
    att_clip=[0.1, 4.1],                 # [0.3, 3.8]   final ATT clip (lesions included), widened 0.3 s each side, floored at 0.1
    csf_share=[0.10, 0.25],              # [0.05, 0.15] more CSF (tissue prior shift; real data have more CSF)
    n_avg=1,                             # [1-8 training, 4 in all frozen sets]
)


class BoundedSim(ks.KiraSim):
    """KiraSim with the healthy-GM ATT hard bounds (0.5, 2.5 in kira_sim._att_field) as a parameter. With the default bounds it
    is bit-identical to KiraSim (checked by `selftest`). The body below is kira_sim.KiraSim._att_field with 0.5 / 2.5 replaced."""

    def __init__(self, cfg, bounds=(0.5, 2.5), **kw):
        super().__init__(cfg, **kw)
        self.att_bounds = tuple(bounds)

    def _att_field(self, g, pv, brain, hard, mode):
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
        else:
            raw = pt.gaussian_field(self.shape, pt.urand(g, 8.0, 20.0, self.device), g, self.device)
            inl = (pt.gaussian_field(self.shape, 30.0, g, self.device) * 1.5).round().clamp(-1, 1).long() + 1
        raw = vt.gaussian_smooth3d(raw, tc["smooth_sigma"])
        gm_vox = brain & (pv[0] >= 0.5)
        ref = raw[gm_vox] if gm_vox.sum() > 50 else raw[brain] if brain.sum() > 50 else raw.flatten()
        q_lo, q_hi = torch.quantile(ref, torch.tensor([0.01, 0.99], device=self.device))
        src = self.s["hard"] if hard else pr
        b_lo, b_hi = self.att_bounds
        lo = pt.urand(g, *src["gm_att_lo"], self.device)
        hi = max(pt.urand(g, *src["gm_att_hi"], self.device), lo + 0.3)
        hi = min(hi, b_hi)
        att = lo + (raw - q_lo) / (q_hi - q_lo).clamp(min=1e-6) * (hi - lo)
        return att.clamp(b_lo, b_hi), inl


def ood_cfg(cfg):
    c = copy.deepcopy(cfg)
    s, p = c["sim"], c["sim"]["prior"]
    s["voxel_mm"] = OOD["voxel_mm"]
    s["tissue"]["csf_share"] = list(OOD["csf_share"])
    for k in ("cbf_gm", "gm_att_lo", "gm_att_hi", "att_clip"):
        p[k] = list(OOD[k])
    return c


def recipe(cfg, name):
    """-> (sim, options(i), n_avg, description)."""
    if name == "final_main":
        return ks.KiraSim(cfg), (lambda i: es.options(cfg, "test_main", i)), 4, "eval_sets.options('test_main')"
    if name in ("final_shift", "val_shift"):
        return ks.KiraSim(cfg), (lambda i: es.options(cfg, "test_shift", i)), 4, "eval_sets.options('test_shift')"
    if name in ("final_ood", "val_ood"):
        sim = BoundedSim(ood_cfg(cfg), bounds=OOD["healthy_att_bounds"])
        return sim, (lambda i: ks.SampleOpts(robust_share=0.0, snr=SNR6[i % 6], n_avg=OOD["n_avg"])), OOD["n_avg"], \
            "BoundedSim(ood_cfg), robust 0, SNR 3/5/10/15/20/30 cycled, N 1; OOD = " + json.dumps(OOD)
    raise KeyError(name)


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(sim, d: Path, prefix: str, n: int, seed: int, opts_fn, manifest_extra: dict, log=print):
    if (d / "manifest.json").exists():
        log(f"{d.name}: exists, not regenerated (frozen)")
        return False
    if d.exists() and any(d.iterdir()):
        raise SystemExit(f"{d} has files but no manifest: refusing to touch it")
    fs = diskguard.check(f"final set {prefix}")
    if fs.d_gb < diskguard.D_MIN_GB + 2:
        raise diskguard.DiskGuardStop(f"not enough D: space for {prefix}")
    d.mkdir(parents=True, exist_ok=True)
    plds6 = ph.PHYS["pld6"]
    files = {}
    for c0 in range(0, n, 10):
        rec = {k: [] for k in es.F16 + es.U8 + es.SCALAR}
        for i in range(c0, min(c0 + 10, n)):
            b = sim.sample(1, plds6, opts_fn(i), seeds=[seed * 100_000 + i])
            for k in es.F16:
                rec[k].append(b[k][0].half().cpu().numpy())
            for k in es.U8:
                rec[k].append(b[k][0].to(torch.uint8).cpu().numpy())
            for k in es.SCALAR:
                rec[k].append(np.asarray(b[k][0].cpu()) if torch.is_tensor(b[k]) else np.asarray(b[k][0]))
        f = d / f"{prefix}_{c0 // 10:03d}.npz"
        np.savez_compressed(f, **{k: np.stack(v) for k, v in rec.items()})
        files[f.name] = common.sha256_file(f)
    man = dict(n=n, seed=seed, seed_formula="seed * 100000 + i", plds6=plds6, pld3=ph.PHYS["pld3"], files=files,
               code_sha256=common.code_hash(), generator_sha256=file_sha(__file__),
               created=time.strftime("%Y-%m-%d %H:%M:%S"), **manifest_extra)
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    ok = all(common.sha256_file(d / f) == h for f, h in files.items())
    log(f"{d.name}: {n} patches, {sum((d / f).stat().st_size for f in files) / 1e6:.0f} MB, verified {ok}")
    return True


def generate(cfg, name, log=print):
    seed, n = SETS[name]
    t0 = time.time()
    if name == "final_snr":
        sim = ks.KiraSim(cfg)
        for lv, nm in zip(SNR_LEVELS, LEVEL_NAMES):
            write(sim, OUT / name / nm.replace("-", "_"), "slab", n, seed,
                  lambda i, lv=lv: ks.SampleOpts(robust_share=0.0, snr=lv, n_avg=4),
                  dict(set=f"{name}/{nm}", snr=lv, n_avg=4, recipe="sig_data.build_slab (robust 0, N 4)"), log)
    else:
        sim, fn, n_avg, desc = recipe(cfg, name)
        write(sim, OUT / name, name, n, seed, fn, dict(set=name, n_avg=n_avg, recipe=desc), log)
    log(f"{name}: {time.time() - t0:.0f} s")


def selftest(cfg):
    """BoundedSim with default bounds == KiraSim (bit-identical), and the OOD sim really changes the ATT range."""
    a, b = ks.KiraSim(cfg), BoundedSim(cfg)
    for i in range(3):
        o = ks.SampleOpts(robust_share=0.0, snr=SNR6[i], n_avg=4)
        x, y = a.sample(1, ph.PHYS["pld6"], o, seeds=[123_456_789 + i]), b.sample(1, ph.PHYS["pld6"], o, seeds=[123_456_789 + i])
        for k in ("ybar", "sig", "cbf", "att", "pv", "m0"):
            assert torch.equal(x[k], y[k]), f"BoundedSim differs from KiraSim in {k}"
    sim, fn, _, _ = recipe(cfg, "final_ood")
    atts, cbfs = [], []
    for i in range(6):
        z = sim.sample(1, ph.PHYS["pld6"], fn(i), seeds=[123_456_000 + i])
        m = z["brain"][0].bool()
        atts.append(z["att_gm"][0][m]), cbfs.append(z["cbf_gm"][0][m])
    at, cb = torch.cat(atts), torch.cat(cbfs)
    r = dict(bit_identical_default=True, ood_att_gm_range=[float(at.min()), float(at.max())],
             ood_cbf_gm_range=[float(cb.min()), float(cb.max())])
    print(r)
    return r


def main():
    cfg = config.load()
    if sim_bank_missing(cfg):
        raise SystemExit("tree bank missing")
    args = sys.argv[1:]
    log = common.get_logger("finalsets", envguard.KIRA_ROOT / "logs" / "kim_final_sets.log").info
    if args == ["selftest"]:
        selftest(cfg)
        return
    names = list(SETS) if args == ["all"] else args
    for nm in names:
        generate(cfg, nm, log)


def sim_bank_missing(cfg):
    return not (envguard.KIRA_ROOT / cfg["sim"]["tree"]["bank_dir"] / "bank.pt").exists()


if __name__ == "__main__":
    main()
