"""kim-explore (EXPLORATORY, post-hoc): test-set evaluation per setting (PREREG_EXPLORE.md 2.4, 4).

Same statistics code as the final comparison: final_eval.run_patches (metrics.suff per patch over the 22 strata) and the Bench-H
subset scoring (score.stats_of: all / gm / wm on a fixed voxel subset). Floored inputs for SNR slabs as before, with the sigma
floor over the setting's PLDs. Output: results/kim_explore/final/<setting>/<model>/*.npz + meta.json (refuses if present).

  subset                          fixed final-set voxel subset (PREREG 4.4) -> results/kim_explore/subset_final_idx.npz
  trained <run> [...]             new trained run (FINISHED, SHA-256 must match results/kim_explore/freeze.json):
                                  final_main, final_shift, final_ood, final_snr (6), dev test_main, dev test_snr_slab (6),
                                  dev Bench-H subset, final subsets (final_main, final_snr)
  frozen_sub <run> [...]          frozen P3 run: INFERENCE ONLY for the final-set voxel subsets (missing from kim_compare);
                                  nothing under results/kim_compare is read for writing
  calibrate <setting>             PT-cal: a*out + b per output, least squares over data/eval/val brain voxels, for PT-A/B/C
  official <variant> <setting>    published weights (variant pta|ptb|ptc|pta_cal|ptb_cal|ptc_cal): val, dev sets, final_main,
                                  final_snr, subsets
  nlls <setting>                  NLLS on the setting's PLDs (methods._nlls): all sets of "trained" + val
  bayes <setting>                 semi-analytic Bayes (l3_sa_bayes.SABayes, setting PLDs, N 4, SNR prior 2-60): subsets only
Usage: python code/kim_explore/kx_eval.py <mode> ..."""
import kx_common as KX  # noqa: I001  (envguard first)

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import eval_sets as es  # noqa: E402
import final_eval as FE  # noqa: E402
import bh_common as BH  # noqa: E402
import score as BS  # noqa: E402
import sig_common as sc  # noqa: E402
import sig_eval as SE  # noqa: E402

FINAL = KX.ROOT / "data" / "final"
LEVELS = FE.LEVELS
SUBF = KX.RES / "subset_final_idx.npz"
OUTB = KX.RES / "final"
_SE_floored = SE.floored


def git_commit():
    return subprocess.run(["git", "-C", str(KX.WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def set_setting(setting):
    HH = KX.patch_health(setting)
    idx = KX.IDX[setting]

    def floored(d, k):                     # sigma_hat floor (1e-4 ||y||) over the setting's PLDs (P3: identical to sig_eval)
        y = d["ybar"][:, idx].movedim(1, -1)
        s = d["sig"].clone()
        s[:, idx] = sc.floor_sig(y, d["sig"][:, idx].movedim(1, -1), 0.0).movedim(-1, 1)
        return {**d, "sig": s}

    def vox_inputs(db, mask):              # dM/M0 and sigma_hat/M0 at the setting's PLDs
        m = mask[0]
        m0 = db["m0"][0][m].clamp(min=1e-8)
        y = (db["ybar"][0][:, m] / m0)[idx].t().contiguous().float()
        s = (db["sig"][0][:, m] / m0)[idx].t().contiguous().float()
        return y, s

    SE.floored = floored
    BH.vox_inputs = vox_inputs
    if setting == "P3":                    # sanity: identical to the frozen pipeline
        assert idx == sc.IDX3
    return HH


def final_iter(name):
    return FE.iter_dir(FINAL / name)


def load_subf():
    z = np.load(SUBF)
    return z["main"], z["snr"]


# ------------------------------------------------------------------------------------------------ subset
def make_subset():
    if SUBF.exists():
        raise SystemExit("subset exists (fixed): refusing to overwrite")
    rng = np.random.default_rng(20261228)
    main_idx = []
    for db in final_iter("final_main"):
        cand = torch.nonzero(BH.base_mask(db)[0].reshape(-1))[:, 0].cpu().numpy()
        main_idx.append(np.sort(rng.choice(cand, 1000, replace=False)))
    main_idx = np.stack(main_idx)
    ref = [BH.base_mask(db)[0].reshape(-1).cpu().numpy() for db in final_iter("final_snr/noise_free")]
    for lv in LEVELS:
        for p, db in enumerate(final_iter(f"final_snr/{lv}")):
            assert np.array_equal(BH.base_mask(db)[0].reshape(-1).cpu().numpy(), ref[p]), (lv, p)
    snr = -np.ones((len(ref), 3334), dtype=np.int64)
    for p in range(len(ref)):
        k = 3334 if p < 10 else 3333
        snr[p, :k] = np.sort(rng.choice(np.nonzero(ref[p])[0], k, replace=False))
    np.savez(SUBF, main=main_idx, snr=snr, seed=20261228,
             note="EXPLORATORY kim-explore final-set Bayes subset (PREREG_EXPLORE 4.4); masks only")
    print(f"subset: final_main {main_idx.shape}, final_snr {snr.shape}")


# ------------------------------------------------------------------------------------------------ scoring helpers
def sub_scores(M, items, rows, floored=False):
    out = []
    for p, db in enumerate(items):
        x = es.model_inputs(SE.floored(db, 3) if floored else db, KX.HHPLDS)
        o = FE.predict(M, x)
        out.append(BS.stats_of(o, db, BH.subset_mask(db, rows[p]), False)["sub"])
    return np.stack(out, 1)


def final_subsets(M, out):
    sm, ss = load_subf()
    np.savez_compressed(out / "final_main_sub.npz", sub=sub_scores(M, final_iter("final_main"), sm))
    for lv in LEVELS:
        np.savez_compressed(out / f"final_snr_{lv}_sub.npz", sub=sub_scores(M, final_iter(f"final_snr/{lv}"), ss, floored=True))


def eval_all(M, out, finals=("final_main", "final_shift", "final_ood"), with_val=False, meta=None):
    t0 = time.time()
    meta = dict(meta or {}, label="EXPLORATORY (post-hoc), kim-explore", commit=git_commit(), plds=KX.HHPLDS,
                started=time.strftime("%Y-%m-%d %H:%M:%S"), data_manifests={})
    cfg = config.load()
    if with_val:
        HH = sys.modules["health"]
        np.savez_compressed(out / "val.npz", **FE.run_patches(M, HH.iter_patches("val", cfg)))
    for nm in finals:
        meta["data_manifests"][nm] = common.sha256_file(FINAL / nm / "manifest.json")
        np.savez_compressed(out / f"{nm}.npz", **FE.run_patches(M, final_iter(nm)))
        print(f"{M.run} {nm} done ({time.time() - t0:.0f} s)", flush=True)
    for lv in LEVELS:
        meta["data_manifests"][f"final_snr/{lv}"] = common.sha256_file(FINAL / "final_snr" / lv / "manifest.json")
        np.savez_compressed(out / f"final_snr_{lv}.npz", **FE.run_patches(M, final_iter(f"final_snr/{lv}"), floored=True))
    final_subsets(M, out)
    meta["final_done"] = time.strftime("%Y-%m-%d %H:%M:%S")
    np.savez_compressed(out / "dev_test_main.npz", **FE.run_patches(M, (db for _, db in BH.iter_main())))
    for lv in LEVELS:
        np.savez_compressed(out / f"dev_snr_slab_{lv}.npz",
                            **FE.run_patches(M, (db for _, db in BH.iter_slab(lv.replace("_", "-"))), floored=True))
    sub_main, _ = BH.load_subset()
    subm = []
    for p, db in BH.iter_main():
        o = FE.predict(M, es.model_inputs(db, KX.HHPLDS))
        subm.append(BS.stats_of(o, db, BH.subset_mask(db, sub_main[p]), False)["sub"])
    np.savez_compressed(out / "dev_benchh_main_sub.npz", sub=np.stack(subm, 1))
    meta["eval_time_s"] = time.time() - t0
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{M.run}: done in {meta['eval_time_s']:.0f} s", flush=True)


def outdir(setting, name):
    out = OUTB / setting / name
    if (out / "meta.json").exists() or (out / "final_main.npz").exists() or (out / "final_main_sub.npz").exists():
        raise SystemExit(f"{name} ({setting}) already evaluated: each model is tested once")
    out.mkdir(parents=True, exist_ok=True)
    return out


# ------------------------------------------------------------------------------------------------ modes
def trained(run):
    setting = KX.setting_of_run(run)
    assert run not in KX.FROZEN
    HH = set_setting(setting)
    KX.HHPLDS = HH.PLD3
    if not (KX.CK / run / "FINISHED").exists():
        raise SystemExit(f"{run} not finished")
    fz = json.loads((KX.RES / "freeze.json").read_text())
    sha = common.sha256_file(KX.CK / run / "best.pt")
    if fz.get(run) != sha:
        raise SystemExit(f"{run}: checkpoint not frozen or SHA-256 mismatch (freeze {fz.get(run)}, now {sha})")
    out = outdir(setting, run)
    torch.backends.cudnn.benchmark = True
    M = HH.Model(run)
    eval_all(M, out, meta=dict(run=run, setting=setting, ckpt_sha256=sha, params=M.params, family=HH.family(run)))


def frozen_sub(run):
    assert run in KX.FROZEN
    HH = set_setting("P3")
    KX.HHPLDS = HH.PLD3
    out = OUTB / "P3" / run
    if (out / "final_main_sub.npz").exists():
        raise SystemExit(f"{run}: subset inference exists")
    out.mkdir(parents=True, exist_ok=True)
    M = HH.Model(run)
    t0 = time.time()
    final_subsets(M, out)
    (out / "meta_frozen_sub.json").write_text(json.dumps(dict(
        label="EXPLORATORY: inference only of a FROZEN kim_compare checkpoint, for the final-set Bayes voxel subset "
              "(statistic missing from results/kim_compare); not a re-evaluation; kim_compare files untouched",
        run=run, ckpt_sha256=common.sha256_file(KX.CK / run / "best.pt"), commit=git_commit(), seconds=time.time() - t0), indent=1))
    print(f"{run}: frozen subset inference done ({time.time() - t0:.0f} s)")


def calibrate(setting):
    HH = set_setting(setting)
    cfg = config.load()
    for v in ("pta", "ptb", "ptc"):
        f = KX.RES / "exp1" / f"cal_{v}_{setting}.json"
        if f.exists():
            raise SystemExit(f"{f.name} exists")
        M = KX.OfficialModel(f"official_{v}_{setting}")
        acc = {t: np.zeros(5) for t in ("cbf", "att")}                # n, sum o, sum o^2, sum t, sum o t
        for db in HH.iter_patches("val", cfg):
            x = es.model_inputs(db, HH.PLD3)
            c, a = M.raw(x)
            m = db["brain"].bool()
            for t, o in (("cbf", c), ("att", a)):
                oo, tt = o[m].double(), db[t][m].double()
                acc[t] += [oo.numel(), float(oo.sum()), float((oo ** 2).sum()), float(tt.sum()), float((oo * tt).sum())]
        res = {}
        for t, (n, so, soo, st, sot) in acc.items():
            a_ = (n * sot - so * st) / (n * soo - so ** 2)
            res[t] = [float(a_), float((st - a_ * so) / n)]
        res.update(label="EXPLORATORY PT-cal (given extra help): out_cal = a*out + b, least squares on data/eval/val brain voxels",
                   variant=v, setting=setting, n_voxels=int(acc["cbf"][0]))
        f.write_text(json.dumps(res, indent=1))
        print(v, setting, res)


def official(variant, setting):
    HH = set_setting(setting)
    KX.HHPLDS = HH.PLD3
    name = f"official_{variant}_{setting}"
    out = outdir(setting, name)
    M = HH.Model(name)
    eval_all(M, out, finals=("final_main",), with_val=True,
             meta=dict(run=name, setting=setting, params=M.params, weights="external/ASL_CNN e957fa4 (6 PLDs + timing)",
                       mapping=KX.SLOT[setting], variant=variant, ptc_ms=KX.PTC_MS[setting] if "ptc" in variant else None))


class NLLSModel:
    def __init__(self, setting):
        import methods as MT
        self.setting, self.kind, self.params = setting, "nlls", 0
        self.run = f"nlls_{setting}"
        self.m = MT._nlls(self.run, KX.SETTINGS[setting])

    @torch.no_grad()
    def __call__(self, x, amp=True):
        return self.m.predict(x)


def nlls(setting):
    HH = set_setting(setting)
    KX.HHPLDS = HH.PLD3
    out = outdir(setting, f"nlls_{setting}")
    eval_all(NLLSModel(setting), out, with_val=True, meta=dict(run=f"nlls_{setting}", setting=setting, params=0))


def bayes(setting):
    import l3_sa_bayes as SA
    set_setting(setting)
    name = f"bayes_{setting}"
    out = outdir(setting, name)
    sab = SA.SABayes(KX.SETTINGS[setting], n_avg=4)
    t0 = time.time()

    def score(items, rows):
        r, rm = [], []
        for p, db in enumerate(items):
            sub = BH.subset_mask(db, rows[p])
            y, s = BH.vox_inputs(db, sub)
            q = sab(y, s, chunk=256)
            o = BH.scatter(db, sub, q["mc"], q["ma"])
            om = BH.scatter(db, sub, q["dc"], q["da"])
            st = BS.stats_of(dict(cbf=o["cbf"], att=o["att"], cbf_med=om["cbf"], att_med=om["att"]), db, sub, False)
            r.append(st["sub"])
            rm.append(st["sub_med"])
        return dict(sub=np.stack(r, 1), sub_med=np.stack(rm, 1))
    sub_main, sub_slab = BH.load_subset()
    np.savez_compressed(out / "dev_benchh_main_sub.npz", **score((db for _, db in BH.iter_main()), sub_main))
    for lv in LEVELS:
        np.savez_compressed(out / f"dev_snr_slab_{lv}_sub.npz", **score((db for _, db in BH.iter_slab(lv.replace("_", "-"))), sub_slab))
    sm, ss = load_subf()
    np.savez_compressed(out / "final_main_sub.npz", **score(final_iter("final_main"), sm))
    for lv in LEVELS:
        np.savez_compressed(out / f"final_snr_{lv}_sub.npz", **score(final_iter(f"final_snr/{lv}"), ss))
    (out / "meta.json").write_text(json.dumps(dict(
        label="EXPLORATORY Bayes reference on the fixed voxel subsets only (posterior mean = sub, median = sub_med); "
              "raw sigma_hat as Bench-H/E06", setting=setting, plds=KX.SETTINGS[setting], n_avg=4, snr_prior=[2, 60],
        commit=git_commit(), seconds=time.time() - t0), indent=1))
    print(f"{name}: done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "subset":
        set_setting("P3")
        make_subset()
    elif mode == "trained":
        for r in args:
            trained(r)
    elif mode == "frozen_sub":
        for r in args:
            frozen_sub(r)
    elif mode == "calibrate":
        calibrate(args[0])
    elif mode == "official":
        official(args[0], args[1])
    elif mode == "nlls":
        nlls(args[0])
    elif mode == "bayes":
        bayes(args[0])
    else:
        raise SystemExit(__doc__)
