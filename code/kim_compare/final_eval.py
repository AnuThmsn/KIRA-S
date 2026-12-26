"""S3: evaluate one FINAL model exactly once on the final test sets, then on the development sets (PREREG §8, Amendments 1-2).

python code/kim_compare/final_eval.py <run> [--c1b] [--pvu] [--appendix]
  final sets  : final_main (300; all strata, per-SNR), final_snr (6 levels x 30; floored inputs as test_snr_slab), final_shift,
                final_ood                                    -> results/kim_compare/final/<run>/final_*.npz
  --pvu       : KIRA-NB only, final_main again with pv = 1/3 everywhere (Amendment 1 A1)  -> final_main_pvu.npz
  development : test_main, test_snr_slab, Bench-H subset (labelled development)          -> dev_*.npz
  --c1b       : KIRA-σ with the C1b sigma floor (Amendment 2), part of the method if C1b was kept
  --appendix  : Amendment 5: appendix-only model (Kim-pv); raw statistics go to results/kim_compare/appendix_kim_pv/<run>/
                and are never read by final_analyze / FINAL_TABLES / PAPER_RESULTS
Stats: per-patch sufficient statistics [2 (cbf, att), P, S strata, 9] (metrics.suff), KIRA calibration sums.
Refuses if results/kim_compare/final/<run>/final_main.npz exists (each final model is tested once) or the run is not FINISHED.
Records the git commit and the checkpoint SHA-256.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "signal"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench_h"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import bh_common as BH  # noqa: E402
import common  # noqa: E402
import config  # noqa: E402
import eval_sets as es  # noqa: E402
import evaluate as EVM  # noqa: E402
import health as HH  # noqa: E402
import losses as LS  # noqa: E402
import metrics as MX  # noqa: E402
import score as BS  # noqa: E402
import sig_eval as SE  # noqa: E402

WT = Path(__file__).resolve().parents[2]
OUTR = WT / "results" / "kim_compare" / "final"
RES_APPENDIX = WT / "results" / "kim_compare" / "appendix_kim_pv"   # Amendment 5: appendix-only models
FINAL = envguard.KIRA_ROOT / "data" / "final"
LEVELS = ["noise_free", "10", "20", "30", "40", "50"]


def one(d, b):
    Bc = d["cbf"].shape[0]
    return {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}


def iter_dir(d):
    for c in SE.iter_dir(d):
        for b in range(c["cbf"].shape[0]):
            yield one(c, b)


def calib_acc(acc, o, db, m):
    if "l1p_mu" not in o:
        return
    t_c, t_a = torch.log1p(db["cbf"].float().clamp(min=0)), db["att"].float()
    for tg, z in (("cbf", (t_c - o["l1p_mu"]) / o["l1p_sd"]), ("att", (t_a - o["att"]) / o["att_sd"])):
        zz = z[m]
        a = acc.setdefault(tg, np.zeros(5))
        a += [zz.numel(), float((zz.abs() < 1.0).sum()), float((zz.abs() < 1.96).sum()), float(zz.sum()), float((zz ** 2).sum())]


def predict(M, x):
    o = M(x)                                   # Model applies the C1b floor itself when enabled
    if M.kind.startswith("kira"):
        m1, v1 = LS.log1p_cbf_moments(o)
        o = dict(o, l1p_mu=m1.float(), l1p_sd=v1.float().sqrt(), att_sd=o["att_var"].float().sqrt())
    return o


def run_patches(M, it, floored=False, pvu=False):
    stats, strata, snr, cal = [], None, [], {}
    for db in it:
        S = EVM.strata(db, HH.PLD3)
        if strata is None:
            strata = list(S)
        x = es.model_inputs(SE.floored(db, 3) if floored else db, HH.PLD3)
        if pvu:
            x = {**x, "pv": torch.full_like(x["pv"], 1.0 / 3.0)}
        o = predict(M, x)
        stats.append([[MX.suff(o[tg].float(), db[tg], S[s]) for s in strata] for tg in ("cbf", "att")])
        snr.append(float(db["snr"]))
        calib_acc(cal, o, db, S["all"])
    return dict(stats=np.array(stats).transpose(1, 0, 2, 3), strata=np.array(strata), snr=np.array(snr),
                **{f"calib_{k}": v for k, v in cal.items()})


def main(run, c1b=False, pvu=False, appendix=False):
    out = (RES_APPENDIX if appendix else OUTR) / run
    if (out / "final_main.npz").exists():
        raise SystemExit("already tested: each final model is tested once")
    if not (HH.CK / run / "FINISHED").exists():
        raise SystemExit("run not finished")
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    M = HH.Model(run, sigfloor=HH.SF.SNR_MAX if c1b else None)
    t0 = time.time()
    commit = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(run=run, c1b=c1b, commit=commit, ckpt_sha256=common.sha256_file(HH.CK / run / "best.pt"), params=M.params,
                started=time.strftime("%Y-%m-%d %H:%M:%S"), data_manifests={})
    for nm in ("final_main", "final_shift", "final_ood"):
        meta["data_manifests"][nm] = common.sha256_file(FINAL / nm / "manifest.json")
        np.savez_compressed(out / f"{nm}.npz", **run_patches(M, iter_dir(FINAL / nm)))
        print(f"{run} {nm} done ({time.time() - t0:.0f} s)", flush=True)
    for lv in LEVELS:
        meta["data_manifests"][f"final_snr/{lv}"] = common.sha256_file(FINAL / "final_snr" / lv / "manifest.json")
        np.savez_compressed(out / f"final_snr_{lv}.npz", **run_patches(M, iter_dir(FINAL / "final_snr" / lv), floored=True))
    print(f"{run} final_snr done ({time.time() - t0:.0f} s)", flush=True)
    if pvu and M.kind == "kira_nb":
        np.savez_compressed(out / "final_main_pvu.npz", **run_patches(M, iter_dir(FINAL / "final_main"), pvu=True))
    meta["final_done"] = time.strftime("%Y-%m-%d %H:%M:%S")
    # development sets (labelled; no selection)
    cfg = config.load()
    np.savez_compressed(out / "dev_test_main.npz", **run_patches(M, (db for _, db in BH.iter_main())))
    for lv in LEVELS:
        np.savez_compressed(out / f"dev_snr_slab_{lv}.npz",
                            **run_patches(M, (db for _, db in BH.iter_slab(lv.replace("_", "-"))), floored=True))
    sub_main, sub_slab = BH.load_subset()
    subm = []
    for p, db in BH.iter_main():
        o = predict(M, es.model_inputs(db, HH.PLD3))
        subm.append(BS.stats_of(o, db, BH.subset_mask(db, sub_main[p]), False)["sub"])
    np.savez_compressed(out / "dev_benchh_main_sub.npz", sub=np.stack(subm, 1))
    meta["eval_time_s"] = time.time() - t0
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    del cfg


if __name__ == "__main__":
    a = sys.argv[1:]
    for r in [x for x in a if not x.startswith("--")]:
        main(r, "--c1b" in a, "--pvu" in a, "--appendix" in a)
