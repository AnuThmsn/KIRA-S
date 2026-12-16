"""LK2D-NB test evaluation, once (results/lite2d_nb_3/README.md "Test"). New script; eval_lite2d.py unchanged, lite2d_3 not re-tested.
test_main: 300 patches, evaluate.strata (all 22 strata as eval_lite2d.py), eval_sets.model_inputs; per-patch metrics.suff.
test_snr_slab: 30 patches x 6 levels, sig_eval.floored inputs (ignored by LK2D-NB), strata all / gm / wm.
Bench-H subset (results/bench_h/subset_idx.npz): the same per-patch statistics on the fixed voxel subset (all / gm / wm), for
paired comparisons with DNN-H, NLLS-3 and Bayes.
Calibration (as eval_lite2d.py): z of log(CBF + 1) (log1p moments) and of ATT (att_sd); SD of z and 90 % coverage.
Timing as eval_lite2d.py: first 20 test_main volumes (24 x 64 x 64), AMP fp16, s per volume and per 1M voxels, peak VRAM.
Output: results/lite2d_nb_3/eval/{test_main_stats.npz, test_snr_slab_stats.npz, benchh_subset.npz, eval.json} (refuses if present).
Usage: python code/eval_lite2d_nb.py [--dry N]"""
import envguard  # noqa: F401  (must be first)

import sys

ROOT = envguard.KIRA_ROOT
sys.path.insert(0, str(ROOT / "code" / "bench_h"))
import bh_common as H  # noqa: E402,I001

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import eval_lite2d as EL  # noqa: E402
import eval_sets as es  # noqa: E402
import evaluate as EVM  # noqa: E402
import losses as L  # noqa: E402
import methods as MT  # noqa: E402
import metrics as MX  # noqa: E402
import model_lite2d_nb as NB  # noqa: E402
import physics as ph  # noqa: E402
import score as BS  # noqa: E402  (bench_h/score.py: strata3)
import sig_eval as SE  # noqa: E402

RUN = "lite2d_nb_3"


def nb_method(ckpt: str = RUN) -> MT.Method:
    cfg = config.load(str(ROOT / "configs" / f"{RUN}.yaml"))
    net = NB.KiraLite2DNB(cfg).cuda().eval()
    common.load_weights(net, MT.CK / ckpt / "best.pt")

    @torch.no_grad()
    def pred(x: dict) -> dict:
        with torch.autocast("cuda", dtype=torch.float16):
            o = net(x)
        m1, v1 = L.log1p_cbf_moments(o)
        return dict(cbf=o["cbf"].float(), att=o["att"].float(), att_sd=o["att_var"].float().sqrt(), l1p_mu=m1, l1p_sd=v1.sqrt(), o=o)
    return MT.Method("LK2D-NB", list(ph.PHYS["pld3"]), pred, "kira", net)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "results" / RUN / "eval" if not a.dry else ROOT / "tmp" / "eval_lite2d_nb_dry"
    if (out / "test_main_stats.npz").exists() and not a.dry:
        raise SystemExit("already evaluated: the test set is evaluated once per model")
    if not a.dry and not (MT.CK / RUN / "FINISHED").exists():
        raise SystemExit("run not finished")
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    plds3 = list(ph.PHYS["pld3"])
    m = nb_method(f"{RUN}_smoke" if a.dry else RUN)
    sub_main, sub_slab = H.load_subset()
    cfg = config.load()
    P = a.dry or json.loads((es.set_dir(cfg, "test_main") / "manifest.json").read_text())["n"]
    stats, strata, snr, cal, subm = None, None, np.zeros(P), {}, []
    t0 = time.time()
    for p, db in H.iter_main(P):
        S = EVM.strata(db, plds3)
        if stats is None:
            strata = list(S)
            stats = np.zeros((2, P, len(strata), MX.NSTAT))
        snr[p] = float(db["snr"])
        o = m.predict(es.model_inputs(db, m.plds))
        for ti, tg in enumerate(("cbf", "att")):
            for si, sn in enumerate(strata):
                stats[ti, p, si] = MX.suff(o[tg].float(), db[tg], S[sn])
        EL.calib_acc(cal, o, db, S["all"])
        sub = H.subset_mask(db, sub_main[p])
        subm.append(BS.stats_of(o, db, sub, False)["sub"])
        if (p + 1) % 50 == 0:
            print(f"test_main {p + 1}/{P} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(out / "test_main_stats.npz", names=np.array(["LK2D-NB"]), strata=np.array(strata), snr=snr, **{"stats_LK2D-NB": stats})
    lk = [str(s) for s in np.load(ROOT / "results" / "lite2d_3" / "eval" / "test_main_stats.npz")["strata"]]
    assert strata == lk
    slab, subs = {}, {"main_sub": np.stack(subm, 1)}
    for lv in H.LEVELS:
        rows, srows = [], []
        for p, db in H.iter_slab(lv, a.dry or None):
            st = SE.slab_strata(db, None)
            o = m.predict(es.model_inputs(SE.floored(db, 3), m.plds))
            rows.append([[MX.suff(o[tg].float(), db[tg], st[s]) for s in ("all", "gm", "wm")] for tg in ("cbf", "att")])
            sub = H.subset_mask(db, sub_slab[p])
            srows.append(BS.stats_of(o, db, sub, False)["sub"])
        slab[f"{lv}|LK2D-NB"] = np.array(rows).transpose(1, 0, 2, 3)
        subs[f"slab{lv}_sub"] = np.stack(srows, 1)
        print(f"slab {lv} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(out / "test_snr_slab_stats.npz", **slab)
    np.savez_compressed(out / "benchh_subset.npz", **subs)
    # timing (as eval_lite2d.py)
    xs = [db for _, db in H.iter_main(20)]
    xi = [es.model_inputs(db, m.plds) for db in xs]
    m.predict(xi[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    for x in xi:
        m.predict(x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t1) / len(xi)
    nvox = int(np.prod(xs[0]["cbf"].shape[1:]))
    res = dict(run=RUN, patches=P, calibration={"LK2D-NB": EL.calib_out(cal)},
               timing=dict(s_per_volume=dt, volume=list(xs[0]["cbf"].shape[1:]), s_per_1M_voxels=dt / nvox * 1e6,
                           peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9, params=sum(q.numel() for q in m.net.parameters())),
               eval_time_s=time.time() - t0)
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
