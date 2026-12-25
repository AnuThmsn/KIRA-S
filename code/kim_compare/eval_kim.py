"""Test one Kim run once (results/kim_compare/README.md "Test"): the procedure of eval_lite2d_nb.py main(); eval_lite2d_nb.py is not
changed. Sets: test_main (300 patches, all 22 strata), test_snr_slab (6 levels x 30, floored inputs as eval_lite2d_nb), Bench-H subset.
Also the share of exactly-zero CBF / ATT outputs over test_main brain voxels (addition 4) and a per-session timing (the shared timing
session is timing_kim.py). No calibration: Kim has no uncertainty output. The method name inside the npz files is "Kim-paper".
Output: results/kim_compare/eval/<run>/{test_main_stats.npz, test_snr_slab_stats.npz, benchh_subset.npz, eval.json} (worktree;
refuses if present or if the run is not FINISHED).
Usage: python code/kim_compare/eval_kim.py <run> [--safe]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

ROOT = envguard.KIRA_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench_h"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bh_common as H  # noqa: E402,I001

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import eval_sets as es  # noqa: E402
import evaluate as EVM  # noqa: E402
import metrics as MX  # noqa: E402
import physics as ph  # noqa: E402
import score as BS  # noqa: E402
import sig_eval as SE  # noqa: E402
import train_kim as TK  # noqa: E402

WT = Path(__file__).resolve().parents[2]
OUTR = WT / "results" / "kim_compare" / "eval"
CK = ROOT / "checkpoints"
NAME = "Kim-paper"


def load(run):
    cfg = config.load(str(WT / "configs" / "kim_compare" / f"{run}.yaml"))
    net = TK.build_kim(cfg).cuda().eval()
    common.load_weights(net, CK / run / "best.pt")

    @torch.no_grad()
    def pred(x):
        with torch.autocast("cuda", dtype=torch.float16):
            return net(x)
    return net, pred


def main(run):
    out = OUTR / run
    if (out / "test_main_stats.npz").exists():
        raise SystemExit("already evaluated: the test set is evaluated once per model")
    if not (CK / run / "FINISHED").exists():
        raise SystemExit("run not finished")
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    plds3 = list(ph.PHYS["pld3"])
    net, pred = load(run)
    sub_main, sub_slab = H.load_subset()
    cfg = config.load()
    P = json.loads((es.set_dir(cfg, "test_main") / "manifest.json").read_text())["n"]
    stats, strata, snr, subm = None, None, np.zeros(P), []
    zc = za = nb = 0
    t0 = time.time()
    for p, db in H.iter_main(P):
        S = EVM.strata(db, plds3)
        if stats is None:
            strata = list(S)
            stats = np.zeros((2, P, len(strata), MX.NSTAT))
        snr[p] = float(db["snr"])
        o = pred(es.model_inputs(db, plds3))
        for ti, tg in enumerate(("cbf", "att")):
            for si, sn in enumerate(strata):
                stats[ti, p, si] = MX.suff(o[tg].float(), db[tg], S[sn])
        b = db["brain"].bool()
        nb += int(b.sum())
        zc += int((o["out_cbf"][b] == 0).sum())
        za += int((o["out_att"][b] == 0).sum())
        subm.append(BS.stats_of(o, db, H.subset_mask(db, sub_main[p]), False)["sub"])
        if (p + 1) % 100 == 0:
            print(f"{run} test_main {p + 1}/{P} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(out / "test_main_stats.npz", names=np.array([NAME]), strata=np.array(strata), snr=snr, **{f"stats_{NAME}": stats})
    ref = np.load(ROOT / "results" / "lite2d_nb_3" / "eval" / "test_main_stats.npz")
    assert strata == [str(s) for s in ref["strata"]] and np.array_equal(snr, ref["snr"]), "patch order / strata differ from NB"
    slab, subs = {}, {"main_sub": np.stack(subm, 1)}
    for lv in H.LEVELS:
        rows, srows = [], []
        for p, db in H.iter_slab(lv, None):
            st = SE.slab_strata(db, None)
            o = pred(es.model_inputs(SE.floored(db, 3), plds3))
            rows.append([[MX.suff(o[tg].float(), db[tg], st[s]) for s in ("all", "gm", "wm")] for tg in ("cbf", "att")])
            srows.append(BS.stats_of(o, db, H.subset_mask(db, sub_slab[p]), False)["sub"])
        slab[f"{lv}|{NAME}"] = np.array(rows).transpose(1, 0, 2, 3)
        subs[f"slab{lv}_sub"] = np.stack(srows, 1)
    np.savez_compressed(out / "test_snr_slab_stats.npz", **slab)
    np.savez_compressed(out / "benchh_subset.npz", **subs)
    xs = [db for _, db in H.iter_main(20)]
    xi = [es.model_inputs(db, plds3) for db in xs]
    for _ in range(3):
        pred(xi[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    for x in xi:
        pred(x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t1) / len(xi)
    res = dict(run=run, patches=P, zero_outputs_test_main=dict(cbf=zc / nb, att=za / nb, n_brain_voxels=nb),
               uncertainty="no uncertainty output",
               timing_this_session=dict(s_per_volume=dt, volume=list(xs[0]["cbf"].shape[1:]),
                                        peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9),
               params=sum(q.numel() for q in net.parameters()), eval_time_s=time.time() - t0)
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if "--safe" in sys.argv:
        try:
            main(sys.argv[1])
        except SystemExit as e:
            print(f"eval {sys.argv[1]} stopped: {e}", flush=True)
        except Exception:
            import traceback
            OUTR.mkdir(parents=True, exist_ok=True)
            (OUTR / f"FAILED_{sys.argv[1]}.txt").write_text(traceback.format_exc())
            print(f"eval {sys.argv[1]} FAILED", flush=True)
    else:
        main(sys.argv[1])
