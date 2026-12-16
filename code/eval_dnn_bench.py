"""DNN benchmark test evaluation (once per model; results/dnn_bench/README.md). New script; evaluate.py, eval_lite2d.py unchanged.
Same data, inputs, masks and statistics as code/eval_lite2d.py: test_main (300 patches, evaluate.strata), per-patch sufficient
statistics (metrics.suff); test_snr_slab (30 patches x 6 levels, sig_eval.floored inputs, strata all / gm / wm).
  --run kim3_bench | luciw3_bench | qtmnet3_bench (or a *_lrhalf rerun): spatial DNN from checkpoints/<run>/best.pt, built as
        code/train_dnn_bench.py (UNet3DPad = baselines.UNet3D on 24 x 64 x 64), fp32 as methods._learned; Luciw: MC dropout,
        50 passes (baselines.mc_dropout), torch seed 1234 before each set.
  --run mlp3: signal model checkpoints/signal/mlp3/best.pt on every brain voxel, dM/M0 = ybar / voxel M0 (PLD3), sigma floor
        0.1 x median (unused by the MLP), exactly as KIRA-S3 / E78 / L0 in eval_lite2d.py; test_snr_slab the same way.
  --run bayes3: Bayesian posterior mean, SA-Bayes (experiments/litecode/l3_sa_bayes.py = E06's model and prior: one sigma,
        N = 4, sigma log-U over SNR 2-60, 601 x 281 training-truth prior; raw sigma_hat), on the base voxels (brain, GM or WM >= 0.5;
        every reported stratum is a subset), dM/M0 = ybar / voxel M0, PLD3. Only the six reported strata are saved.
  --run nlls3: test_main is NOT re-run (saved results/eval/test_main_stats.npz 'NLLS-3'); test_snr_slab + timing only
        (methods._nlls, Levenberg-Marquardt on brain voxels).
Timing: first 20 test_main volumes (24 x 64 x 64), GPU otherwise idle; peak inference VRAM.
Output: results/dnn_bench/eval/<run>/{test_main_stats.npz, test_snr_slab_stats.npz, eval.json} (refuses if present);
        --dry N: N patches, smoke checkpoint, output tmp/.
Usage: python code/eval_dnn_bench.py --run kim3_bench"""
import envguard  # noqa: F401  (must be first)

import sys

ROOT = envguard.KIRA_ROOT
for p in (ROOT / "code" / "signal", ROOT / "experiments" / "e7code", ROOT / "experiments" / "litecode", ROOT / "experiments" / "kscode"):
    sys.path.insert(0, str(p))
import sig_common as sc  # noqa: E402,I001

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import baselines as BL  # noqa: E402
import common  # noqa: E402
import config  # noqa: E402
import eval_sets as es  # noqa: E402
import evaluate as EVM  # noqa: E402
import methods as MT  # noqa: E402
import metrics as MX  # noqa: E402
import physics as ph  # noqa: E402
import sig_eval as SE  # noqa: E402
import sig_model as SM  # noqa: E402
import train_dnn_bench as DB  # noqa: E402

DISPLAY = {"kim": "Kim-3", "luciw": "Luciw-3", "qtmnet": "QTMnet-3"}
MC = 50
NT = 20
Z90 = 1.6448536269514722


def one(d, b):
    Bc = d["cbf"].shape[0]
    return {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}


def spatial_method(run: str, ckpt_run: str):
    cfg = config.load(str(ROOT / "configs" / f"{run.replace('_lrhalf', '')}.yaml"))
    if run.endswith("_lrhalf"):
        cfg = config.load(str(ROOT / "configs" / f"{run}.yaml"))
    kind = cfg["train"]["model"]
    net = DB.build(kind, cfg).cuda().eval()
    common.load_weights(net, MT.CK / ckpt_run / "best.pt")
    mc = MC if kind == "luciw" else 0

    @torch.no_grad()
    def pred(x: dict) -> dict:
        if mc:
            return BL.mc_dropout(net, x, mc)
        return net(x)
    return MT.Method(DISPLAY[kind], list(ph.PHYS["pld3"]), pred, "learned", net), mc


def mlp_predictor():
    net = SM.MLP(3).cuda().eval()
    common.load_weights(net, sc.CKPT / "mlp3" / "best.pt")
    w = torch.tensor(sc.plds_of(3), device="cuda")

    @torch.no_grad()
    def f(d):
        cb, at = [], []
        for i in range(0, d["cbf"].numel(), 50_000):
            y, s = sc.inputs(d["ybar6"][i:i + 50_000], d["sig6"][i:i + 50_000], 3, med_frac=0.1)
            o = net(y, s, w)
            cb.append(o["cbf"].float())
            at.append(o["att"].float())
        return torch.cat(cb).double().cpu().numpy(), torch.cat(at).double().cpu().numpy()
    return f, net


REPORT_STRATA = ("all", "gm", "wm", "bandA", "bandB", "bandC")


def bayes_predictor():
    sys.path.insert(0, str(ROOT / "experiments" / "litecode"))
    import l3_sa_bayes as SA
    sab = SA.SABayes(sc.plds_of(3), n_avg=4)

    def f(d):
        p = sab(d["ybar6"][:, sc.IDX3].float().contiguous(), d["sig6"][:, sc.IDX3].float().contiguous(), chunk=256)
        return p["mc"], p["ma"]
    return f


def base_mask(db):
    return db["brain"] & ((db["pv"][:, 0] >= 0.5) | (db["pv"][:, 1] >= 0.5))


def voxels(db, mask=None):
    brain = db["brain"][0] if mask is None else mask[0]
    m0 = db["m0"][0][brain].clamp(min=1e-8)
    return brain, dict(ybar6=(db["ybar"][0][:, brain] / m0).t().contiguous(), sig6=(db["sig"][0][:, brain] / m0).t().contiguous(),
                       cbf=db["cbf"][0][brain])


def voxel_pred(f, db, mask=None):
    brain, vx = voxels(db, mask)
    c, at = f(vx)
    pc, pa = torch.zeros_like(db["cbf"]), torch.zeros_like(db["att"])
    pc[0][brain] = torch.as_tensor(c, dtype=pc.dtype, device=pc.device)
    pa[0][brain] = torch.as_tensor(at, dtype=pa.dtype, device=pa.device)
    return dict(cbf=pc, att=pa)


def first_volumes(cfg, n=NT):
    xs = []
    for d in es.iter_chunks(cfg, "test_main"):
        for b in range(d["cbf"].shape[0]):
            xs.append(one(d, b))
        if len(xs) >= n:
            break
    return xs[:n]


def time_spatial(m, xs):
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
    return dict(s_per_volume=dt, volume=list(xs[0]["cbf"].shape[1:]), s_per_1M_voxels=dt / nvox * 1e6,
                peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9,
                params=sum(q.numel() for q in m.net.parameters()) if m.net is not None else 0)


def time_voxel(f, xs, base_only=False):
    vxs = [voxels(db, base_mask(db) if base_only else None)[1] for db in xs]
    f(vxs[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    for v in vxs:
        f(v)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t1
    nb = sum(int(v["cbf"].numel()) for v in vxs)
    return dict(s_per_1M_voxels=dt / nb * 1e6, s_per_volume_brain_voxels=dt / len(vxs), brain_voxels_per_volume=nb / len(vxs),
                peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9,
                note=("base voxels only" if base_only else "brain voxels only") + ", includes host transfer of the predictions")


def diverged(run: str) -> list[str]:
    """README divergence criteria from logs/<run>.log: non-finite val loss; > 10 skipped non-finite batches in one epoch;
    val loss above epoch 1's at epoch >= 3 on two consecutive epochs."""
    import math
    import re
    why, skipped, vals = [], 0, []
    for ln in (ROOT / "logs" / f"{run}.log").read_text(encoding="utf-8", errors="ignore").splitlines():
        if "non-finite loss" in ln:
            skipped += 1
        if " EPOCH " in ln:
            g = dict(re.findall(r"(\w+)=([^\s]+)", ln))
            v = float(g.get("val_loss", "nan"))
            if not math.isfinite(v):
                why.append(f"epoch {g['epoch']}: non-finite val loss")
            if skipped > 10:
                why.append(f"epoch {g['epoch']}: {skipped} non-finite batches")
            skipped = 0
            vals.append(v)
    for e in range(3, len(vals)):          # epochs e and e+1 (1-based), both >= 3
        if vals[e - 1] > vals[0] and vals[e] > vals[0]:
            why.append(f"epochs {e}-{e + 1}: val loss above epoch 1's")
            break
    return why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--dry", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    cfg = config.load()
    base = ROOT / ("tmp/eval_dnn_bench_dry" if a.dry else "results/dnn_bench/eval")
    run = a.run
    out = base / run
    if ((out / "test_main_stats.npz").exists() or (out / "eval.json").exists()) and not a.dry:
        raise SystemExit("already evaluated: the test set is evaluated once per model")
    voxelwise = run in ("mlp3", "bayes3", "nlls3")
    if not voxelwise and not a.dry and not (MT.CK / run / "FINISHED").exists():
        raise SystemExit("run not finished")
    if not voxelwise and not a.dry:
        why = diverged(run)
        if why:
            (base / f"{run}_DIVERGED.json").parent.mkdir(parents=True, exist_ok=True)
            (base / f"{run}_DIVERGED.json").write_text(json.dumps(why, indent=1))
            print("DIVERGED, not tested:", "; ".join(why), flush=True)
            sys.exit(3)                    # halts the supervisor queue (README: rerun once at half LR)
    out.mkdir(parents=True, exist_ok=True)
    plds3 = list(ph.PHYS["pld3"])
    keep = None                                    # strata saved (None = all of evaluate.strata)
    if run == "mlp3":
        f, net = mlp_predictor()
        name, mc = "MLP-3", 0

        def predict(db, floored=False):
            return voxel_pred(f, db)
        params = sum(q.numel() for q in net.parameters())
    elif run == "bayes3":
        f = bayes_predictor()
        name, mc, params, keep = "Bayes-3", 0, 0, REPORT_STRATA

        def predict(db, floored=False):
            return voxel_pred(f, db, base_mask(db))
    elif run == "nlls3":
        nm_ = MT._nlls("NLLS-3", plds3)
        name, mc, params = "NLLS-3", 0, 0

        def predict(db, floored=False):
            return nm_.predict(es.model_inputs(SE.floored(db, 3) if floored else db, nm_.plds))
    else:
        m, mc = spatial_method(run, f"{run}_smoke" if a.dry else run)
        name = m.name

        def predict(db, floored=False):
            return m.predict(es.model_inputs(SE.floored(db, 3) if floored else db, m.plds))
        params = sum(q.numel() for q in m.net.parameters())
    man = json.loads((es.set_dir(cfg, "test_main") / "manifest.json").read_text())
    P = a.dry or man["n"]
    stats, strata, snr = None, None, np.zeros(P)
    cal = np.zeros((2, 4))
    p = 0
    t0 = time.time()
    torch.manual_seed(1234)
    for d in ([] if run == "nlls3" else es.iter_chunks(cfg, "test_main")):
        for b in range(d["cbf"].shape[0]):
            db = one(d, b)
            S = EVM.strata(db, plds3)
            if keep is not None:
                S = {k: S[k] for k in keep}
            if stats is None:
                strata = list(S)
                stats = np.zeros((2, P, len(strata), MX.NSTAT))
            snr[p] = float(db["snr"])
            o = predict(db)
            for ti, tgt in enumerate(("cbf", "att")):
                for si, sn in enumerate(strata):
                    stats[ti, p, si] = MX.suff(o[tgt].float(), db[tgt], S[sn])
                if mc:
                    z = ((db[tgt].float() - o[tgt].float()) / o[f"{tgt}_sd"].float().clamp(min=1e-6))[S["all"]].double()
                    cal[ti] += [z.numel(), float(z.sum()), float((z * z).sum()), float((z.abs() <= Z90).sum())]
            p += 1
            if p >= P:
                break
        del d
        if p >= P:
            break
        print(f"test_main {p}/{P} patches ({time.time() - t0:.0f} s)", flush=True)
    if run != "nlls3":
        np.savez_compressed(out / "test_main_stats.npz", names=np.array([name]), strata=np.array(strata), snr=snr, **{f"stats_{name}": stats})
        lk = [str(s) for s in np.load(ROOT / "results" / "lite2d_3" / "eval" / "test_main_stats.npz")["strata"]]
        assert strata == (lk if keep is None else list(keep))
    res = dict(run=run, name=name, patches=P, params=params, mc_passes=mc, test_main_time_s=time.time() - t0)
    if mc:
        res["mc_calibration"] = {}
        for ti, tg in enumerate(("CBF", "ATT")):
            n, s1, s2, c = cal[ti]
            mz = s1 / n
            res["mc_calibration"][tg] = dict(n=int(n), mean_z=mz, sd_z=float(np.sqrt(s2 / n - mz * mz)), cover90=c / n,
                                             note="z = (truth - MC mean) / MC SD, raw CBF")
    # test_snr_slab
    torch.manual_seed(1234)
    slab = {}
    for ln in sc.LEVEL_NAMES:
        dd = sc.DATA / "test_snr_slab" / ln.replace("-", "_")
        rows = []
        for d in SE.iter_dir(dd):
            for b in range(d["cbf"].shape[0]):
                if a.dry and len(rows) >= a.dry:
                    continue
                db = one(d, b)
                st = SE.slab_strata(db, None)
                o = predict(db, floored=True)
                if run == "bayes3":          # bayes3 predicts base voxels only; slab strata all / gm / wm are base subsets
                    assert bool((st["gm"] | st["wm"]).le(st["all"]).all())
                rows.append([[MX.suff(o[tg].float(), db[tg], st[s]) for s in ("all", "gm", "wm")] for tg in ("cbf", "att")])
        slab[f"{ln}|{name}"] = np.array(rows).transpose(1, 0, 2, 3)          # [2, P, 3, 9]
    np.savez_compressed(out / "test_snr_slab_stats.npz", **{k.replace("/", "~"): v for k, v in slab.items()})
    # timing
    xs = first_volumes(cfg)
    if run == "mlp3":
        res["timing"] = time_voxel(f, xs)
    elif run == "bayes3":
        res["timing"] = time_voxel(f, xs[:2], base_only=True)
    elif run == "nlls3":
        res["timing"] = time_spatial(nm_, xs[:5])
        res["timing"]["note"] = "Levenberg-Marquardt on brain voxels, first 5 volumes"
    else:
        res["timing"] = time_spatial(m, xs)
        res["timing"]["mc_passes"] = mc
    res["eval_time_s"] = time.time() - t0
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in res if k != "mc_calibration"}, indent=1))


if __name__ == "__main__":
    main()
