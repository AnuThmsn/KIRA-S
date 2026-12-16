"""KIRA-Lite-2D test evaluation (once; docs/KIRA-Lite-2D_Prompt.md section 6). New script: evaluate.py / sig_eval.py unchanged.
test_main (300 patches, evaluate.strata: brain voxels with GM or WM fraction >= 0.5, GM / WM, ATT bands, ...), inputs as
evaluate.py (eval_sets.model_inputs). Live methods (per-patch sufficient statistics, metrics.suff):
  LK2D        checkpoints/lite2d_3/best.pt (AMP fp16 as methods._kira)
  kira3_fix   checkpoints/kira3_fix/best.pt (recomputed; must equal results/kira3_fix/eval/test_main_stats.npz 'KIRA-3')
  KIRA-S3, E78 (3 seeds), KIRA-Lite L0 (3 seeds): signal models on every brain voxel (dM/M0 = ybar / voxel M0, PLD3, sigma
              floor 0.1 x median), as test_voxels (e7_eval.voxel_set); scored on the same strata.
Saved comparators (same 300 patches, read by the report): kira3_final, KIRA-6 (kira6_final), KIRA-6-2D, NLLS-3
(results/eval/test_main_stats.npz). test_snr_slab (30 patches x 6 levels, sig_eval.floored inputs): LK2D and kira3_fix.
Also: calibration (SD of z, 90 % Gaussian coverage; CBF on log(CBF + 1) moments, ATT with att_sd), inference time per
24 x 64 x 64 test volume and per 1M voxels, peak inference VRAM.
Usage: python code/eval_lite2d.py [--run lite2d_3] -> results/<run>/eval/ (refuses if already evaluated)"""
import envguard  # noqa: F401  (must be first)

import sys
from pathlib import Path

ROOT = envguard.KIRA_ROOT
for p in (ROOT / "code" / "signal", ROOT / "experiments" / "e7code", ROOT / "experiments" / "litecode", ROOT / "experiments" / "kscode"):
    sys.path.insert(0, str(p))
import sig_common as sc  # noqa: E402,I001

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import e7_eval as EV  # noqa: E402
import e7lib as E  # noqa: E402
import eval_sets as es  # noqa: E402
import evaluate as EVM  # noqa: E402
import losses as L  # noqa: E402
import methods as MT  # noqa: E402
import metrics as MX  # noqa: E402
import model_lite2d as LK  # noqa: E402
import physics as ph  # noqa: E402
import sig_eval as SE  # noqa: E402

Z90 = 1.6448536269514722
SIGNAL = (("KIRA-S3", "old"), ("E78_s1", "E78_combined"), ("E78_s2", "E78_s2"), ("E78_s3", "E78_s3"),
          ("L0_s1", "E120_lite"), ("L0_s2", "E120_lite_s2"), ("L0_s3", "E120_lite_s3"))


def lk2d_method(run: str, ckpt: str | None = None) -> MT.Method:
    cfg = config.load(str(ROOT / "configs" / f"{run}.yaml"))
    net = LK.KiraLite2D(cfg).cuda().eval()
    common.load_weights(net, MT.CK / (ckpt or run) / "best.pt")

    @torch.no_grad()
    def pred(x: dict) -> dict:
        with torch.autocast("cuda", dtype=torch.float16):
            o = net(x)
        m1, v1 = L.log1p_cbf_moments(o)
        return dict(cbf=o["cbf"].float(), att=o["att"].float(), att_sd=o["att_var"].float().sqrt(), l1p_mu=m1, l1p_sd=v1.sqrt(), o=o)
    return MT.Method("LK2D", list(ph.PHYS["pld3"]), pred, "kira", net)


def signal_predictors():
    import lite_eval as LE
    out = {}
    for nm, src in SIGNAL:
        if src == "old":
            out[nm] = EV.old_predictor(3)
        elif nm.startswith("E78"):
            out[nm] = E.predictor(E.EXP / src)[0]
        else:
            d = E.EXP / src
            out[nm] = LE.lite_predictor(d, E.load_cfg(d))[0]
    return out


def calib_acc(acc, o, db, mask):
    t_c, t_a = torch.log1p(db["cbf"].float().clamp(min=0)), db["att"].float()
    for tg, z in (("CBF", (t_c - o["l1p_mu"]) / o["l1p_sd"]), ("ATT", (t_a - o["att"]) / o["att_sd"])):
        z = z[mask].double()
        a = acc.setdefault(tg, np.zeros(4))
        a += [z.numel(), float(z.sum()), float((z * z).sum()), float((z.abs() <= Z90).sum())]


def calib_out(acc):
    r = {}
    for tg, (n, s1, s2, c) in acc.items():
        m = s1 / n
        r[tg] = dict(n=int(n), mean_z=m, sd_z=float(np.sqrt(s2 / n - m * m)), cover90=c / n)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lite2d_3")
    ap.add_argument("--dry", type=int, default=0, help="code check only: N patches, smoke checkpoint, output tmp/")
    a = ap.parse_args()
    out = ROOT / "results" / a.run / "eval"
    if a.dry:
        out = ROOT / "tmp" / "eval_lite2d_dry"
        MT.CK = MT.CK  # smoke checkpoint dir below
    if (out / "test_main_stats.npz").exists() and not a.dry:
        raise SystemExit("already evaluated: the test set is evaluated once per model")
    if not a.dry and not (MT.CK / a.run / "FINISHED").exists():
        raise SystemExit("run not finished")
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    cfg = config.load()
    plds3 = list(ph.PHYS["pld3"])
    lk = lk2d_method(a.run, ckpt=f"{a.run}_smoke" if a.dry else a.run)
    k3 = MT._kira("kira3_fix", "kira3_fix.yaml", "kira3_fix/best.pt")
    spatial = [lk, k3]
    sig = signal_predictors()
    names = [m.name for m in spatial] + list(sig)
    man = json.loads((es.set_dir(cfg, "test_main") / "manifest.json").read_text())
    P = a.dry or man["n"]
    stats, strata, snr = None, None, np.zeros(P)
    cal = {m.name: {} for m in spatial}
    p = 0
    t0 = time.time()
    for d in es.iter_chunks(cfg, "test_main"):
        Bc = d["cbf"].shape[0]
        for b in range(Bc):
            db = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}
            S = EVM.strata(db, plds3)
            if stats is None:
                strata = list(S)
                stats = {n: np.zeros((2, P, len(strata), MX.NSTAT)) for n in names}
            snr[p] = float(db["snr"])
            for m in spatial:
                o = m.predict(es.model_inputs(db, m.plds))
                for ti, tgt in enumerate(("cbf", "att")):
                    for si, sn in enumerate(strata):
                        stats[m.name][ti, p, si] = MX.suff(o[tgt].float(), db[tgt], S[sn])
                calib_acc(cal[m.name], o, db, S["all"])
            brain = db["brain"][0]
            m0 = db["m0"][0][brain].clamp(min=1e-8)
            vx = dict(ybar6=(db["ybar"][0][:, brain] / m0).t().contiguous(), sig6=(db["sig"][0][:, brain] / m0).t().contiguous(),
                      cbf=db["cbf"][0][brain])
            for nm, f in sig.items():
                c, at = f(vx)
                pc, pa = torch.zeros_like(db["cbf"][0]), torch.zeros_like(db["att"][0])
                pc[brain] = torch.as_tensor(c, dtype=pc.dtype, device=pc.device)
                pa[brain] = torch.as_tensor(at, dtype=pa.dtype, device=pa.device)
                for si, sn in enumerate(strata):
                    stats[nm][0, p, si] = MX.suff(pc[None], db["cbf"], S[sn])
                    stats[nm][1, p, si] = MX.suff(pa[None], db["att"], S[sn])
            p += 1
            if p >= P:
                break
        del d
        if p >= P:
            break
        print(f"test_main {p}/{P} patches ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(out / "test_main_stats.npz", names=np.array(names), strata=np.array(strata), snr=snr,
                        **{f"stats_{n}": v for n, v in stats.items()})
    res = dict(run=a.run, patches=P, calibration={n: calib_out(c) for n, c in cal.items()})
    # consistency: recomputed kira3_fix vs the saved kira3_fix evaluation
    z = np.load(ROOT / "results" / "kira3_fix" / "eval" / "test_main_stats.npz")
    saved = z["stats_KIRA-3"][:, :P]
    assert [str(s) for s in z["strata"]] == strata
    r_new, r_old = MX.from_suff(stats["kira3_fix"][:, :, 0].sum(1)), MX.from_suff(saved[:, :, 0].sum(1))
    res["kira3_fix_check"] = dict(rmse_recomputed=r_new["rmse"].tolist(), rmse_saved=r_old["rmse"].tolist(),
                                  max_rel_diff=float(np.max(np.abs(r_new["rmse"] / r_old["rmse"] - 1))))
    # test_snr_slab: LK2D and kira3_fix
    slab = {}
    for ln in sc.LEVEL_NAMES:
        dd = sc.DATA / "test_snr_slab" / ln.replace("-", "_")
        rows = {m.name: [] for m in spatial}
        for d in SE.iter_dir(dd):
            Bc = d["cbf"].shape[0]
            for b in range(Bc):
                db = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bc else v) for k, v in d.items()}
                st = SE.slab_strata(db, None)
                for m in spatial:
                    if a.dry and len(rows[m.name]) >= a.dry:
                        continue
                    o = m.predict(es.model_inputs(SE.floored(db, 3), m.plds))
                    rows[m.name].append([[MX.suff(o[tg].float(), db[tg], st[s]) for s in ("all", "gm", "wm")] for tg in ("cbf", "att")])
        for n, v in rows.items():
            slab[f"{ln}|{n}"] = np.array(v).transpose(1, 0, 2, 3)          # [2, P, 3, 9]
    np.savez_compressed(out / "test_snr_slab_stats.npz", **{k.replace("/", "~"): v for k, v in slab.items()})
    # timing and VRAM (first 20 test_main patches; GPU otherwise idle)
    tim = {}
    dd = next(es.iter_chunks(cfg, "test_main"))
    xs = []
    for d in [dd] + [next(es.iter_chunks(cfg, "test_main"))]:
        for b in range(d["cbf"].shape[0]):
            xs.append({k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == d["cbf"].shape[0] else v) for k, v in d.items()})
    xs = xs[:20]
    nvox = int(np.prod(xs[0]["cbf"].shape[1:]))
    for m in spatial:
        xi = [es.model_inputs(db, m.plds) for db in xs]
        m.predict(xi[0])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        for x in xi:
            m.predict(x)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t1) / len(xi)
        tim[m.name] = dict(s_per_volume=dt, volume=list(xs[0]["cbf"].shape[1:]), s_per_1M_voxels=dt / nvox * 1e6,
                           peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9,
                           params=sum(q.numel() for q in m.net.parameters()))
    for nm in ("L0_s1", "KIRA-S3"):
        vxs = []
        for db in xs:
            brain = db["brain"][0]
            m0 = db["m0"][0][brain].clamp(min=1e-8)
            vxs.append(dict(ybar6=(db["ybar"][0][:, brain] / m0).t().contiguous(), sig6=(db["sig"][0][:, brain] / m0).t().contiguous(),
                            cbf=db["cbf"][0][brain]))
        sig[nm](vxs[0])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for v in vxs:
            sig[nm](v)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        nb = sum(int(v["cbf"].numel()) for v in vxs)
        tim[nm] = dict(s_per_1M_voxels=dt / nb * 1e6, s_per_volume_brain_voxels=dt / len(vxs), brain_voxels_per_volume=nb / len(vxs),
                       note="signal model: brain voxels only, includes host transfer of the predictions")
    res["timing"] = tim
    res["eval_time_s"] = time.time() - t0
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("kira3_fix_check", "timing", "calibration")}, indent=1))


if __name__ == "__main__":
    main()
