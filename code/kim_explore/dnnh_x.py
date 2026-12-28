"""kim-explore (EXPLORATORY): DNN-H per setting and seed (PREREG_EXPLORE.md 2.3).
DNN-H = voxel-wise two-MLP baseline (own implementation, s7 Experiment H) following the separate CBF/ATT network design of
Ishida et al. (JMRI 2023; NMR Biomed 2024); standardised targets after Mastropietro et al. (2022). Not a reproduction of a
published model. Architecture / loss / optimiser / early stopping: code/bench_h/dnnh_train.py (imported, not edited).

Training data: kira_sim.KiraSim with the frozen KIRA-NB-min simulator configuration (configs/kim_compare/kira_nbmin_f20_s1.yaml,
read only; SNR 2-30, N 1-8, lesions, partial volume, robust_share 0, patch 6x48x48) at the setting's PLDs; each patch's
curriculum phase drawn with the config's curriculum probabilities (train.sample_opts); patch seeds seed * 10^7 + i (KIRA's
per-patch formula); up to 2,000 random brain voxels per patch (numpy default_rng(seed)); 1,000,000 voxels.
Validation (early stopping): every brain voxel of data/eval/val (the 64 patches KIRA / H-CNN stop on), setting's PLDs.
Outputs: <KIRA_ROOT>/checkpoints/<run>/{best.pt, train.json, FINISHED}; results/kim_explore/dnnh/data/<run>_train.npz
(git-ignored); log <KIRA_ROOT>/logs/kim_explore/<run>.out.
Usage: python code/kim_explore/dnnh_x.py <run> [...]   (run = dnnh_all_s{1,2,3} | dnnh_p3_s{1,2,3})"""
import kx_common as KX  # noqa: I001  (envguard first)

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import dnnh_train as DT  # noqa: E402
import eval_sets as es  # noqa: E402
import kira_sim as ks  # noqa: E402
import train as TR  # noqa: E402

N_TRAIN, PER_PATCH, PHASES = 1_000_000, 2000, ("A", "B", "C")
DATA = KX.RES / "dnnh" / "data"
LOGD = KX.ROOT / "logs" / "kim_explore"


def make_train(cfg, plds, seed, log):
    sim = ks.KiraSim(cfg, shape=tuple(cfg["train"]["patch"]))
    cur = cfg["train"]["curriculum"]
    probs = np.array([cur["a"], cur["b"], cur["c"]], dtype=np.float64)
    rng = np.random.default_rng(seed)
    X, C, A, cnt = [], [], [], {p: 0 for p in PHASES}
    got, i, t0 = 0, 0, time.time()
    while got < N_TRAIN:
        phase = PHASES[int(rng.choice(3, p=probs / probs.sum()))]
        b = sim.sample(1, plds, TR.sample_opts(phase, cfg), seed=seed * 10**7 + i)
        i += 1
        cnt[phase] += 1
        brain = b["brain"][0].reshape(-1)
        idx = torch.nonzero(brain)[:, 0].cpu().numpy()
        k = min(PER_PATCH, N_TRAIN - got, idx.size)
        if k == 0:
            continue
        idx = np.sort(rng.choice(idx, size=k, replace=False))
        it = torch.as_tensor(idx, device=brain.device)
        m0 = b["m0"][0].reshape(-1)[it].clamp(min=1e-8)
        y = b["ybar"][0].reshape(len(plds), -1)[:, it] / m0[None]
        X.append(y.t().float().cpu().numpy())
        C.append(b["cbf"][0].reshape(-1)[it].float().cpu().numpy())
        A.append(b["att"][0].reshape(-1)[it].float().cpu().numpy())
        got += k
        if i % 100 == 0:
            log(f"  data: {got}/{N_TRAIN} voxels, {i} patches ({time.time() - t0:.0f} s)")
    d = dict(X=np.concatenate(X), cbf=np.concatenate(C), att=np.concatenate(A))
    return d, dict(patches=i, phases=cnt, seconds=time.time() - t0, seed0=seed * 10**7)


def make_val(setting):
    cfg = config.load()
    idx = KX.IDX[setting]
    X, C, A = [], [], []
    for d in es.iter_chunks(cfg, "val"):
        for b in range(d["cbf"].shape[0]):
            m = d["brain"][b].bool()
            m0 = d["m0"][b][m].float().clamp(min=1e-8)
            X.append((d["ybar"][b][:, m].float() / m0)[idx].t().cpu().numpy())
            C.append(d["cbf"][b][m].float().cpu().numpy())
            A.append(d["att"][b][m].float().cpu().numpy())
    return dict(X=np.concatenate(X), cbf=np.concatenate(C), att=np.concatenate(A))


def main(run):
    setting = KX.setting_of_run(run)
    k = int(run.rsplit("_s", 1)[1])
    seed = KX.SEEDS[k]
    plds = KX.SETTINGS[setting]
    out = KX.CK / run
    if (out / "FINISHED").exists():
        print(f"{run}: FINISHED, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    LOGD.mkdir(parents=True, exist_ok=True)
    lf = open(LOGD / f"{run}.out", "a", encoding="utf-8")

    def log(s):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
        print(line, flush=True)
        lf.write(line + "\n")
        lf.flush()
    log(f"run {run}: setting {setting}, plds {plds}, seed {seed}; {KX.DNNH_CITE}")
    cfg = config.load(str(KX.WT / "configs" / "kim_compare" / "kira_nbmin_f20_s1.yaml"))
    cfg["train"]["plds"] = "plds_base" if setting == "ALL" else "pld3"
    assert cfg["train"]["robust_share"] == 0.0 and list(cfg["sim"]["noise"]["snr"]) == [2.0, 30.0]
    t_all = time.time()
    dfile = DATA / f"{run}_train.npz"
    if dfile.exists():
        tr = dict(np.load(dfile))
        dmeta = json.loads((DATA / f"{run}_train.json").read_text())
    else:
        tr, dmeta = make_train(cfg, plds, seed, log)
        np.savez(dfile, **tr)
        (DATA / f"{run}_train.json").write_text(json.dumps(dmeta, indent=1))
    va = make_val(setting)
    log(f"data: train {tr['X'].shape} ({dmeta['patches']} patches, {dmeta['seconds']:.0f} s), val {va['X'].shape}")
    torch.manual_seed(seed)
    dev = "cuda"
    xm, xs = tr["X"].mean(0), tr["X"].std(0)
    norm = dict(X_mean=xm.tolist(), X_sd=xs.tolist())
    Xtr = torch.tensor((tr["X"] - xm) / xs, dtype=torch.float32, device=dev)
    Xva = torch.tensor((va["X"] - xm) / xs, dtype=torch.float32, device=dev)
    res, state = {}, {}
    for t in ("att", "cbf"):
        y, yv = tr[t].astype(np.float64), va[t].astype(np.float64)
        norm[t] = dict(mean=float(y.mean()), sd=float(y.std()), min=float(y.min()), max=float(y.max()))
        ytr = torch.tensor((y - y.mean()) / y.std(), dtype=torch.float32, device=dev)[:, None]
        yva = torch.tensor((yv - y.mean()) / y.std(), dtype=torch.float32, device=dev)[:, None]
        net = DT.mlp(*DT.ARCH[t], k=len(plds)).to(dev)
        log(f"training {t.upper()} net {DT.ARCH[t]}, params {sum(p.numel() for p in net.parameters())}")
        t0 = time.time()
        net, r = DT.train_one(net, Xtr, ytr, Xva, yva, log)
        r["seconds"] = time.time() - t0
        r["params"] = sum(p.numel() for p in net.parameters())
        state[t] = {kk: v.detach().cpu() for kk, v in net.state_dict().items()}
        res[t] = r
    torch.save(dict(cbf=state["cbf"], att=state["att"], norm=norm, plds=plds, run=run, seed=seed), out / "best.pt")
    m = KX.DNNHModel(run)
    pc, pa = m.voxels(torch.tensor(va["X"], device=dev))
    val = {t: dict(rmse=float(np.sqrt(np.mean((p.double().cpu().numpy() - va[t]) ** 2))),
                   mae=float(np.mean(np.abs(p.double().cpu().numpy() - va[t])))) for t, p in (("cbf", pc), ("att", pa))}
    info = dict(label="EXPLORATORY (post-hoc)", description=KX.DNNH_CITE, run=run, setting=setting, plds=plds, seed=seed,
                params=m.params, train_seconds=time.time() - t_all, data=dmeta, n_val_voxels=int(va["X"].shape[0]),
                val_metrics_all_brain_voxels=val, best_sha256=common.sha256_file(out / "best.pt"),
                **{f"{t}_net": {kk: v for kk, v in r.items() if kk != "history"} for t, r in res.items()},
                history={t: r["history"] for t, r in res.items()})
    (out / "train.json").write_text(json.dumps(info, indent=1))
    (out / "FINISHED").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"finished {run}: val CBF MAE {val['cbf']['mae']:.3f} ATT MAE {val['att']['mae']:.4f}; "
        f"{info['train_seconds']:.0f} s; params {m.params}")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        main(r)
