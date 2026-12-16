"""Train KIRA-Lite (urgent job) on KIRA's own signal benchmark, PLD3, from an experiment folder's config.yaml. Resumable.
Usage: python experiments/litecode/lite_train.py experiments/E120_lite [--smoke] [--max-epochs N]

Data and schedule = KIRA-S (ks_train / configs/signal/signal.yaml): 2,000,000 training truths, noise redrawn every epoch
(SNR 90 % log-U 2-60, 5 % 60-200, 5 % noise-free; N 1-8; background suppression 0.85-0.98), AdamW 3e-4, warm-up 5,
cosine over 200 epochs, batch 1024, CUDA-graph step, sigma_hat floor 1e-4 ||y|| (the model pools sigma_hat itself),
descriptor N = 4 (as E78). Selection / early stopping on the val RMSE in z-units in the SNR bands ~10 and ~20; divergence
rule v3. Loss (lite_losses): beta-NLL (beta 1) on the ATT and log-CBF mixtures + 0.2 regime CE + 0.1 aux log sigma +
0.1 re-synthesis (clip 10 sigma) on truth-target samples.
distill: true (L1) -> every batch = 50 % distillation-set signals (data/distill_pld3: fixed noise, Bayes targets; loss
1.0 x distillation term only) + 50 % fresh-noise signals (truth targets); steps per epoch unchanged.
Outputs: train.log, history.csv, ckpt/ (fp16 weights + separate optimiser files, best.pt)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_model as LM  # noqa: I001  (envguard first via sig_common)

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import common  # noqa: E402
import diskguard  # noqa: E402
import lite_losses as LL  # noqa: E402
import physics as ph  # noqa: E402
import sig_common as sc  # noqa: E402
import sig_train as ST  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
CFG: dict = {}
G: dict = {}
BANDS = {"10": (8.5, 11.5), "20": (17.0, 23.5)}
BKEYS = ("lc_mean", "lc_var", "att_mean", "att_var")
DISTILL_DIR = sc.DATA.parent / "distill_pld3"


def draw(cbf, att, plds, scfg, ref, g):
    """ks_train.draw (same random stream) plus the true noise SD of ybar (sigma_pwi / sqrt N; 0 if noise-free)."""
    M = cbf.numel()
    dev = cbf.device
    lo, hi = scfg["train_snr"]
    snr = ST._logu(lo, hi, M, g, dev)
    u = torch.rand(M, generator=g, device=dev)
    p0, p1 = scfg["train_noise_free_share"], scfg["train_high_snr_share"]
    snr = torch.where((u >= p0) & (u < p0 + p1), ST._logu(*scfg["train_high_snr"], M, g, dev), snr)
    snr = torch.where(u < p0, torch.full_like(snr, float("inf")), snr)
    n_lo, n_hi = scfg["train_n_avg"]
    n = torch.randint(n_lo, n_hi + 1, (M,), generator=g, device=dev)
    bs = 0.85 + 0.13 * torch.rand(M, generator=g, device=dev)
    clean = ph.buxton(cbf[:, None], att[:, None], plds[None])
    sp = ref / snr
    yb, sg = sc.noisy(clean, sp, n, bs, g, nmax=n_hi, sync_free=True)
    sp_norm = sp.clamp(min=ref / scfg["resynth_sigma_floor_snr"])
    return yb, sg, sp_norm, sp / n.float().sqrt(), n.float(), snr


def lite_loss(net, y, s, plds, cbf, att, sp, sig_true, lam, n_d=0, b=None):
    """Truth-target terms on samples n_d: ; distillation term on samples :n_d (b = Bayes targets for those)."""
    o = net(y, sc.floor_sig(y, s, CFG["sig_med_floor"]), plds, n_avg=4.0)
    ot = {k: v[n_d:] for k, v in o.items()} if n_d else o
    ct, at_ = cbf[n_d:], att[n_d:]
    reg = sc.regime(at_, G["plds_list"])
    tt = LL.truth_terms(ot, ct, at_, reg, CFG["beta_nll"])
    terms = dict(att_nll=tt["att_nll"].mean(), cbf_nll=tt["cbf_nll"].mean(), regime=tt["regime"].mean())
    e2, m = LL.aux_term(ot, sig_true[n_d:])
    terms["aux"] = (e2 * m).sum() / m.sum().clamp(min=1.0)
    yhat = net.resynth(ot, G["wr"])
    yc = ph.buxton(ct[:, None], at_[:, None], G["wr"][None])
    r = ((yhat - yc) / sp[n_d:, None]).clamp(-G["clip"], G["clip"])
    terms["resynth"] = (r ** 2).sum(1).mean()
    loss = terms["att_nll"] + terms["cbf_nll"] + lam["regime"] * terms["regime"] + lam["aux"] * terms["aux"] \
        + lam["resynth"] * terms["resynth"]
    if n_d:
        od = {k: v[:n_d] for k, v in o.items()}
        terms["distill"] = LL.distill_terms(od, b, G["sd_lc"], G["sd_att"]).mean()
        loss = loss + lam["distill"] * terms["distill"]
    return loss, terms, o


def build_graph(net, opt, B, n_d, plds, lam, dev, lr_base, skips):
    st = dict(y=torch.full((B, 3), 5e-3, device=dev), s=torch.full((B, 3), 1e-3, device=dev),
              sp=torch.full((B,), 1e-3, device=dev), sig_true=torch.full((B,), 5e-4, device=dev),
              cbf=torch.full((B,), 50.0, device=dev), att=torch.full((B,), 1.5, device=dev))
    bst = {k: torch.full((n_d,), 1.0 if k.startswith("att") else 0.1, device=dev) for k in BKEYS} if n_d else None
    params = list(net.parameters())

    def step():
        loss, _, _ = lite_loss(net, st["y"], st["s"], plds, st["cbf"], st["att"], st["sp"], st["sig_true"], lam, n_d, bst)
        loss.backward()
        tn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        ok = torch.isfinite(tn) & torch.isfinite(loss)
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.grad.copy_(torch.where(ok, p.grad, torch.zeros_like(p.grad)))
            for gp in opt.param_groups:
                gp["lr"].copy_(lr_base * ok.float())
            skips.add_((~ok).float())
            saved = [(v, v.clone()) for p in params for v in opt.state[p].values() if torch.is_tensor(v)]
        opt.step()
        with torch.no_grad():
            for v, old in saved:
                v.copy_(torch.where(ok, v, old))
        return loss

    p0 = [p.detach().clone() for p in params]
    lr0 = [gp["lr"].clone() for gp in opt.param_groups]
    sk0 = skips.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            step()
    torch.cuda.current_stream().wait_stream(side)
    with torch.no_grad():
        for p, q in zip(params, p0):
            p.copy_(q)
        for p in params:
            for v in opt.state[p].values():
                v.zero_()
        for gp, l0 in zip(opt.param_groups, lr0):
            gp["lr"].copy_(l0)
        skips.copy_(sk0)
    opt.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = step()
    return graph, st, bst, loss


@torch.no_grad()
def validate(net, val, plds, lam, ref):
    net.eval()
    tot, n = 0.0, 0
    acc = {b: [0.0, 0.0, 0.0, 0.0, 0] for b in ["all", *BANDS]}
    for a in range(0, val["cbf"].numel(), 50_000):
        sl = slice(a, a + 50_000)
        y, s = sc.inputs(val["ybar6"][sl], val["sig6"][sl], 3, med_frac=0.0)
        cbf, att, snr = val["cbf"][sl], val["att"][sl], val["snr"][sl]
        loss, _, o = lite_loss(net, y, s, plds, cbf, att, ref / snr, ref / snr / 2.0, lam)
        tot += float(loss) * cbf.numel()
        n += cbf.numel()
        pc, pa = o["cbf"].float(), o["att"].float()
        for b in acc:
            m = torch.ones_like(snr, dtype=torch.bool) if b == "all" else (snr >= BANDS[b][0]) & (snr < BANDS[b][1])
            d = acc[b]
            d[0] += float(((pc - cbf) ** 2)[m].sum())
            d[1] += float((pc - cbf).abs()[m].sum())
            d[2] += float(((pa - att) ** 2)[m].sum())
            d[3] += float((pa - att).abs()[m].sum())
            d[4] += int(m.sum())
    net.train()
    out = dict(val_loss=tot / n)
    for b, (c2, c1, a2, a1, kk) in acc.items():
        out.update({f"{b}_cbf_rmse": math.sqrt(c2 / kk), f"{b}_cbf_mae": c1 / kk, f"{b}_att_rmse": math.sqrt(a2 / kk), f"{b}_att_mae": a1 / kk})
    out["sel"] = sum(out[f"{b}_cbf_rmse"] / G["sd_cbf"] + out[f"{b}_att_rmse"] / G["sd_att"] for b in BANDS) / (2 * len(BANDS))
    return out


def load_distill(dev):
    man = json.loads((DISTILL_DIR / "manifest.json").read_text())
    z = {}
    for f in man["files"]:
        with np.load(DISTILL_DIR / f) as d:
            for k in d.files:
                z.setdefault(k, []).append(d[k])
    z = {k: torch.from_numpy(np.concatenate(v)).to(dev).float() for k, v in z.items()}
    return z, man


def get_log(d):
    lg = logging.getLogger(f"lite_{d.name}")
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(message)s")
        for p in (d / "train.log", sc.LOGS / f"lite_{d.name}.log"):
            h = logging.FileHandler(p, encoding="utf-8")
            h.setFormatter(fmt)
            lg.addHandler(h)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        lg.addHandler(sh)
    return lg.info


def make_net(cfg):
    return LM.KiraLite(**cfg.get("model", {}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    d = Path(a.exp_dir).resolve()
    CFG.update(yaml.safe_load((d / "config.yaml").read_text()))
    scfg = sc.cfg_signal()
    for kk in ("lr", "weight_decay", "batch", "epochs", "warmup_epochs", "patience", "min_rel_improve", "min_epochs", "seed",
               "train_snr", "train_noise_free_share", "train_high_snr", "train_high_snr_share", "train_n_avg",
               "resynth_clip_sigma", "resynth_sigma_floor_snr"):
        CFG.setdefault(kk, scfg[kk])
    CFG.setdefault("sig_med_floor", 0.0)
    CFG.setdefault("beta_nll", 1.0)
    lam = {**dict(regime=0.2, aux=0.1, resynth=0.1, distill=1.0), **CFG.get("lam", {})}
    ck = d / ("ckpt_smoke" if a.smoke else "ckpt")
    ck.mkdir(parents=True, exist_ok=True)
    log = get_log(d) if not a.smoke else print
    if (ck / "FINISHED").exists() or (d / "FAILED").exists():
        log("already finished / failed")
        return
    diskguard.check("lite train start")
    free = diskguard.free_space().d_gb
    if free < 20:
        log(f"D: has {free:.1f} GB free (< 20 GB): stop")
        raise SystemExit(3)
    torch.manual_seed(CFG["seed"])
    dev = "cuda"
    tr = ST.load_train(dev)
    val = sc.load_signal_set("val", dev)
    ref = sc.snr_ref()
    plds = torch.tensor(sc.plds_of(3), device=dev)
    G.update(plds_list=sc.plds_of(3), wr=torch.tensor(ST.resynth_plds(3), device=dev), clip=float(CFG["resynth_clip_sigma"]),
             sd_cbf=float(tr["cbf"].std()), sd_att=float(tr["att"].std()), sd_lc=float(torch.log1p(tr["cbf"].clamp(min=0)).std()))
    net = make_net(CFG).to(dev)
    Bt, M = CFG["batch"], tr["cbf"].numel()
    n_d = Bt // 2 if CFG.get("distill") else 0
    if n_d:
        dz, dman = load_distill(dev)
        Md = dz["cbf"].numel()
    spe = M // Bt
    E = CFG["epochs"]
    total = E * spe
    warm = max(1, round(CFG["warmup_epochs"] * spe))
    lr0 = torch.tensor(CFG["lr"], device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=CFG["weight_decay"], fused=True, capturable=True)
    lr_at = lambda st: (st + 1) / warm if st < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (st - warm) / max(1, total - warm))))  # noqa: E731
    lr_base = torch.tensor(CFG["lr"], device=dev)
    skips = torch.zeros((), device=dev)
    sched = ST.Sched(opt, lr_at, CFG["lr"], target=lr_base)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    state = dict(epoch=0, step=0, signals=0, best=float("inf"), best_epoch=0, bad_epochs=0, rising=0, history=[], train_time_s=0.0)
    last = common.latest_ckpt(ck)
    if last is not None:
        dd = common.load_weights(net, last)
        state = dd["state"]
        o = torch.load(last.with_name(last.stem + "_opt.pt"), map_location=dev, weights_only=False)
        net.load_state_dict(o["master"])
        opt.load_state_dict(o["opt"])
        for gp in opt.param_groups:
            gp["lr"] = torch.as_tensor(gp["lr"], dtype=torch.float32, device=dev).clone()
        sched.load_state_dict(o["sched"])
        log(f"resumed from {last.name}")
    elif not a.smoke:
        common.write_meta(ck, dict(config=CFG))
    rep = LM.param_report(net)
    log(f"{CFG['id']} {CFG['name']}: KIRA-Lite PLD3, params {rep}, {M:,} truths, {spe} steps/epoch, early stop (patience "
        f"{CFG['patience']}), lam {lam}, beta_nll {CFG['beta_nll']}, distill {bool(n_d)}"
        + (f" ({Md:,} signals, {dman.get('sha256_all', '')[:12]})" if n_d else "") + f", seed {CFG['seed']}, D: free {free:.0f} GB")
    graph, gst, bst, gloss = build_graph(net, opt, Bt, n_d, plds, lam, dev, lr_base, skips)
    hist_p = d / "history.csv"
    max_ep = min(E, a.max_epochs or E)
    nf = Bt - n_d
    while state["epoch"] < max_ep:
        t0 = time.time()
        ep = state["epoch"]
        g = torch.Generator(device=dev).manual_seed(CFG["seed"] * 1000 + ep)
        perm = torch.randperm(M, generator=g, device=dev)
        if n_d:
            gd = torch.Generator(device=dev).manual_seed(CFG["seed"] * 3001 + ep)
            nrep = math.ceil(spe * n_d / Md)
            dperm = torch.cat([torch.randperm(Md, generator=gd, device=dev) for _ in range(nrep)])
        run_loss, nl = 0.0, 0
        for st in range(spe):
            idx = perm[st * nf:(st + 1) * nf] if n_d else perm[st * Bt:(st + 1) * Bt]
            cbf, att = tr["cbf"][idx], tr["att"][idx]
            y, s, sp, sgt, n, snr = draw(cbf, att, plds, CFG, ref, g)
            if n_d:
                di = dperm[st * n_d:(st + 1) * n_d]
                y = torch.cat([dz["y"][di], y])
                s = torch.cat([dz["s"][di], s])
                sp = torch.cat([dz["sp_norm"][di], sp])
                sgt = torch.cat([dz["sig_true"][di], sgt])
                cbf = torch.cat([dz["cbf"][di], cbf])
                att = torch.cat([dz["att"][di], att])
                for k_ in BKEYS:
                    bst[k_].copy_(dz[k_][di])
            for k_, v_ in (("y", y), ("s", s), ("sp", sp), ("sig_true", sgt), ("cbf", cbf), ("att", att)):
                gst[k_].copy_(v_)
            graph.replay()
            sched.step()
            if st % 50 == 0:
                run_loss += float(gloss.detach())
                nl += 1
            state["step"] += 1
            if a.smoke and st == 20:
                break
        if a.smoke:
            v = validate(net, val, plds, lam, ref)
            print(json.dumps(dict(smoke="ok", loss=run_loss / max(nl, 1), skipped=int(skips.item()), epoch_s=time.time() - t0, **v)))
            return
        state["signals"] += spe * Bt
        n_skip = int(skips.item())
        skips.zero_()
        v = validate(net, val, plds, lam, ref)
        vl = v["val_loss"]
        dt = time.time() - t0
        state["train_time_s"] += dt
        state["epoch"] += 1
        crit = v["sel"]
        improved = (not math.isfinite(state["best"])) or crit < state["best"] - CFG["min_rel_improve"] * abs(state["best"])
        hv = [r["val_loss"] for r in state["history"]] + [vl]
        ma = [sum(hv[max(0, i - 4):i + 1]) / len(hv[max(0, i - 4):i + 1]) for i in range(len(hv))]
        up = len(ma) > 1 and state["epoch"] > CFG["warmup_epochs"] and ma[-1] > ma[-2] + CFG["min_rel_improve"] * abs(ma[-2])
        state["rising"] = state["rising"] + 1 if up else 0
        state["sel_min"] = min(state.get("sel_min", float("inf")), crit)
        if improved:
            state["best"], state["best_epoch"], state["bad_epochs"] = crit, state["epoch"], 0
        else:
            state["bad_epochs"] += 1
        row = dict(epoch=state["epoch"], train_loss=run_loss / max(nl, 1), lr=sched.get_last_lr()[0], time_s=dt, skipped_steps=n_skip, **v)
        state["history"].append(row)
        new = not hist_p.exists()
        with hist_p.open("a", newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(row))
            if new:
                wcsv.writeheader()
            wcsv.writerow(row)
        log(f"EPOCH epoch={state['epoch']} time_s={dt:.1f} train_loss={row['train_loss']:.4g} val_loss={vl:.5g} "
            f"all cbf_rmse={v['all_cbf_rmse']:.4f} att_rmse={v['all_att_rmse']:.4f} | val10 cbf_rmse={v['10_cbf_rmse']:.4f} "
            f"att_rmse={v['10_att_rmse']:.4f} | val20 cbf_rmse={v['20_cbf_rmse']:.4f} att_rmse={v['20_att_rmse']:.4f} | "
            f"sel={crit:.5f} best_epoch={state['best_epoch']} bad={state['bad_epochs']} rising={state['rising']} skipped={n_skip}")
        common.save_ckpt(ck, state["epoch"], net, opt, sched, scaler, state, best=improved)
        why = None
        if not math.isfinite(vl):
            why = "non-finite validation loss"
        elif n_skip > 0.01 * spe:
            why = f"{n_skip} skipped steps (> 1 %)"
        elif state["epoch"] > 1 and vl > state["history"][0]["val_loss"]:
            why = "validation loss above its epoch-1 value"
        elif state["rising"] >= 3 and crit > 1.05 * state["sel_min"]:
            why = "5-epoch mean val loss rose 3 epochs in a row and val RMSE (z) > 1.05 x its best"
        if why:
            log(f"FAILED (divergence rule v3): {why} at epoch {state['epoch']}; best epoch {state['best_epoch']} kept")
            (d / "FAILED").write_text(json.dumps(dict(reason=why, epoch=state["epoch"], best_epoch=state["best_epoch"])))
            common.write_meta(ck, dict(config=CFG), extra=dict(epochs_run=state["epoch"], stop="failed: " + why,
                              best_epoch=state["best_epoch"], train_time_s=state["train_time_s"], params=rep["total"]), end=True)
            return
        if state["bad_epochs"] >= CFG["patience"] and state["epoch"] >= CFG["min_epochs"]:
            log(f"early stop at epoch {state['epoch']} (best epoch {state['best_epoch']})")
            break
    stopped = state["bad_epochs"] >= CFG["patience"] and state["epoch"] >= CFG["min_epochs"]
    if state["epoch"] >= max_ep and a.max_epochs is None or stopped:
        stop = "early stop" if stopped else "max epochs"
        common.write_meta(ck, dict(config=CFG), extra=dict(epochs_run=state["epoch"], stop=stop, best_epoch=state["best_epoch"],
                          training_signals=state["signals"], train_time_s=state["train_time_s"], params=rep["total"]), end=True)
        common.finish_run(ck)
        log(f"finished: {state['epoch']} epochs ({stop}), best epoch {state['best_epoch']}, {state['train_time_s'] / 60:.1f} min")


if __name__ == "__main__":
    main()
