"""Train one benchmark signal experiment (KIRA-S or MLP) from its folder's config.yaml. Resumable.
Usage: python experiments/bmcode/bm_train.py experiments/E01_kiras_bm [--smoke] [--max-epochs N]
Outputs in the experiment folder: train.log, history.csv, ckpt/ (fp16 weights + separate optimiser files, best.pt).
Divergence: non-finite val loss, > 1 % skipped steps in an epoch, or val loss rising (by > min_rel_improve) 3 epochs
in a row -> FAILED marker, exit 0 (the queue continues; the experiment is reported as failed)."""
import bmlib as BL  # noqa: I001  (envguard first)

import argparse
import csv
import json
import logging
import math
import sys
import time

import torch

import common
import diskguard
import losses as L
import sig_common as sc
import sig_model as SM
import sig_train as ST

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
CFG: dict = {}
W: dict = {}


def bm_kiras_loss(net, y, s, plds, cbf, att, sp, lam, wd):
    o = net(y, s, plds, n_avg=float(CFG.get("n_avg", 2.0)))
    mask = torch.ones_like(att, dtype=torch.bool)
    wmask = mask
    if "band_w" in W:                     # E18: ATT-band weights on the ATT / CBF NLL (weighted mean)
        wmask = W["band_w"][BL.band_t(att)]
    reg = sc.regime(att, BL.PLDS)
    terms = dict(att_nll=L.att_nll(o, att, wmask), cbf_nll=L.cbf_nll(o, cbf, wmask), router=L.router_ce(o, reg, mask))
    loss = terms["att_nll"] + terms["cbf_nll"] + lam["router"] * terms["router"]
    if CFG.get("lin_cbf_lambda", 0) > 0:  # E15: linear-scale CBF term
        terms["lin_cbf"] = (((o["cbf"].float() - cbf) / 50.0) ** 2).mean()
        loss = loss + CFG["lin_cbf_lambda"] * terms["lin_cbf"]
    if lam.get("resynth", 0) > 0:
        w = W["resynth"][None]
        yhat = BL.bm_signal_t(o["cbf"][:, None].float(), o["att"][:, None].float(), w)
        yc = BL.bm_signal_t(cbf[:, None], att[:, None], w)
        r = ((yhat - yc) / sp[:, None]).clamp(-CFG["resynth_clip_sigma"], CFG["resynth_clip_sigma"])
        terms["resynth"] = (r ** 2).sum(1).mean()
        loss = loss + lam["resynth"] * terms["resynth"]
    return loss, terms, o


Z_SD = dict(cbf=28.863540649414062, att=0.7214386463165283)     # training-target SDs (= the DNN's standardisation)


def sel_metric(v: dict) -> float:
    """Mean of val CBF/ATT RMSE at SNR 10 and 15, each divided by the target SD (z-units)."""
    return (v["snr10_cbf_rmse"] / Z_SD["cbf"] + v["snr15_cbf_rmse"] / Z_SD["cbf"]
            + v["snr10_att_rmse"] / Z_SD["att"] + v["snr15_att_rmse"] / Z_SD["att"]) / 4


def make_net(cfg: dict):
    if cfg["model"] == "kiras":
        return SM.KiraS(width=cfg.get("width", 64), blocks=cfg.get("blocks", 4), r_bound=cfg.get("r_bound"),
                        log_tokens=cfg.get("log_tokens", False))
    if cfg["model"] == "mlp":
        return SM.MLP(4, hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 4))
    raise ValueError(cfg["model"])


@torch.no_grad()
def validate(net, val, fn, plds, lam):
    net.eval()
    tot, n = 0.0, 0
    sums = {}
    for a in range(0, val["X"].shape[0], 50_000):
        sl = slice(a, a + 50_000)
        y, s = BL.to_inputs(val["X"][sl], CFG, val["snr"][sl])
        cbf, att, snr = val["cbf"][sl], val["att"][sl], val["snr"][sl]
        sp = BL.resynth_norm(snr, CFG["resynth_sigma_floor_snr"])
        loss, _, o = fn(net, y, s, plds, cbf, att, sp, lam, None)
        pc = BL.point_cbf(o, CFG.get("point_cbf", "median")).clamp(0, 100)
        pa = o["att"].clamp(0.5, 3.0)
        tot += float(loss) * cbf.numel()
        n += cbf.numel()
        for tag, m in (("all", torch.ones_like(snr, dtype=torch.bool)), ("snr10", snr == 10), ("snr15", snr == 15)):
            d = sums.setdefault(tag, [0.0, 0.0, 0.0, 0.0, 0])
            d[0] += float(((pc - cbf) ** 2)[m].sum())
            d[1] += float((pc - cbf).abs()[m].sum())
            d[2] += float(((pa - att) ** 2)[m].sum())
            d[3] += float((pa - att).abs()[m].sum())
            d[4] += int(m.sum())
    net.train()
    out = dict(val_loss=tot / n)
    for tag, (c2, c1, a2, a1, k) in sums.items():
        out.update({f"{tag}_cbf_rmse": math.sqrt(c2 / k), f"{tag}_cbf_mae": c1 / k,
                    f"{tag}_att_rmse": math.sqrt(a2 / k), f"{tag}_att_mae": a1 / k})
    return out


def get_log(d):
    lg = logging.getLogger(f"bm_{d.name}")
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(message)s")
        for p in (d / "train.log", sc.LOGS / f"bm_{d.name}.log"):
            h = logging.FileHandler(p, encoding="utf-8")
            h.setFormatter(fmt)
            lg.addHandler(h)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        lg.addHandler(sh)
    return lg.info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="20 steps + one validation in a scratch folder, then exit")
    ap.add_argument("--eager", action="store_true")
    a = ap.parse_args()
    d = BL.Path(a.exp_dir).resolve()
    CFG.update(BL.load_cfg(d / "config.yaml"))
    ck = d / ("ckpt_smoke" if a.smoke else "ckpt")
    ck.mkdir(parents=True, exist_ok=True)
    log = get_log(d) if not a.smoke else print
    if (ck / "FINISHED").exists() or (d / "FAILED").exists():
        log("already finished / failed")
        return
    diskguard.check("bm train start")
    free = diskguard.free_space().d_gb
    if free < 20:
        log(f"D: has {free:.1f} GB free (< 20 GB): stop")
        raise SystemExit(3)
    torch.manual_seed(CFG["seed"])
    dev = "cuda"
    tr = BL.load_set("train", dev)
    if CFG.get("data_mult", 1) > 1:       # E12: the DNN's set + (mult - 1) further 1M sets from the same generator
        ex = [BL.extra_train(i, dev) for i in range(1, CFG["data_mult"])]
        tr = {k: torch.cat([tr[k]] + [e[k] for e in ex]) for k in tr}
    if CFG.get("data", "fixed") == "fixed_snr":   # E13: same truths, one fixed noise draw with another SNR distribution
        tr = BL.renoise(tr["cbf"], tr["att"], CFG["snr_dist"], seed=CFG["seed"] + 7)
    val = BL.load_set("val", dev)
    plds = torch.tensor(BL.PLDS, device=dev)
    W["resynth"] = torch.tensor(BL.resynth_plds(CFG.get("resynth", "restricted")), device=dev)
    if CFG.get("band_weights"):
        p = torch.bincount(BL.band_t(tr["att"]), minlength=3).float() / tr["att"].numel()
        W["band_w"] = (p.max() / p).clamp(max=3.0)
    net = make_net(CFG).to(dev)
    if CFG["model"] == "mlp":
        t = torch.stack([tr["att"], torch.log1p(tr["cbf"].clamp(min=0))], 1)
        net.tmean.copy_(t.mean(0))
        net.tstd.copy_(t.std(0))
    fn = bm_kiras_loss if CFG["model"] == "kiras" else ST.mlp_loss
    lam = CFG.get("lam", {})
    Bt, M = CFG["batch"], tr["X"].shape[0]
    spe = M // Bt
    E = CFG["epochs"]
    total = E * spe
    warm = max(1, round(CFG["warmup_epochs"] * spe))
    use_graph = CFG.get("cuda_graph", True) and not a.eager
    lr0 = torch.tensor(CFG["lr"], device=dev) if use_graph else CFG["lr"]
    opt = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=CFG["weight_decay"], fused=True, capturable=use_graph)
    lr_at = lambda st: (st + 1) / warm if st < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (st - warm) / max(1, total - warm))))  # noqa: E731
    lr_base = torch.tensor(CFG["lr"], device=dev)
    skips = torch.zeros((), device=dev)
    sched = ST.Sched(opt, lr_at, CFG["lr"], target=lr_base if use_graph else None)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    state = dict(epoch=0, step=0, signals=0, best=float("inf"), best_epoch=0, bad_epochs=0, rising=0, history=[], train_time_s=0.0)
    last = common.latest_ckpt(ck)
    if last is not None:
        dd = common.load_weights(net, last)
        state = dd["state"]
        o = torch.load(last.with_name(last.stem + "_opt.pt"), map_location=dev, weights_only=False)
        net.load_state_dict(o["master"])
        opt.load_state_dict(o["opt"])
        if use_graph:
            for gp in opt.param_groups:
                gp["lr"] = torch.as_tensor(gp["lr"], dtype=torch.float32, device=dev).clone()
        sched.load_state_dict(o["sched"])
        log(f"resumed from {last.name}")
    elif not a.smoke:
        common.write_meta(ck, dict(config=CFG))
    log(f"{CFG['id']} {CFG['name']}: model {CFG['model']}, params {SM.n_params(net)}, train {M:,} ({CFG.get('data', 'fixed')}), "
        f"batch {Bt}, {spe} steps/epoch, max {E} epochs, warm-up {warm} steps, sigma_mode {CFG.get('sigma_mode', 'const')}, "
        f"resynth PLDs {[round(w, 3) for w in W['resynth'].tolist()]}, band weights {W['band_w'].tolist() if 'band_w' in W else None}, "
        f"D: free {free:.0f} GB")
    graph = None
    if use_graph:
        graph, gst, gloss = ST.build_graph(net, opt, fn, Bt, 4, plds, lam, None, dev, lr_base, skips)
    hist_p = d / "history.csv"
    while state["epoch"] < min(E, a.max_epochs or E):
        t0 = time.time()
        ep = state["epoch"]
        g = torch.Generator(device=dev).manual_seed(CFG["seed"] * 1000 + ep)
        if CFG.get("data", "fixed") == "online":       # fresh draws from the same generator every epoch
            import numpy as np
            Xn, Yn, sn = BL.B.generate_data(M, np.random.default_rng(CFG["seed"] * 1000 + ep))
            tr = dict(X=torch.from_numpy(Xn).to(dev), cbf=torch.from_numpy(Yn[:, 0]).to(dev),
                      att=torch.from_numpy(Yn[:, 1]).to(dev), snr=torch.from_numpy(sn).to(dev).float())
        perm = torch.randperm(M, generator=g, device=dev)
        run_loss, nl = 0.0, 0
        for st in range(spe):
            idx = perm[st * Bt:(st + 1) * Bt]
            cbf, att, snr = tr["cbf"][idx], tr["att"][idx], tr["snr"][idx]
            y, s = BL.to_inputs(tr["X"][idx], CFG, snr)
            sp = BL.resynth_norm(snr, CFG["resynth_sigma_floor_snr"])
            if graph is not None:
                for k_, v_ in (("y", y), ("s", s), ("sp", sp), ("cbf", cbf), ("att", att)):
                    gst[k_].copy_(v_)
                graph.replay()
                loss = gloss
            else:
                loss, _, _ = fn(net, y, s, plds, cbf, att, sp, lam, None)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                tn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if torch.isfinite(tn) and torch.isfinite(loss):
                    opt.step()
                else:
                    skips += 1
            sched.step()
            if st % 50 == 0:
                run_loss += float(loss.detach())
                nl += 1
            state["step"] += 1
            if a.smoke and st == 20:
                break
        if a.smoke:
            v = validate(net, val, fn, plds, lam)
            print(json.dumps(dict(smoke="ok", loss=run_loss / max(nl, 1), skipped=int(skips.item()), **v)))
            return
        state["signals"] += spe * Bt
        n_skip = int(skips.item())
        skips.zero_()
        v = validate(net, val, fn, plds, lam)
        vl = v["val_loss"]
        v["sel"] = sel_metric(v)
        dt = time.time() - t0
        state["train_time_s"] += dt
        state["epoch"] += 1
        best = state["best"]
        crit = v["sel"] if CFG.get("select") == "rmse_z" else vl      # rmse_z: checkpoint + early stop on val RMSE (z-units)
        improved = (not math.isfinite(best)) or crit < best - CFG["min_rel_improve"] * abs(best)
        if CFG.get("divergence_rule") == "v3":                       # rise counter on the 5-epoch moving average, after warm-up
            hv = [r["val_loss"] for r in state["history"]] + [vl]
            ma = [sum(hv[max(0, i - 4):i + 1]) / len(hv[max(0, i - 4):i + 1]) for i in range(len(hv))]
            up = len(ma) > 1 and state["epoch"] > CFG["warmup_epochs"] and ma[-1] > ma[-2] + CFG["min_rel_improve"] * abs(ma[-2])
            state["rising"] = state["rising"] + 1 if up else 0
        else:
            prev = state["history"][-1]["val_loss"] if state["history"] else None
            state["rising"] = state["rising"] + 1 if prev is not None and vl > prev + CFG["min_rel_improve"] * abs(prev) else 0
        state["sel_min"] = min(state.get("sel_min", float("inf")), v["sel"])
        if improved:
            state["best"], state["best_epoch"], state["bad_epochs"] = crit, state["epoch"], 0
        else:
            state["bad_epochs"] += 1
        row = dict(epoch=state["epoch"], train_loss=run_loss / max(nl, 1), lr=sched.get_last_lr()[0], time_s=dt,
                   skipped_steps=n_skip, **v)
        state["history"].append(row)
        new = not hist_p.exists()
        with hist_p.open("a", newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(row))
            if new:
                wcsv.writeheader()
            wcsv.writerow(row)
        log(f"EPOCH epoch={state['epoch']} time_s={dt:.1f} train_loss={row['train_loss']:.4g} val_loss={vl:.5g} "
            f"val10 cbf_rmse={v['snr10_cbf_rmse']:.4f} att_rmse={v['snr10_att_rmse']:.4f} | val15 cbf_rmse={v['snr15_cbf_rmse']:.4f} "
            f"att_rmse={v['snr15_att_rmse']:.4f} | best_epoch={state['best_epoch']} bad={state['bad_epochs']} "
            f"rising={state['rising']} skipped={n_skip} sel={v['sel']:.5f}")
        common.save_ckpt(ck, state["epoch"], net, opt, sched, scaler, state, best=improved)
        why = None
        if not math.isfinite(vl):
            why = "non-finite validation loss"
        elif n_skip > 0.01 * spe:
            why = f"{n_skip} skipped steps (> 1 %)"
        elif CFG.get("divergence_rule") == "v3":
            vl1 = state["history"][0]["val_loss"]
            if state["epoch"] > 1 and vl > vl1:
                why = "validation loss above its epoch-1 value"
            elif state["rising"] >= 3 and v["sel"] > 1.05 * state["sel_min"]:
                why = "5-epoch mean val loss rose 3 epochs in a row and val RMSE (z) > 1.05 x its best"
        elif CFG.get("divergence_rule") != "v3" and state["rising"] >= 3 and (CFG.get("divergence_margin") is None       # default: literal rule
                                       or vl - state["best"] > CFG["divergence_margin"] * max(abs(state["best"]), 1.0)):
            why = "validation loss rose 3 epochs in a row" + ("" if CFG.get("divergence_margin") is None
                                                               else f" and is > {CFG['divergence_margin']:g} x max(|best|, 1) above the best")
        if why:
            log(f"FAILED (divergence rule): {why} at epoch {state['epoch']}; best epoch {state['best_epoch']} kept")
            (d / "FAILED").write_text(json.dumps(dict(reason=why, epoch=state["epoch"], best_epoch=state["best_epoch"])))
            common.write_meta(ck, dict(config=CFG), extra=dict(epochs_run=state["epoch"], stop="failed: " + why,
                              best_epoch=state["best_epoch"], train_time_s=state["train_time_s"], params=SM.n_params(net)), end=True)
            return
        if state["bad_epochs"] >= CFG["patience"] and state["epoch"] >= CFG.get("min_epochs", 0):
            log(f"early stop at epoch {state['epoch']} (best epoch {state['best_epoch']})")
            break
    stopped = state["bad_epochs"] >= CFG["patience"] and state["epoch"] >= CFG.get("min_epochs", 0)
    if state["epoch"] >= min(E, a.max_epochs or E) or stopped:
        stop = "early stop" if stopped else "max epochs"
        common.write_meta(ck, dict(config=CFG), extra=dict(epochs_run=state["epoch"], stop=stop, best_epoch=state["best_epoch"],
                          training_signals=state["signals"], train_time_s=state["train_time_s"], params=SM.n_params(net)), end=True)
        common.finish_run(ck)
        log(f"finished: {state['epoch']} epochs ({stop}), best epoch {state['best_epoch']}, {state['train_time_s'] / 60:.1f} min")


if __name__ == "__main__":
    main()
