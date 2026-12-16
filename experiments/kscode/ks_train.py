"""Train one Stage-2/3 experiment on KIRA's own signal benchmark (PLD3 by default) from its folder's config.yaml.
Resumable. Usage: python experiments/kscode/ks_train.py experiments/E20_ref_ks [--smoke] [--max-epochs N]

Data and schedule = the kiras3 run (configs/signal/signal.yaml): 2,000,000 training truths, noise redrawn every epoch
(SNR 90 % log-U 2-60, 5 % 60-200, 5 % noise-free; N 1-8; background suppression 0.85-0.98), AdamW 3e-4, warm-up 5,
cosine over 200 epochs, batch 1024, seed 4321, val = data/signal/val (200k, N = 4, SNR log-U 2-60).
Fix flags (Stage 1): sigma_hat floor 0.1 x median (training and validation inputs), bounded r (b = 2), true per-signal N
in the descriptor, re-synthesis at the acquired + dense PLDs >= the first acquired PLD (the signal default).
Selection (user, 2026-12-15): best checkpoint and early stopping on val RMSE in z-units = mean of CBF / ATT RMSE in the
val SNR bands ~10 ([8.5, 11.5)) and ~20 ([17, 23.5)), each / the training-truth SD. Divergence rule v3 as bm_train.
budget_epochs: N -> fixed budget (exactly N epochs, no early stop; best checkpoint still selected on val) [Stage 3].
Stage B (CBF-gap job, E7x) flags, all off by default:
  sel_strata: all     -> selection / early stopping on the RMSE-z of the whole val set (SNR 2-60) instead of the bands
  sigma_pool: true    -> sigma_hat_k <- sqrt(mean_k sigma_hat_k^2) (after the floors), training, validation and test [E71a]
  abl.cbf_mix         -> mixture NLL on log(CBF + 1) for the CBF head [E73]
  extra_train: [name] -> extra truth pools (data/signal/<name>) appended to the 2M training truths [E75]
  epoch_size: n       -> an 'epoch' is n signals (default: one pass over the truths), so the schedule in steps is kept
Lite/loss job Part A (E80-E85) flags, all off by default (off = the original code path, bit-identical); need abl.cbf_mix:
  beta_nll: b         -> beta-NLL: per-sample NLL x sg(mixture variance)^b / batch mean, CBF and ATT [E80 b 0.5, E81 b 1]
  split_mv: true      -> point path (mixture means) trained by MSE on z-scored linear CBF and ATT; variances / weights by the
                         NLL with the means detached (model abl split_mv detaches the means inside the variances) [E82]
  crps: true          -> closed-form mixture CRPS (z-scored: ATT / sd_att, log(CBF + 1) / sd_lc) instead of the NLL [E83]
  snr_balance: true   -> every per-sample loss term x w(SNR) equalising the training-SNR decades (mean 1) [E84]
Outputs: train.log, history.csv, ckpt/ (fp16 weights + separate optimiser files, best.pt)."""
import ks_model as KM  # noqa: I001  (envguard first)

import argparse
import csv
import json
import logging
import math
import sys
import time

import torch
import torch.nn.functional as F
import yaml

import common
import diskguard
import losses as L
import physics as ph
import sig_common as sc
import sig_train as ST
import ks_losses as KL

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
CFG: dict = {}
G: dict = {}
BANDS = {"10": (8.5, 11.5), "20": (17.0, 23.5)}


def pool_sig(s):
    """[E71a] one pooled sigma_hat per signal: sqrt(mean over its PLDs of sigma_hat^2), broadcast to every PLD."""
    return torch.sqrt((s.float() ** 2).mean(1, keepdim=True)).expand_as(s).contiguous()


def in_sig(s):
    return pool_sig(s) if CFG.get("sigma_pool") else s


def mix_nll(o, cbf):
    """[E73] NLL of log(CBF + 1) under the 2-component Gaussian mixture."""
    t = torch.log1p(cbf.float().clamp(min=0))[:, None]
    lp = -0.5 * (L.LOG2PI + torch.log(o["mix_v"]) + (t - o["mix_m"]) ** 2 / o["mix_v"]) + torch.log_softmax(o["mix_logit"], 1)
    return -torch.logsumexp(lp, 1).mean()


def draw(cbf, att, plds, scfg, ref, g, med):
    """sig_train.draw_noise with the per-signal N returned and the sigma_hat median floor applied."""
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
    return yb, in_sig(sc.floor_sig(yb, sg, med)), sp_norm, n.float(), snr


def part_a() -> bool:
    return bool(CFG.get("beta_nll", 0) or CFG.get("split_mv") or CFG.get("crps") or CFG.get("snr_balance"))


def ks_loss_a(o, cbf, att, sp, w, lam, reg, net):
    """Part-A loss (E80-E85): the E78 terms computed per sample, with beta-NLL / split / CRPS / SNR weights."""
    red = (lambda x: x.mean()) if w is None else (lambda x: (x * w).mean())
    pi, mu, lv = o["pi"], o["mu"], o["logvar"]
    mm, vv, lg = o["mix_m"], o["mix_v"], o["mix_logit"]
    pw = torch.softmax(lg, 1)
    split = CFG.get("split_mv", False)
    mu_n, mm_n = (mu.detach(), mm.detach()) if split else (mu, mm)
    if CFG.get("crps"):
        sa, sl = G["sd_att"], G["sd_lc"]
        att_t = KL.crps_gmm(att.float() / sa, pi, mu_n / sa, lv.exp() / sa ** 2)
        cbf_t = KL.crps_gmm(torch.log1p(cbf.float().clamp(min=0)) / sl, pw, mm_n / sl, vv / sl ** 2)
    else:
        att_t = KL.att_nll_ps(pi, mu_n, lv, att)
        cbf_t = KL.cbf_mix_nll_ps(mm_n, vv, lg, cbf)
    b = CFG.get("beta_nll", 0)
    if b:
        att_t = att_t * KL.beta_w(o["att_var"], b)
        cbf_t = cbf_t * KL.beta_w(KL.mix_moments(pw, mm, vv)[1], b)
    terms = dict(att_nll=red(att_t), cbf_nll=red(cbf_t))
    loss = terms["att_nll"] + terms["cbf_nll"]
    if split:
        att_pt = (pi.detach() * mu).sum(1)
        cbf_pt = (pw.detach() * (torch.exp((mm + 0.5 * vv.detach()).clamp(max=8.0)) - 1.0)).sum(1)
        terms["att_mse"] = red(((att_pt - att) / G["sd_att"]) ** 2)
        terms["cbf_mse"] = red(((cbf_pt - cbf) / G["sd_cbf"]) ** 2)
        loss = loss + terms["att_mse"] + terms["cbf_mse"]
    if CFG.get("lin_cbf_lambda", 0) > 0:
        terms["lin_cbf"] = red(((o["cbf"].float() - cbf) / 50.0) ** 2)
        loss = loss + CFG["lin_cbf_lambda"] * terms["lin_cbf"]
    terms["router"] = red(F.cross_entropy(o["router_logits"].float(), reg.long(), reduction="none"))
    loss = loss + lam["router"] * terms["router"]
    if lam["resynth"] > 0:
        yhat = net.resynth(o, G["wr"])
        yc = ph.buxton(cbf[:, None], att[:, None], G["wr"][None])
        r = ((yhat.float() - yc) / sp[:, None]).clamp(-G["clip"], G["clip"])
        terms["resynth"] = red((r ** 2).sum(1))
        loss = loss + lam["resynth"] * terms["resynth"]
    return loss, terms


def ks_loss(net, y, s, plds, cbf, att, sp, n, lam, w=None, force_a=False):
    o = net(y, s, plds, n_avg=n if CFG.get("true_n", True) else 4.0)
    mask = torch.ones_like(att, dtype=torch.bool)
    reg = sc.regime(att, G["plds_list"])
    if part_a() or force_a:                     # [E80-E85] (force_a: tests only)
        assert CFG.get("abl", {}).get("cbf_mix"), "Part-A losses need abl.cbf_mix"
        loss, terms = ks_loss_a(o, cbf, att, sp, w if CFG.get("snr_balance") else None, lam, reg, net)
        return loss, terms, o
    if CFG.get("mse_loss"):                     # [E41] plain MSE on z-scored ATT and log(CBF + 1)
        terms = dict(att_mse=(((o["att"] - att) / G["sd_att"]) ** 2).mean(),
                     cbf_mse=(((F.softplus(o["log_cbf"]) - torch.log1p(cbf.clamp(min=0))) / G["sd_lc"]) ** 2).mean())
        loss = terms["att_mse"] + terms["cbf_mse"]
    else:
        terms = dict(att_nll=L.att_nll(o, att, mask),
                     cbf_nll=mix_nll(o, cbf) if CFG.get("abl", {}).get("cbf_mix") else L.cbf_nll(o, cbf, mask))
        loss = terms["att_nll"] + terms["cbf_nll"]
    if CFG.get("lin_cbf_lambda", 0) > 0:        # Stage-1 E15a carry-over: linear-scale CBF term (as bm_train)
        terms["lin_cbf"] = (((o["cbf"].float() - cbf) / 50.0) ** 2).mean()
        loss = loss + CFG["lin_cbf_lambda"] * terms["lin_cbf"]
    terms["router"] = L.router_ce(o, reg, mask)
    loss = loss + lam["router"] * terms["router"]
    if lam["resynth"] > 0:
        yhat = net.resynth(o, G["wr"])
        yc = ph.buxton(cbf[:, None], att[:, None], G["wr"][None])
        r = ((yhat.float() - yc) / sp[:, None]).clamp(-G["clip"], G["clip"])
        terms["resynth"] = (r ** 2).sum(1).mean()
        loss = loss + lam["resynth"] * terms["resynth"]
    return loss, terms, o


def build_graph(net, opt, B, k, plds, lam, dev, lr_base, skips):
    """sig_train.build_graph with the per-signal N as an extra static input."""
    st = dict(y=torch.full((B, k), 5e-3, device=dev), s=torch.full((B, k), 1e-3, device=dev),
              sp=torch.full((B,), 1e-3, device=dev), cbf=torch.full((B,), 50.0, device=dev),
              att=torch.full((B,), 1.5, device=dev), n=torch.full((B,), 4.0, device=dev), w=torch.ones(B, device=dev))
    params = list(net.parameters())

    def step():
        loss, _, _ = ks_loss(net, st["y"], st["s"], plds, st["cbf"], st["att"], st["sp"], st["n"], lam, w=st["w"])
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
    return graph, st, loss


@torch.no_grad()
def validate(net, val, plds, k, lam, ref):
    net.eval()
    tot, n = 0.0, 0
    acc = {b: [0.0, 0.0, 0.0, 0.0, 0] for b in ["all", *BANDS]}
    for a in range(0, val["cbf"].numel(), 50_000):
        sl = slice(a, a + 50_000)
        y, s = sc.inputs(val["ybar6"][sl], val["sig6"][sl], k, med_frac=CFG["sig_med_floor"])
        s = in_sig(s)
        cbf, att, snr = val["cbf"][sl], val["att"][sl], val["snr"][sl]
        nn_ = torch.full_like(cbf, 4.0)
        wv = KL.snr_decade_weights(snr, CFG) if CFG.get("snr_balance") else None
        loss, _, o = ks_loss(net, y, s, plds, cbf, att, ref / snr, nn_, lam, w=wv)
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
    sb = ["all"] if CFG.get("sel_strata") == "all" else list(BANDS)
    out["sel"] = sum(out[f"{b}_cbf_rmse"] / G["sd_cbf"] + out[f"{b}_att_rmse"] / G["sd_att"] for b in sb) / (2 * len(sb))
    return out


def get_log(d):
    lg = logging.getLogger(f"ks_{d.name}")
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(message)s")
        for p in (d / "train.log", sc.LOGS / f"ks_{d.name}.log"):
            h = logging.FileHandler(p, encoding="utf-8")
            h.setFormatter(fmt)
            lg.addHandler(h)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        lg.addHandler(sh)
    return lg.info


def make_net(cfg):
    abl = dict(cfg.get("abl", {}))
    if cfg.get("split_mv"):                               # [E82] means detached inside the variances
        abl["split_mv"] = True
    return KM.KiraSX(abl=abl, k=cfg["k"], width=cfg.get("width", 64), blocks=cfg.get("blocks", 4),
                     r_bound=cfg.get("r_bound"), log_tokens=cfg.get("log_tokens", False),
                     **{kk: cfg[kk] for kk in ("tok_d", "tok_layers", "tok_nf", "exp_hidden", "g_hidden") if kk in cfg})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from pathlib import Path
    d = Path(a.exp_dir).resolve()
    CFG.update(yaml.safe_load((d / "config.yaml").read_text()))
    scfg = sc.cfg_signal()
    for kk in ("lr", "weight_decay", "batch", "epochs", "warmup_epochs", "patience", "min_rel_improve", "min_epochs", "seed",
               "train_snr", "train_noise_free_share", "train_high_snr", "train_high_snr_share", "train_n_avg",
               "resynth_clip_sigma", "resynth_sigma_floor_snr"):
        CFG.setdefault(kk, scfg[kk])
    lam = dict(scfg["lam"], **CFG.get("lam", {}))
    ck = d / ("ckpt_smoke" if a.smoke else "ckpt")
    ck.mkdir(parents=True, exist_ok=True)
    log = get_log(d) if not a.smoke else print
    if (ck / "FINISHED").exists() or (d / "FAILED").exists():
        log("already finished / failed")
        return
    diskguard.check("ks train start")
    free = diskguard.free_space().d_gb
    if free < 20:
        log(f"D: has {free:.1f} GB free (< 20 GB): stop")
        raise SystemExit(3)
    torch.manual_seed(CFG["seed"])
    dev = "cuda"
    k = CFG["k"]
    tr = ST.load_train(dev)
    for nm in CFG.get("extra_train", []):                 # [E75] extra truth pools
        d2 = sc.DATA / nm
        man2 = json.loads((d2 / "manifest.json").read_text())
        import numpy as np
        for kk in ("cbf", "att"):
            xs = [np.load(d2 / f)[kk] for f in sorted(man2["files"])]
            tr[kk] = torch.cat([tr[kk], torch.from_numpy(np.concatenate(xs)).to(dev).float()])
    val = sc.load_signal_set("val", dev)
    ref = sc.snr_ref()
    plds = torch.tensor(sc.plds_of(k), device=dev)
    G.update(plds_list=sc.plds_of(k), wr=torch.tensor(ST.resynth_plds(k), device=dev), clip=float(CFG["resynth_clip_sigma"]),
             sd_cbf=float(tr["cbf"].std()), sd_att=float(tr["att"].std()), sd_lc=float(torch.log1p(tr["cbf"].clamp(min=0)).std()))
    net = make_net(CFG).to(dev)
    Bt, M = CFG["batch"], tr["cbf"].numel()
    spe = (CFG["epoch_size"] if CFG.get("epoch_size") else M) // Bt
    E = CFG["epochs"]
    budget = CFG.get("budget_epochs")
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
    nparams = sum(p.numel() for p in net.parameters())
    log(f"{CFG['id']} {CFG['name']}: K={k}, abl {CFG.get('abl', {})}, params {nparams}, {M:,} truths, {spe} steps/epoch, "
        f"{'budget ' + str(budget) + ' epochs' if budget else 'early stop (patience ' + str(CFG['patience']) + ')'}, lam {lam}, "
        f"mse_loss {CFG.get('mse_loss', False)}, sel {CFG.get('sel_strata', 'bands')}, sigma_pool {CFG.get('sigma_pool', False)}, "
        f"lin_cbf {CFG.get('lin_cbf_lambda', 0)}, part A {dict(beta_nll=CFG.get('beta_nll', 0), split_mv=CFG.get('split_mv', False), crps=CFG.get('crps', False), snr_balance=CFG.get('snr_balance', False))}, D: free {free:.0f} GB")
    graph, gst, gloss = build_graph(net, opt, Bt, k, plds, lam, dev, lr_base, skips)
    hist_p = d / "history.csv"
    max_ep = min(E, budget or E, a.max_epochs or E)
    while state["epoch"] < max_ep:
        t0 = time.time()
        ep = state["epoch"]
        g = torch.Generator(device=dev).manual_seed(CFG["seed"] * 1000 + ep)
        if CFG.get("epoch_size"):                         # [E75] fixed steps per epoch; a pass over the truths spans epochs
            off = ep * spe * Bt
            q, r0 = divmod(off, M)
            pg = torch.Generator(device=dev).manual_seed(CFG["seed"] * 7919 + q)
            perm = torch.randperm(M, generator=pg, device=dev)
            if r0 + spe * Bt > M:
                pg2 = torch.Generator(device=dev).manual_seed(CFG["seed"] * 7919 + q + 1)
                perm = torch.cat([perm, torch.randperm(M, generator=pg2, device=dev)])
            perm = perm[r0:]
        else:
            perm = torch.randperm(M, generator=g, device=dev)
        run_loss, nl = 0.0, 0
        for st in range(spe):
            idx = perm[st * Bt:(st + 1) * Bt]
            cbf, att = tr["cbf"][idx], tr["att"][idx]
            y, s, sp, n, snr = draw(cbf, att, plds, CFG, ref, g, CFG["sig_med_floor"])
            for k_, v_ in (("y", y), ("s", s), ("sp", sp), ("cbf", cbf), ("att", att), ("n", n)):
                gst[k_].copy_(v_)
            if CFG.get("snr_balance"):                    # [E84]
                gst["w"].copy_(KL.snr_decade_weights(snr, CFG))
            graph.replay()
            sched.step()
            if st % 50 == 0:
                run_loss += float(gloss.detach())
                nl += 1
            state["step"] += 1
            if a.smoke and st == 20:
                break
        if a.smoke:
            v = validate(net, val, plds, k, lam, ref)
            print(json.dumps(dict(smoke="ok", loss=run_loss / max(nl, 1), skipped=int(skips.item()), **v)))
            return
        state["signals"] += spe * Bt
        n_skip = int(skips.item())
        skips.zero_()
        v = validate(net, val, plds, k, lam, ref)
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
            f"val10 cbf_rmse={v['10_cbf_rmse']:.4f} att_rmse={v['10_att_rmse']:.4f} | val20 cbf_rmse={v['20_cbf_rmse']:.4f} "
            f"att_rmse={v['20_att_rmse']:.4f} | sel={crit:.5f} best_epoch={state['best_epoch']} bad={state['bad_epochs']} "
            f"rising={state['rising']} skipped={n_skip}")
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
                              best_epoch=state["best_epoch"], train_time_s=state["train_time_s"], params=nparams), end=True)
            return
        if not budget and state["bad_epochs"] >= CFG["patience"] and state["epoch"] >= CFG["min_epochs"]:
            log(f"early stop at epoch {state['epoch']} (best epoch {state['best_epoch']})")
            break
    stopped = not budget and state["bad_epochs"] >= CFG["patience"] and state["epoch"] >= CFG["min_epochs"]
    if state["epoch"] >= max_ep and a.max_epochs is None or stopped:
        stop = "early stop" if stopped else ("fixed budget" if budget else "max epochs")
        common.write_meta(ck, dict(config=CFG), extra=dict(epochs_run=state["epoch"], stop=stop, best_epoch=state["best_epoch"],
                          training_signals=state["signals"], train_time_s=state["train_time_s"], params=nparams), end=True)
        common.finish_run(ck)
        log(f"finished: {state['epoch']} epochs ({stop}), best epoch {state['best_epoch']}, {state['train_time_s'] / 60:.1f} min")


if __name__ == "__main__":
    main()
