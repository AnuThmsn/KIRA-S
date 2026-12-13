"""Train one signal model (KIRA-S3/6 or MLP-3/6). Resumable; noise redrawn every epoch unless freeze_noise.
Usage: python signal/sig_train.py kiras6|kiras3|mlp6|mlp3 [--max-epochs N] [--bench]"""
import sig_common as sc  # noqa: I001

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import common
import diskguard
import losses as L
import physics as ph
import sig_model as SM

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
PLD_LIST = {3: sc.PLD3, 6: sc.PLD6}     # python lists: no GPU->CPU sync per step
RS = dict(clip=10.0, w={})              # re-synthesis settings, filled from the config in main()


def resynth_plds(k: int) -> list[float]:
    """Acquired PLDs + dense PLDs >= the first acquired PLD (no penalty where the protocol has no information)."""
    acq = sc.plds_of(k)
    return sorted(set(acq) | {w for w in ph.PHYS["dense_plds"] if w >= min(acq)})


def load_train(dev: str = "cuda") -> dict:
    d = sc.DATA / "train"
    man = json.loads((d / "manifest.json").read_text())
    parts = {}
    for f in sorted(man["files"]):
        with np.load(d / f) as z:
            for k in ("cbf", "att"):
                parts.setdefault(k, []).append(z[k])
    return {k: torch.from_numpy(np.concatenate(v)).to(dev).float() for k, v in parts.items()}


def _logu(lo, hi, M, g, dev):
    return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(M, generator=g, device=dev))


def draw_noise(cbf, att, plds, scfg, ref, g):
    """Training noise: 90 % SNR log-uniform 2-60, 5 % SNR 60-200, 5 % noise-free (sigma_hat then at the floor).
    Returns ybar, floored sigma_hat and the re-synthesis normaliser sigma_pwi (noise-free: sigma at SNR 200)."""
    M = cbf.numel()
    dev = cbf.device
    lo, hi = scfg["train_snr"]
    snr = _logu(lo, hi, M, g, dev)
    u = torch.rand(M, generator=g, device=dev)
    p0, p1 = scfg.get("train_noise_free_share", 0.0), scfg.get("train_high_snr_share", 0.0)
    if p1 > 0:
        snr = torch.where((u >= p0) & (u < p0 + p1), _logu(*scfg["train_high_snr"], M, g, dev), snr)
    if p0 > 0:
        snr = torch.where(u < p0, torch.full_like(snr, float("inf")), snr)
    n_lo, n_hi = scfg["train_n_avg"]
    n = torch.randint(n_lo, n_hi + 1, (M,), generator=g, device=dev)
    bs = 0.85 + 0.13 * torch.rand(M, generator=g, device=dev)
    clean = ph.buxton(cbf[:, None], att[:, None], plds[None])
    sp = ref / snr
    yb, sg = sc.noisy(clean, sp, n, bs, g, nmax=n_hi, sync_free=True)
    sp_norm = sp.clamp(min=ref / scfg.get("resynth_sigma_floor_snr", 200))
    return yb, sc.floor_sig(yb, sg), sp_norm


def kiras_loss(net, y, s, plds, cbf, att, sp, lam, wd):
    o = net(y, s, plds)
    mask = torch.ones_like(att, dtype=torch.bool)
    batch = dict(att=att, cbf=cbf, regime=sc.regime(att, PLD_LIST[plds.numel()]))
    terms = dict(att_nll=L.att_nll(o, att, mask), cbf_nll=L.cbf_nll(o, cbf, mask), router=L.router_ce(o, batch["regime"], mask))
    wr = RS["w"][plds.numel()]
    yhat = net.resynth(o, wr)
    yc = ph.buxton(cbf[:, None], att[:, None], wr[None])
    r = ((yhat.float() - yc) / sp[:, None]).clamp(-RS["clip"], RS["clip"])     # per-sample residuals clipped at 10 sigma
    terms["resynth"] = (r ** 2).sum(1).mean()
    loss = terms["att_nll"] + terms["cbf_nll"] + lam["router"] * terms["router"] + lam["resynth"] * terms["resynth"]
    return loss, terms, o


def mlp_loss(net, y, s, plds, cbf, att, sp, lam, wd):
    o = net(y)
    tgt = (torch.stack([att, torch.log1p(cbf.clamp(min=0))], 1) - net.tmean) / net.tstd
    loss = F.mse_loss(o["z"], tgt)
    return loss, dict(mse=loss), o


@torch.no_grad()
def validate(net, kind, val, plds, k, lam, wd, ref):
    net.eval()
    y6, s6 = val["ybar6"], val["sig6"]
    tot, n, ae_c, ae_a = 0.0, 0, 0.0, 0.0
    for a in range(0, y6.shape[0], 50_000):
        sl = slice(a, a + 50_000)
        y, s = sc.inputs(y6[sl], s6[sl], k)
        cbf, att = val["cbf"][sl], val["att"][sl]
        sp = ref / val["snr"][sl]
        fn = kiras_loss if kind == "kiras" else mlp_loss
        loss, _, o = fn(net, y, s, plds, cbf, att, sp, lam, wd)
        m = cbf.numel()
        tot += float(loss) * m
        n += m
        ae_c += float((o["cbf"] - cbf).abs().sum())
        ae_a += float((o["att"] - att).abs().sum())
    net.train()
    return tot / n, ae_c / n, ae_a / n


class Sched:
    """LambdaLR equivalent that writes the LR in place (a CUDA tensor under graph capture)."""

    def __init__(self, opt, fn, base, target=None):
        self.opt, self.fn, self.base, self.last_epoch, self.target = opt, fn, base, 0, target
        self._set()

    def _set(self):
        v = self.base * self.fn(self.last_epoch)
        if self.target is not None:          # graph mode: the captured step copies target * finite-flag into the LR
            self.target.fill_(v)
            return
        for gp in self.opt.param_groups:
            if torch.is_tensor(gp["lr"]):
                gp["lr"].fill_(v)
            else:
                gp["lr"] = v

    def step(self):
        self.last_epoch += 1
        self._set()

    def get_last_lr(self):
        return [self.base * self.fn(self.last_epoch)]

    def state_dict(self):
        return {"last_epoch": self.last_epoch}

    def load_state_dict(self, d):
        self.last_epoch = d["last_epoch"]
        self._set()


def build_graph(net, opt, fn, B, k, plds, lam, wd, dev, lr_base, skips):
    """Capture forward + backward + clip + optimiser step in one CUDA graph (pure PyTorch, no compilation).
    Warm-up iterations run on a side stream and are then undone (weights and optimiser state restored)."""
    st = dict(y=torch.full((B, k), 5e-3, device=dev), s=torch.full((B, k), 1e-3, device=dev),
              sp=torch.full((B,), 1e-3, device=dev), cbf=torch.full((B,), 50.0, device=dev),
              att=torch.full((B,), 1.5, device=dev))

    params = [p for p in net.parameters()]

    def step():
        loss, _, _ = fn(net, st["y"], st["s"], plds, st["cbf"], st["att"], st["sp"], lam, wd)
        loss.backward()
        tn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        ok = torch.isfinite(tn) & torch.isfinite(loss)          # non-finite batch -> skipped step (as in slab training)
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.grad.copy_(torch.where(ok, p.grad, torch.zeros_like(p.grad)))
            for gp in opt.param_groups:
                gp["lr"].copy_(lr_base * ok.float())
            skips.add_((~ok).float())
            # a skipped step must leave the optimiser state (moments, step count) untouched, exactly like no step
            saved = [(v, v.clone()) for p in params for v in opt.state[p].values() if torch.is_tensor(v)]
        opt.step()
        with torch.no_grad():
            for v, old in saved:
                v.copy_(torch.where(ok, v, old))
        return loss

    p0 = [p.detach().clone() for p in net.parameters()]
    had = {id(p): {kk: v.clone() for kk, v in opt.state[p].items()} for p in net.parameters() if opt.state.get(p)}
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
        for p, q in zip(net.parameters(), p0):
            p.copy_(q)
        for p in net.parameters():
            for kk, v in opt.state[p].items():
                if id(p) in had:
                    v.copy_(had[id(p)][kk])
                else:
                    v.zero_()
        for gp, l in zip(opt.param_groups, lr0):
            gp["lr"].copy_(l)
        skips.copy_(sk0)
    opt.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = step()
    return graph, st, loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--eager", action="store_true", help="no CUDA graph")
    a = ap.parse_args()
    scfg = sc.cfg_signal()
    rc = scfg["runs"][a.run]
    kind, k, name = rc["model"], rc["k"], rc["name"]
    run_dir = sc.CKPT / (a.run + ("_bench" if a.bench else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    log = common.get_logger(f"sig_{a.run}", sc.LOGS / f"signal_{a.run}{'_bench' if a.bench else ''}.log").info
    if (run_dir / "FINISHED").exists():
        log("already finished")
        return
    diskguard.check("signal train start")
    torch.manual_seed(scfg["seed"])
    dev = "cuda"
    tr = load_train(dev)
    val = sc.load_signal_set("val", dev)
    ref = sc.snr_ref()
    plds = torch.tensor(sc.plds_of(k), device=dev)
    wd = torch.tensor(ph.PHYS["dense_plds"], device=dev)
    net = (SM.KiraS() if kind == "kiras" else SM.MLP(k)).to(dev)
    if kind == "mlp":
        t = torch.stack([tr["att"], torch.log1p(tr["cbf"].clamp(min=0))], 1)
        net.tmean.copy_(t.mean(0))
        net.tstd.copy_(t.std(0))
    lam = scfg["lam"]
    RS["clip"] = float(scfg.get("resynth_clip_sigma", 1e9))
    RS["w"] = {kk: torch.tensor(resynth_plds(kk), device=dev) for kk in (3, 6)}
    B = scfg["batch"]
    M = tr["cbf"].numel()
    spe = M // B
    E = scfg["epochs"]
    total = E * spe
    warm = max(1, round(scfg["warmup_epochs"] * spe)) if "warmup_epochs" in scfg else max(1, round(scfg["warmup_frac"] * total))
    use_graph = scfg.get("cuda_graph", True) and not a.eager
    lr0 = torch.tensor(scfg["lr"], device=dev) if use_graph else scfg["lr"]
    opt = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=scfg["weight_decay"], fused=True, capturable=use_graph)
    lr_at = lambda st: (st + 1) / warm if st < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (st - warm) / max(1, total - warm))))  # noqa: E731
    lr_base = torch.tensor(scfg["lr"], device=dev)
    skips = torch.zeros((), device=dev)
    sched = Sched(opt, lr_at, scfg["lr"], target=lr_base if use_graph else None)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    state = dict(epoch=0, step=0, signals=0, best=float("inf"), best_epoch=0, bad_epochs=0, history=[], train_time_s=0.0)
    last = common.latest_ckpt(run_dir)
    if last is not None:
        d = common.load_weights(net, last)
        state = d["state"]
        o = torch.load(last.with_name(last.stem + "_opt.pt"), map_location=dev, weights_only=False)
        net.load_state_dict(o["master"])
        opt.load_state_dict(o["opt"])
        if use_graph:
            for gp in opt.param_groups:
                gp["lr"] = torch.as_tensor(gp["lr"], dtype=torch.float32, device=dev).clone()
        sched.load_state_dict(o["sched"])
        log(f"resumed from {last.name}")
    else:
        common.write_meta(run_dir, dict(signal=scfg, run=rc))
    log(f"run {name}: K={k} plds {sc.plds_of(k)}, params {SM.n_params(net)}, {M:,} training truths, batch {B}, "
        f"{spe} steps/epoch, max {E} epochs, warm-up {warm} steps, freeze_noise {scfg['freeze_noise']}, SNR ref {ref:.4g}")
    frozen = None
    if scfg["freeze_noise"]:
        g0 = torch.Generator(device=dev).manual_seed(scfg["seed"] + 99)
        parts = [draw_noise(tr["cbf"][i:i + 200_000], tr["att"][i:i + 200_000], plds, scfg, ref, g0) for i in range(0, M, 200_000)]
        frozen = tuple(torch.cat([p[j] for p in parts]) for j in range(3))
    fn = kiras_loss if kind == "kiras" else mlp_loss
    max_ep = a.max_epochs or E
    net.train()
    graph = None
    if use_graph:
        graph, gst, gloss = build_graph(net, opt, fn, B, k, plds, lam, wd, dev, lr_base, skips)
        log("training step captured as a CUDA graph")
    while state["epoch"] < min(E, max_ep):
        t0 = time.time()
        ep = state["epoch"]
        g = torch.Generator(device=dev).manual_seed(scfg["seed"] * 1000 + ep)
        perm = torch.randperm(M, generator=g, device=dev)
        run_loss = 0.0
        for st in range(spe):
            idx = perm[st * B:(st + 1) * B]
            cbf, att = tr["cbf"][idx], tr["att"][idx]
            if frozen is None:
                y, s, sp = draw_noise(cbf, att, plds, scfg, ref, g)
            else:
                y, s, sp = frozen[0][idx], frozen[1][idx], frozen[2][idx]
            if graph is not None:
                gst["y"].copy_(y)
                gst["s"].copy_(s)
                gst["sp"].copy_(sp)
                gst["cbf"].copy_(cbf)
                gst["att"].copy_(att)
                graph.replay()
                loss = gloss
            else:
                loss, terms, _ = fn(net, y, s, plds, cbf, att, sp, lam, wd)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                tn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if torch.isfinite(tn) and torch.isfinite(loss):
                    opt.step()
                else:
                    skips += 1
            sched.step()
            run_loss += float(loss.detach()) if st % 50 == 0 else 0.0
            state["step"] += 1
            if a.bench and st == 200:
                torch.cuda.synchronize()
                dt = (time.time() - t0) / 201
                print(json.dumps(dict(run=a.run, s_per_step=dt, est_epoch_s=dt * spe)))
                return
        state["signals"] += spe * B
        n_skip = int(skips.item())
        skips.zero_()
        state["skipped_steps"] = state.get("skipped_steps", 0) + n_skip
        vl, vc, va = validate(net, kind, val, plds, k, lam, wd, ref)
        dt = time.time() - t0
        state["train_time_s"] += dt
        state["epoch"] += 1
        best = state["best"]
        improved = (not math.isfinite(best)) or vl < best - scfg["min_rel_improve"] * abs(best)
        if improved:
            state["best"], state["best_epoch"], state["bad_epochs"] = vl, state["epoch"], 0
        else:
            state["bad_epochs"] += 1
        state["history"].append(dict(epoch=state["epoch"], train_loss=run_loss / math.ceil(spe / 50), val_loss=vl,
                                     val_mae_cbf=vc, val_mae_att=va, lr=sched.get_last_lr()[0], time_s=dt,
                                     skipped_steps=n_skip))
        log(f"EPOCH epoch={state['epoch']} signals={state['signals']} time_s={dt:.1f} train_loss={run_loss / math.ceil(spe / 50):.4g} "
            f"val_loss={vl:.5g} val_mae_cbf={vc:.4g} val_mae_att={va:.4g} best_epoch={state['best_epoch']} "
            f"bad={state['bad_epochs']} skipped_steps={n_skip} RAM {common.ram_gb():.2f} GB")
        common.save_ckpt(run_dir, state["epoch"], net, opt, sched, scaler, state, best=improved)
        if not math.isfinite(vl):
            log(f"DIVERGED: non-finite validation loss at epoch {state['epoch']}; stopping (best epoch {state['best_epoch']})")
            raise SystemExit(3)     # 3 = halt the queue (no retry from a diverged state)
        if state["bad_epochs"] >= scfg["patience"] and state["epoch"] >= scfg.get("min_epochs", 0):
            log(f"early stop at epoch {state['epoch']}: no >={100 * scfg['min_rel_improve']:g}% val improvement for {scfg['patience']} epochs "
                f"(best epoch {state['best_epoch']})")
            break
    stopped = state["bad_epochs"] >= scfg["patience"] and state["epoch"] >= scfg.get("min_epochs", 0)
    if state["epoch"] >= min(E, max_ep) or stopped:
        stop = "early stop" if stopped else "max epochs"
        common.write_meta(run_dir, dict(signal=scfg, run=rc), extra=dict(
            epochs_run=state["epoch"], stop=stop, best_epoch=state["best_epoch"], training_signals=state["signals"],
            train_time_s=state["train_time_s"], params=SM.n_params(net)), end=True)
        common.finish_run(run_dir)
        log(f"finished: {state['epoch']} epochs ({stop}), best epoch {state['best_epoch']}, {state['signals']:,} training "
            f"signals, {state['train_time_s'] / 60:.1f} min")


if __name__ == "__main__":
    main()
