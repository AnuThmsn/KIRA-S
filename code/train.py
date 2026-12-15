"""Training (brief v2, section 8). Resumable; one epoch = 5,000 fresh patches.

Usage: python train.py <config.yaml> [--smoke] [--overfit] [--max-epochs N]
Exit codes: 0 finished, 3 disk guard stop (do not restart), other = crash (supervisor restarts).
"""
import envguard  # noqa: F401  (must be first)

import argparse
import math
import sys
import time
from pathlib import Path

import torch

torch.backends.cudnn.benchmark = True

import common
import config
import diskguard
import eval_sets as es
import kira_sim as ks
import losses as L
import physics as ph
import preprocess as pp
from envguard import KIRA_ROOT

CKPT = KIRA_ROOT / "checkpoints"
LOGS = KIRA_ROOT / "logs"


def build_model(cfg: dict):
    kind = cfg["train"].get("model", "kira")
    if kind == "kira":
        import model as M
        net = M.KiraNet(cfg)
        bp = KIRA_ROOT / "data" / "residual_basis.pt"
        net = net.cuda()
        if bp.exists():
            net.set_basis(bp)
        return net
    import baselines
    return baselines.build(kind, cfg).cuda()


def plds_of(cfg: dict) -> list[float]:
    return list(ph.PHYS[cfg["train"]["plds"]])


def phase_of(frac: float, cur: dict) -> str:
    if frac < cur["a"]:
        return "A"
    return "B" if frac < cur["a"] + cur["b"] else "C"


def sample_opts(phase: str, cfg: dict) -> ks.SampleOpts:
    t = cfg["train"]
    am, rs = t.get("att_mode", "tree"), t.get("robust_share")      # rs None = config share (20 %)
    if phase == "A":
        return ks.SampleOpts(lesions=False, robust_share=0.0, snr=(15.0, 30.0), att_mode=am, shortcut_noise=True)
    if phase == "B" or t.get("phase_b_only", False):
        return ks.SampleOpts(robust_share=rs, att_mode=am, shortcut_noise=True)
    return ks.SampleOpts(hard_share=0.5, robust_share=rs, att_mode=am, shortcut_noise=True)


def lr_at(step: int, t: dict, total_steps: int) -> float:
    if step < t["warmup_steps"]:
        return (step + 1) / t["warmup_steps"]
    p = min(1.0, (step - t["warmup_steps"]) / max(1, total_steps - t["warmup_steps"]))
    return max(t.get("lr_floor", 0.02), 0.5 * (1 + math.cos(math.pi * p)))


def normalised_targets(batch: dict, x: dict) -> tuple[torch.Tensor, torch.Tensor]:
    m0med = x["m0med"].reshape(-1, 1, 1, 1, 1)
    return batch["y_clean_dense"] / m0med, batch["sigma_pwi1"] / m0med[:, 0]


def forward_loss(net, batch, x, cfg, phase, teacher=None, return_out=False):
    t = cfg["train"]
    lam = t["lam"]
    kind = t.get("model", "kira")
    with torch.autocast("cuda", dtype=torch.float16, enabled=t.get("amp", True)):
        o = net(x)
    if kind != "kira":
        import baselines
        res = baselines.loss(o, batch, x, kind)
        return (*res, o) if return_out else res
    Bn = x["ybar"].shape[0]
    dense = torch.tensor(ph.PHYS["dense_plds"], device="cuda")
    yhat, (yc, s1) = None, (None, None)
    if phase != "A":
        yc, s1 = normalised_targets(batch, x)
        if t.get("resynth_plds", "dense") == "acquired_plus_dense_from_first":
            # acquired PLDs + dense PLDs >= the first acquired PLD (same rule as resynth_plds in signal/sig_train.py):
            # no penalty where the protocol carries no information
            acq = x["plds"][0].float()          # acquired PLDs (same for every patch of a batch)
            keep = dense >= acq.min() - 1e-6
            wd = torch.cat([dense[keep], acq])[None].expand(Bn, -1)
            y_acq = batch["y_clean"] / x["m0med"].reshape(-1, 1, 1, 1, 1)
            yc = torch.cat([yc[:, keep], y_acq], 1)
        else:
            wd = dense[None].expand(Bn, -1)
        yhat = net.resynth(o, x["m0rel"], wd)
    res = L.total(o, batch, lam, yhat, yc, s1, teacher=teacher, phase_a=phase == "A",
                  edge_axes=t.get("edge_axes", (1, 2, 3)))
    return (*res, o) if return_out else res


@torch.no_grad()
def validate(net, cfg, plds, max_chunks: int | None = None) -> dict:
    net.eval()
    kind = cfg["train"].get("model", "kira")
    tot, n, ae_c, ae_a, nv = 0.0, 0, 0.0, 0.0, 0
    for ci, d in enumerate(es.iter_chunks(cfg, "val")):
        if max_chunks is not None and ci >= max_chunks:
            break
        for b in range(d["cbf"].shape[0]):
            db = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == d["cbf"].shape[0] else v)
                  for k, v in d.items()}
            x = es.model_inputs(db, plds)
            att = db["att"]
            regime = torch.where(att <= min(plds), 0, torch.where(att >= max(plds) + ph.TAU, 2, 1))
            batch = dict(brain=db["brain"], att=att, cbf=db["cbf"], regime=regime,
                         y_clean_dense=es.dense_clean(db),
                         sigma_pwi1=(db["sig"][:, 0] * math.sqrt(4.0)).clamp(min=1e-6))
            if cfg["train"].get("resynth_plds", "dense") != "dense":
                batch["y_clean"] = es.dense_clean(db, plds)      # noiseless signal at the acquired PLDs
            loss, _, o = forward_loss(net, batch, x, cfg, "B", return_out=True)
            m = db["brain"] & ((db["pv"][:, 0] >= 0.5) | (db["pv"][:, 1] >= 0.5))
            tot += float(loss)
            n += 1
            ae_c += float((o["cbf"].float() - db["cbf"]).abs()[m].sum())
            ae_a += float((o["att"].float() - db["att"]).abs()[m].sum())
            nv += int(m.sum())
        del d
    net.train()
    return dict(val_loss=tot / max(n, 1), val_mae_cbf=ae_c / max(nv, 1), val_mae_att=ae_a / max(nv, 1))


def run(cfg_path: str, smoke: bool = False, overfit: bool = False, max_epochs: int | None = None) -> int:
    cfg = config.load(cfg_path)
    t = cfg["train"]
    name = t["name"] + ("_smoke" if smoke else "") + ("_overfit" if overfit else "")
    run_dir = CKPT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = common.get_logger(name, LOGS / f"{name}.log").info
    if (run_dir / "FINISHED").exists():
        log("already finished")
        return 0
    common.seed_all(cfg["seed"] + t.get("seed_offset", 0))
    diskguard.check("train start")
    common.write_meta(run_dir, cfg)
    plds = plds_of(cfg)
    net = build_model(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    B, accum = t["batch"], t["accum"]
    epoch_patches = t["epoch_patches"] if not (smoke or overfit) else t.get("smoke_patches", 64)
    budget = t["budget"] if not smoke else epoch_patches              # fresh patches to train on
    if overfit:
        budget = epoch_patches * (max_epochs or 20)
    stop_after = t.get("early_stop_after", budget) if not smoke else budget
    steps_per_epoch = epoch_patches // (B * accum)
    total_steps = budget // (B * accum)
    if t.get("warmup_frac"):
        t["warmup_steps"] = max(1, int(round(t["warmup_frac"] * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, t, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=t.get("amp", True))
    state = dict(epoch=0, patches=0, voxel_curves=0, step=0, best=float("inf"), bad_epochs=0, history=[],
                 guard_events=[], peak_ram_gb=0.0, peak_vram_gb=0.0)
    last = common.latest_ckpt(run_dir)
    if t.get("init_from") and last is None:
        common.load_weights(net, KIRA_ROOT / t["init_from"])
        log(f"initialised from {t['init_from']}")
    if last is not None:
        d = common.load_weights(net, last)
        state = d["state"]
        opt_p = last.with_name(last.stem + "_opt.pt")
        if opt_p.exists():
            o = torch.load(opt_p, map_location="cuda", weights_only=False)
            net.load_state_dict(o["master"])
            opt.load_state_dict(o["opt"])
            sched.load_state_dict(o["sched"])
            scaler.load_state_dict(o["scaler"])
        log(f"resumed from {last.name}: epoch {state['epoch']}, patches {state['patches']}")
    teacher = None
    if t.get("teacher"):
        import model as M
        teacher = M.KiraNet(config.load(t["teacher_cfg"])).cuda().eval()
        bp = KIRA_ROOT / "data" / "residual_basis.pt"
        if bp.exists():
            teacher.set_basis(bp)
        common.load_weights(teacher, KIRA_ROOT / t["teacher"])
        for p in teacher.parameters():
            p.requires_grad_(False)
    sim = ks.KiraSim(cfg, shape=tuple(t["patch"]))
    fixed = None
    if overfit:
        fixed = sim.sample(4, plds, sample_opts("B", cfg), seed=4242)
    net.train()
    log(f"run {name}: plds {plds}, patch {t['patch']}, batch {B} x accum {accum}, epoch {epoch_patches} patches, "
        f"budget {budget}, early stop allowed after {stop_after}, params {sum(p.numel() for p in net.parameters())}")
    epochs_cap = max_epochs if max_epochs is not None else 10**9
    n_epochs = max(1, budget // (steps_per_epoch * B * accum))   # whole epochs that fit within the budget
    while state["epoch"] < n_epochs and state["epoch"] < epochs_cap:
        t_ep = time.time()
        torch.cuda.reset_peak_memory_stats()
        sums: dict[str, float] = {}
        nsum = 0
        for _ in range(steps_per_epoch):
            frac = state["patches"] / budget
            phase = "B" if t.get("phase_b_only") else phase_of(frac, t["curriculum"])
            opt.zero_grad(set_to_none=True)
            for _a in range(accum):
                seed = cfg["seed"] * 10**7 + t.get("seed_offset", 0) * 10**9 + state["patches"]
                if fixed is not None:
                    idx = [state["step"] % 4]
                    batch = {k: (v[idx] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 4 else v)
                             for k, v in fixed.items()}
                    phase = "B"
                else:
                    gen_plds = ph.PHYS["pld6"] if teacher is not None else plds
                    batch = sim.sample(B, gen_plds, sample_opts(phase, cfg), seed=seed)
                x_t = None
                if teacher is not None:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        tout = teacher(pp.model_inputs(batch))
                    batch = ks.subset_acq(batch, plds)
                    x_t = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in tout.items()}
                x = pp.model_inputs(batch)
                loss, terms = forward_loss(net, batch, x, cfg, phase, x_t)
                if not torch.isfinite(loss):
                    log(f"non-finite loss at step {state['step']}; skipping batch")
                    continue
                scaler.scale(loss / accum).backward()
                state["voxel_curves"] = state.get("voxel_curves", 0) + int(batch["brain"].sum())
                for k, v in terms.items():
                    sums[k] = sums.get(k, 0.0) + v
                sums["loss"] = sums.get("loss", 0.0) + float(loss)
                nsum += 1
                state["patches"] += B
                del batch, x
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            state["step"] += 1
            if state["step"] % 100 == 0:
                ram = common.ram_gb()
                state["peak_ram_gb"] = max(state["peak_ram_gb"], ram)
                if ram > common.RAM_LIMIT_GB:
                    log(f"WARNING: process RAM {ram:.2f} GB > {common.RAM_LIMIT_GB} GB")
                log(f"step {state['step']} patches {state['patches']} phase {phase} "
                    f"loss {sums.get('loss', 0) / max(nsum, 1):.4f} lr {sched.get_last_lr()[0]:.2e} RAM {ram:.2f} GB "
                    f"VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
            if state["step"] % 500 == 0:
                try:
                    diskguard.check(f"step {state['step']}")
                except diskguard.DiskGuardStop as e:
                    state["guard_events"].append(str(e))
                    common.save_ckpt(run_dir, state["epoch"], net, opt, sched, scaler, state)
                    log(f"DISK GUARD STOP: {e}")
                    return 3
        state["epoch"] += 1
        t_train = time.time() - t_ep
        t_v = time.time()
        val = validate(net, cfg, plds, max_chunks=1 if smoke else None) if not overfit else {}
        vl = val.get("val_loss", sums.get("loss", 0) / max(nsum, 1))
        improved = vl < state["best"] - 0.005 * abs(state["best"]) if math.isfinite(state["best"]) else True
        if improved:
            state["best"], state["bad_epochs"] = vl, 0
        else:
            state["bad_epochs"] += 1
        state["peak_vram_gb"] = max(state["peak_vram_gb"], torch.cuda.max_memory_allocated() / 1e9)
        fs = diskguard.free_space()
        rec = dict(epoch=state["epoch"], patches=state["patches"], phase=phase, lr=sched.get_last_lr()[0],
                   time_s=time.time() - t_ep, train_time_s=t_train, val_time_s=time.time() - t_v, c_free_gb=fs.c_gb, d_free_gb=fs.d_gb, ram_gb=common.ram_gb(),
                   vram_gb=torch.cuda.max_memory_allocated() / 1e9,
                   **{f"train_{k}": v / max(nsum, 1) for k, v in sums.items()}, **val)
        state["history"].append(rec)
        try:
            common.save_ckpt(run_dir, state["epoch"], net, opt, sched, scaler, state, best=improved)
        except diskguard.DiskGuardStop as e:
            log(f"DISK GUARD STOP at checkpoint: {e}")
            return 3
        log("EPOCH " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        if state["patches"] >= stop_after and state["bad_epochs"] >= t["patience"]:
            log(f"early stop at {state['patches']} patches: no >=0.5% val improvement for {t['patience']} epochs")
            break
        if smoke and state["epoch"] >= 1:
            break
    if overfit:
        net.eval()
        with torch.no_grad():
            for i in range(4):
                bt = {k: (v[[i]] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 4 else v) for k, v in fixed.items()}
                o = net(pp.model_inputs(bt))
                m = bt["brain"]
                log(f"OVERFIT patch {i}: MAE CBF {float((o['cbf'] - bt['cbf']).abs()[m].mean()):.3f} "
                    f"MAE ATT {float((o['att'] - bt['att']).abs()[m].mean()):.4f}")
        return 0
    if max_epochs is None or state["epoch"] >= n_epochs:
        common.write_meta(run_dir, cfg, extra=dict(patches=state["patches"], voxel_curves=state["voxel_curves"],
                                                   epochs=state["epoch"],
                                                   peak_ram_gb=state["peak_ram_gb"],
                                                   peak_vram_gb=state["peak_vram_gb"],
                                                   guard_events=state["guard_events"]), end=True)
        if not smoke and not overfit:
            common.finish_run(run_dir)
        log(f"finished: {state['patches']} fresh patches, {state['voxel_curves']:,} voxel curves, {state['epoch']} epochs")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args()
    sys.exit(run(a.config, a.smoke, a.overfit, a.max_epochs))


if __name__ == "__main__":
    main()
