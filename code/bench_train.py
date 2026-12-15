"""Training-step benchmark / profiler (user, 2026-12-14). Builds the model, optimiser and simulator exactly as train.py
does and times N phase-B training steps component by component (simulation, input preparation, forward + loss,
backward, optimiser), with CUDA synchronisation between components, then one full validation pass. Peak VRAM is
recorded separately for training and validation. Optional: a torch.profiler pass over a few steps (op tables).

Usage: python bench_train.py <config.yaml> <n_steps> [--profile N] [--unsync M] [--tag NAME]
Writes results/kira6_2d/bench/<tag>.json (+ <tag>_profile.txt). Writes no checkpoints.
"""
import envguard  # noqa: F401  (must be first)

import argparse
import json
import time

import numpy as np
import torch

import common
import config
import kira_sim as ks
import preprocess as pp
import train as T
from envguard import KIRA_ROOT

OUT = KIRA_ROOT / "results" / "kira6_2d" / "bench"
PARTS = ("sim", "prep", "fwd", "bwd", "opt")


def sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("n_steps", type=int)
    ap.add_argument("--profile", type=int, default=0)
    ap.add_argument("--unsync", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()
    cfg = config.load(a.config)
    t = cfg["train"]
    tag = a.tag or t["name"]
    OUT.mkdir(parents=True, exist_ok=True)
    common.seed_all(cfg["seed"] + t.get("seed_offset", 0))
    plds = T.plds_of(cfg)
    net = T.build_model(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=t.get("amp", True))
    sim = ks.KiraSim(cfg, shape=tuple(t["patch"]))
    B = t["batch"]
    opts = T.sample_opts("B", cfg)
    net.train()

    def step(i: int, timed: bool) -> dict:
        tm = {}
        t0 = sync() if timed else 0
        batch = sim.sample(B, plds, opts, seed=cfg["seed"] * 10**7 + 10**6 + i * B)
        t1 = sync() if timed else 0
        x = pp.model_inputs(batch)
        t2 = sync() if timed else 0
        opt.zero_grad(set_to_none=True)
        loss, _ = T.forward_loss(net, batch, x, cfg, "B")
        t3 = sync() if timed else 0
        scaler.scale(loss).backward()
        t4 = sync() if timed else 0
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
        scaler.step(opt)
        scaler.update()
        t5 = sync() if timed else 0
        if timed:
            tm = dict(sim=t1 - t0, prep=t2 - t1, fwd=t3 - t2, bwd=t4 - t3, opt=t5 - t4)
        return tm

    for i in range(a.warmup):                      # cudnn.benchmark autotuning, allocator warm-up
        step(i, True)
    torch.cuda.reset_peak_memory_stats()
    rec = {k: [] for k in PARTS}
    t_all = time.perf_counter()
    for i in range(a.n_steps):
        tm = step(a.warmup + i, True)
        for k in PARTS:
            rec[k].append(tm[k])
        if (i + 1) % 100 == 0:
            print(f"step {i + 1}/{a.n_steps}", flush=True)
    wall_sync = time.perf_counter() - t_all
    vram_train = torch.cuda.max_memory_allocated() / 1e9
    res = dict(config=a.config, tag=tag, n_steps=a.n_steps, batch=B, patch=t["patch"], plds=plds,
               params=sum(p.numel() for p in net.parameters()),
               mean_s={k: float(np.mean(v)) for k, v in rec.items()},
               median_s={k: float(np.median(v)) for k, v in rec.items()},
               total_s={k: float(np.sum(v)) for k, v in rec.items()},
               wall_synced_s=wall_sync, peak_vram_train_gb=vram_train)
    res["mean_s"]["fwd+bwd"] = res["mean_s"]["fwd"] + res["mean_s"]["bwd"]
    res["step_s_synced"] = wall_sync / a.n_steps
    if a.unsync:                                    # real throughput (no syncs between components)
        t0 = sync()
        for i in range(a.unsync):
            step(10**5 + i, False)
        res["step_s_unsynced"] = (sync() - t0) / a.unsync
        res["unsync_steps"] = a.unsync
    torch.cuda.reset_peak_memory_stats()
    t0 = sync()
    val = T.validate(net, cfg, plds)
    res["val_s"] = sync() - t0
    res["peak_vram_val_gb"] = torch.cuda.max_memory_allocated() / 1e9
    res["val_patches"] = cfg["eval_sets"]["val"]["n"]
    spe = t["epoch_patches"] // (B * t["accum"])
    res["steps_per_epoch"] = spe
    res["epoch_est_s"] = spe * res.get("step_s_unsynced", res["step_s_synced"]) + res["val_s"]
    res["val_metrics_untrained"] = val
    if a.profile:
        from torch.profiler import ProfilerActivity, profile, record_function
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for i in range(a.profile):
                with record_function("train_step"):
                    step(2 * 10**5 + i, False)
            torch.cuda.synchronize()
        ka = prof.key_averages()
        txt = [f"# torch.profiler, {a.profile} phase-B steps, {tag}", "", "## by self CUDA time", "",
               ka.table(sort_by="self_cuda_time_total", row_limit=25), "", "## by self CPU time", "",
               ka.table(sort_by="self_cpu_time_total", row_limit=25)]
        (OUT / f"{tag}_profile.txt").write_text("\n".join(txt), encoding="utf-8")
        res["profile_steps"] = a.profile
        res["profile_ops"] = sorted(([e.key, e.self_device_time_total / a.profile / 1e6, e.self_cpu_time_total / a.profile / 1e6,
                                      e.count / a.profile] for e in ka), key=lambda r: -r[1])[:60]   # per step: s, s, calls
    res["ram_gb"] = common.ram_gb()
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("mean_s", "step_s_synced", "val_s", "peak_vram_train_gb", "epoch_est_s")},
                     default=float))


if __name__ == "__main__":
    main()
