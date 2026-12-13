"""Run utilities: metadata, logging, RAM monitor, checkpoints (fp16 weights + separate optimizer file)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch

import config
import diskguard
from envguard import KIRA_ROOT

CODE_DIR = KIRA_ROOT / "code"
RAM_LIMIT_GB = 6.0


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(CODE_DIR.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ram_gb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e9
    except Exception:
        return float("nan")


def get_logger(name: str, path: Path) -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    if not log.handlers:
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(sh)
    return log


def write_meta(run_dir: Path, cfg: dict, extra: dict | None = None, end: bool = False) -> None:
    """Resolved config + reproducibility record (start, or update with end time)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_p = run_dir / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    fs = diskguard.free_space()
    if not end:
        config.dump(cfg, run_dir / "config.yaml")
        meta.setdefault("starts", []).append(dict(time=dt.datetime.now().isoformat(timespec="seconds"),
                                                  c_free_gb=fs.c_gb, d_free_gb=fs.d_gb, code_sha256=code_hash()))
        import scipy
        import yaml
        meta["versions"] = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                scipy=scipy.__version__, yaml=yaml.__version__, cuda=torch.version.cuda)
        meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    else:
        meta["end"] = dict(time=dt.datetime.now().isoformat(timespec="seconds"), c_free_gb=fs.c_gb, d_free_gb=fs.d_gb)
    if extra:
        meta.update(extra)
    meta_p.write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------- checkpoints
def save_ckpt(run_dir: Path, epoch: int, model: torch.nn.Module, opt, sched, scaler, state: dict,
              best: bool = False) -> None:
    diskguard.check("checkpoint")
    w16 = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    p = run_dir / f"epoch_{epoch:04d}.pt"
    torch.save(dict(model=w16, state=state, epoch=epoch), p)
    torch.save(dict(master=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    scaler=scaler.state_dict()), run_dir / f"epoch_{epoch:04d}_opt.pt")
    if best:
        torch.save(dict(model=w16, state=state, epoch=epoch), run_dir / "best.pt")
    diskguard.prune_checkpoints(run_dir)


def latest_ckpt(run_dir: Path) -> Path | None:
    eps = sorted(run_dir.glob("epoch_*[0-9].pt"))
    return eps[-1] if eps else None


def load_weights(model: torch.nn.Module, path: Path) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=False)
    sd = model.state_dict()
    model.load_state_dict({k: v.to(sd[k].dtype) for k, v in d["model"].items()})
    return d


def finish_run(run_dir: Path) -> None:
    """Mark finished; drop optimizer state (keeps fp16 weights)."""
    (run_dir / "FINISHED").write_text(dt.datetime.now().isoformat(timespec="seconds"))
    diskguard.prune_checkpoints(run_dir)
