"""Disk guard: protect C: (and keep D: healthy). Cleanup only inside kira_net and project cache."""
from __future__ import annotations

import gzip
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from envguard import CACHE_ROOT, KIRA_ROOT, TMP_DIR

log = logging.getLogger("diskguard")

C_MIN_GB = 3.0
D_MIN_GB = 10.0
LOG_GZIP_MB = 50
CKPT_DIR = KIRA_ROOT / "checkpoints"
LOG_DIR = KIRA_ROOT / "logs"


class DiskGuardStop(RuntimeError):
    """Raised when free space stays below the limit after cleanup."""


@dataclass
class FreeSpace:
    c_gb: float
    d_gb: float

    def __str__(self) -> str:
        return f"C:{self.c_gb:.2f}GB D:{self.d_gb:.2f}GB"


def free_space() -> FreeSpace:
    return FreeSpace(shutil.disk_usage("C:\\").free / 1e9, shutil.disk_usage("D:\\").free / 1e9)


def _inside_allowed(p: Path) -> bool:
    p = p.resolve()
    return any(str(p).lower().startswith(str(r.resolve()).lower()) for r in (KIRA_ROOT, CACHE_ROOT))


def _rm(p: Path) -> None:
    if not _inside_allowed(p):
        raise RuntimeError(f"Refusing to delete outside allowed roots: {p}")
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()


def prune_checkpoints(run_dir: Path, keep_last: int = 2) -> None:
    """Keep the last `keep_last` epoch checkpoints plus best.pt; drop optimizer files if finished."""
    epochs = sorted(run_dir.glob("epoch_*.pt"))
    for p in epochs[:-keep_last]:
        _rm(p)
        opt = p.with_name(p.stem + "_opt.pt")
        if opt.exists():
            _rm(opt)
    if (run_dir / "FINISHED").exists():
        for p in run_dir.glob("*_opt.pt"):
            _rm(p)


def cleanup() -> None:
    """Automatic cleanup, restricted to kira_net and project cache folders."""
    for p in TMP_DIR.glob("*"):
        if p.name == "pycache":
            continue
        _rm(p)
    if CKPT_DIR.exists():
        for run_dir in CKPT_DIR.iterdir():
            if run_dir.is_dir():
                prune_checkpoints(run_dir)
    for p in LOG_DIR.rglob("*"):
        if p.is_file() and p.suffix != ".gz" and p.stat().st_size > LOG_GZIP_MB * 1e6:
            try:
                with open(p, "rb") as fi, gzip.open(str(p) + ".gz", "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                p.write_text("")  # truncate (file may be open for append by a writer)
            except OSError as e:
                log.warning("gzip failed for %s: %s", p, e)
    for p in KIRA_ROOT.rglob("__pycache__"):
        _rm(p)


def check(context: str = "") -> FreeSpace:
    """Check free space; clean up if low; raise DiskGuardStop if still low."""
    fs = free_space()
    if fs.c_gb >= C_MIN_GB and fs.d_gb >= D_MIN_GB:
        return fs
    log.warning("Disk guard tripped (%s): %s - running cleanup", context, fs)
    cleanup()
    fs = free_space()
    if fs.c_gb < C_MIN_GB:
        raise DiskGuardStop(f"C: free {fs.c_gb:.2f} GB < {C_MIN_GB} GB after cleanup ({context})")
    if fs.d_gb < D_MIN_GB:
        raise DiskGuardStop(f"D: free {fs.d_gb:.2f} GB < {D_MIN_GB} GB after cleanup ({context})")
    log.info("Disk guard recovered: %s", fs)
    return fs
