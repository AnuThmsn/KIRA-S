"""Process-local environment guard. Import FIRST in every entry-point script.

Redirects every temp/cache location to D: for the current process only.
Never touches user or system environment variables.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(r"D:\fiinal year project\s8 work")
KIRA_ROOT = PROJECT_ROOT / "kira_net"
CACHE_ROOT = PROJECT_ROOT / "cache"
TMP_DIR = KIRA_ROOT / "tmp"
ACTIVATE_SCRIPT = PROJECT_ROOT / "env_setup" / "activate_asl.ps1"

ENV_PATHS: dict[str, Path] = {
    "TEMP": TMP_DIR,
    "TMP": TMP_DIR,
    "TMPDIR": TMP_DIR,
    "TORCH_HOME": CACHE_ROOT / "torch",
    "XDG_CACHE_HOME": CACHE_ROOT / "xdg",
    "HF_HOME": CACHE_ROOT / "hf",
    "CUDA_CACHE_PATH": CACHE_ROOT / "cuda",
    "PYTHONPYCACHEPREFIX": TMP_DIR / "pycache",
    "MPLCONFIGDIR": CACHE_ROOT / "mpl",
    "PIP_CACHE_DIR": CACHE_ROOT / "pip",
}
ENV_VALUES: dict[str, str] = {"CUDA_CACHE_MAXSIZE": "1073741824"}


def apply() -> dict[str, str]:
    """Set the process-local environment; return what was set."""
    applied: dict[str, str] = {}
    for key, path in ENV_PATHS.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
        applied[key] = str(path)
    for key, val in ENV_VALUES.items():
        os.environ[key] = val
        applied[key] = val
    tempfile.tempdir = str(TMP_DIR)
    sys.pycache_prefix = str(TMP_DIR / "pycache")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    return applied


def check_activate_script() -> list[str]:
    """Compare activate_asl.ps1 settings with ours; return human-readable notes."""
    if not ACTIVATE_SCRIPT.exists():
        return [f"{ACTIVATE_SCRIPT} not found: no activate-script paths to compare."]
    text = ACTIVATE_SCRIPT.read_text(errors="ignore")
    notes = []
    for key, path in ENV_PATHS.items():
        marker = f"$env:{key}"
        if marker.lower() not in text.lower():
            notes.append(f"{key}: not set in activate_asl.ps1 (envguard uses {path})")
        elif str(path).lower() not in text.lower():
            notes.append(f"{key}: activate_asl.ps1 sets a different value (envguard uses {path})")
    return notes or ["activate_asl.ps1 sets the same paths."]


def verify_temp_on_d() -> str:
    """Write and delete a temp file; confirm it landed on D:."""
    fd, name = tempfile.mkstemp(prefix="guardtest_")
    os.write(fd, b"x" * 1024)
    os.close(fd)
    drive = Path(name).drive.upper()
    os.remove(name)
    if drive != "D:":
        raise RuntimeError(f"Temp file landed on {drive}: {name}")
    return name


APPLIED = apply()
