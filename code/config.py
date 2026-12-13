"""Config loading: YAML defaults with recursive overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from envguard import KIRA_ROOT

CONFIG_DIR = KIRA_ROOT / "configs"
DEFAULT = CONFIG_DIR / "default.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Load default.yaml, then an optional config (which may set `base:`), then overrides."""
    cfg = yaml.safe_load(DEFAULT.read_text())
    if path is not None:
        path = Path(path)
        if not path.is_absolute():
            path = CONFIG_DIR / path
        over = yaml.safe_load(path.read_text()) or {}
        base = over.pop("base", None)
        if base:
            cfg = load(base)
        cfg = _merge(cfg, over)
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def dump(cfg: dict, path: Path) -> None:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
