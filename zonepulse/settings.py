"""Loads configs/zonepulse.yaml and resolves paths relative to the project root."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "configs" / "zonepulse.yaml"


@lru_cache(maxsize=1)
def load(config_file: str | None = None) -> dict:
    with open(config_file or CONFIG_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def path(key: str, cfg: dict | None = None) -> Path:
    """Absolute path of an entry in the `paths` section (globs are kept as-is)."""
    cfg = cfg or load()
    return ROOT / cfg["paths"][key]


def artifacts_dir(cfg: dict | None = None) -> Path:
    p = path("artifacts", cfg)
    p.mkdir(parents=True, exist_ok=True)
    return p
