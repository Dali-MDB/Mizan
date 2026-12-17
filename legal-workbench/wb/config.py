"""Load config.yaml, apply WB_<SECTION>_<KEY> environment overrides, load .env secrets."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _coerce(value: str, like: Any) -> Any:
    if isinstance(like, bool):
        return value.lower() in {"1", "true", "yes"}
    if isinstance(like, int):
        return int(value)
    if isinstance(like, float):
        return float(value)
    return value


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no dependency needed): KEY=VALUE lines, existing env wins."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    _load_dotenv(ROOT / ".env")
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for section, values in cfg.items():
        if not isinstance(values, dict):
            continue
        for key, current in values.items():
            env_val = os.environ.get(f"WB_{section}_{key}".upper())
            if env_val is not None:
                values[key] = _coerce(env_val, current)
    return cfg


def secret(env_name: str) -> str:
    """Read a secret from the environment; fail loudly if missing."""
    value = os.environ.get(env_name, "")
    if not value or value == "replace-me":
        raise RuntimeError(f"environment variable {env_name} is not set (see .env.example)")
    return value
