"""Helpers for reading configuration from the environment.

MCP tool servers are spawned as separate processes, so they cannot be trusted to
inherit exported variables. ``env_or_dotenv`` therefore checks ``os.environ``
first and falls back to parsing ``UniVA/.env`` directly, which keeps every
process reading the same values regardless of how it was started.
"""

import os
from pathlib import Path
from typing import Optional

_DOTENV_CACHE: Optional[dict] = None


def _dotenv() -> dict:
    """Parse ``UniVA/.env`` once and cache the result."""
    global _DOTENV_CACHE
    if _DOTENV_CACHE is not None:
        return _DOTENV_CACHE

    values: dict = {}
    try:
        # utils/env_utils.py -> utils -> univa -> UniVA
        path = Path(__file__).resolve().parents[2] / ".env"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    values[k.strip()] = v.strip().strip('"').strip("'")
    except Exception:  # never let config loading break a tool
        pass

    _DOTENV_CACHE = values
    return values


def reload_dotenv() -> None:
    """Drop the cache (used by tests that rewrite .env)."""
    global _DOTENV_CACHE
    _DOTENV_CACHE = None


def env_or_dotenv(key: str, default: str = "") -> str:
    """Return ``key`` from the process env, else from ``.env``, else *default*."""
    value = os.environ.get(key)
    if value not in (None, ""):
        return value
    value = _dotenv().get(key)
    return value if value not in (None, "") else default


def env_flag(key: str, default: bool = False) -> bool:
    """Read a boolean flag (accepts 1/true/yes/on/y, case-insensitive)."""
    raw = env_or_dotenv(key, "")
    if raw == "":
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on", "y")
