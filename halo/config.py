"""Settings from .env (repo root). Real environment variables override the file.

Copy .env.example to .env and edit it; see .env.example for every option.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.split(" #", 1)[0].strip().strip('"').strip("'")  # allow trailing comments + quotes
        os.environ.setdefault(key.strip(), val)


_load(ROOT / ".env")


def get(key, default=None):
    val = os.environ.get(key, "")
    return val if val != "" else default


def get_float(key, default):
    return float(get(key, default))


def get_bool(key, default=False):
    return str(get(key, default)).lower() in ("1", "true", "yes", "on")
