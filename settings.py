"""Local settings: who "me" is, how the league is described, season label fixes.

Values live in config.local.json (gitignored, private). Copy config.example.json to start.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_LOCAL = ROOT / "config.local.json"
_DEFAULTS = {"me_id": None, "me_name": None, "league": "an amateur T20 league", "season_labels": {}}


def _load() -> dict:
    cfg = dict(_DEFAULTS)
    if _LOCAL.exists():
        cfg.update(json.loads(_LOCAL.read_text(encoding="utf-8")))
    return cfg


CONFIG = _load()


def require(key: str):
    """A setting that must be configured (e.g. me_id); exits with a hint if missing."""
    value = CONFIG.get(key)
    if value is None:
        raise SystemExit(f"Missing '{key}' in {_LOCAL.name}. Copy config.example.json to {_LOCAL.name} and fill it in.")
    return value
