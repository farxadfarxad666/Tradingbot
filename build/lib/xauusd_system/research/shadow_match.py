"""Shadow-match lookup helper for setup_id → promotion_gate verdict.

H1 from Claude audit: do **not** block live entries on promotion_gate yet, but
tag every decision with the gate verdict so we can later A/B compare realized
WR by `shadow_match.status`. The verdict is sourced from
``artifacts/promotion_gate.json`` (built by Codex's promotion_gate research
module) and is purely advisory.

Caching: the gate artifact is small (~12 KB) but read on every decision
journal-write. We cache it in-process by file mtime so an operator-driven
rebuild propagates automatically without restart.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


DEFAULT_GATE_PATH = Path("artifacts/promotion_gate.json")


_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {
    "path": "",
    "mtime": 0.0,
    "loaded_at": 0.0,
    "by_setup": {},  # setup_id -> verdict dict
    "missing": True,
}


def _read_gate(path: Path) -> dict[str, dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    setups = payload.get("setups") or []
    if not isinstance(setups, list):
        return {}
    by_setup: dict[str, dict[str, Any]] = {}
    for row in setups:
        if not isinstance(row, dict):
            continue
        sid = row.get("setup_id")
        if not isinstance(sid, str) or not sid:
            continue
        # Slim the verdict — keep only what's useful for downstream analysis.
        by_setup[sid] = {
            "status": row.get("status"),
            "risk_tier": row.get("risk_tier"),
            "rationale": row.get("rationale"),
        }
    return by_setup


def _refresh_cache(path: Path) -> None:
    """Reload the gate artifact if its mtime changed (or first call)."""
    str_path = str(path)
    try:
        mtime = path.stat().st_mtime
        missing = False
    except OSError:
        mtime = 0.0
        missing = True

    with _LOCK:
        if (
            _CACHE["path"] == str_path
            and _CACHE["mtime"] == mtime
            and _CACHE["missing"] is missing
        ):
            return
        _CACHE["path"] = str_path
        _CACHE["mtime"] = mtime
        _CACHE["loaded_at"] = time.time()
        _CACHE["missing"] = missing
        _CACHE["by_setup"] = {} if missing else _read_gate(path)


def shadow_match_for(
    setup_id: str | None,
    *,
    gate_path: str | Path = DEFAULT_GATE_PATH,
) -> dict[str, Any]:
    """Return the promotion_gate verdict for a given setup_id.

    Always returns a dict (never None) so the journal payload has a stable
    shape. ``status`` is ``"unmatched"`` when the gate artifact is missing OR
    when the setup_id has no row in the gate; this lets analytics treat both as
    "no shadow evidence yet" without divergent paths.
    """
    path = Path(gate_path)
    _refresh_cache(path)

    with _LOCK:
        gate_missing = bool(_CACHE["missing"])
        by_setup: dict[str, dict[str, Any]] = dict(_CACHE["by_setup"])
        gate_path_str = str(_CACHE["path"])

    if not setup_id:
        return {
            "setup_id": None,
            "status": "no_setup_identity",
            "gate_present": not gate_missing,
            "gate_path": gate_path_str,
        }

    verdict = by_setup.get(setup_id)
    if verdict is None:
        return {
            "setup_id": setup_id,
            "status": "unmatched",
            "gate_present": not gate_missing,
            "gate_path": gate_path_str,
        }

    return {
        "setup_id": setup_id,
        "status": verdict.get("status") or "unknown",
        "risk_tier": verdict.get("risk_tier"),
        "rationale": verdict.get("rationale"),
        "gate_present": True,
        "gate_path": gate_path_str,
    }


def shadow_match_from_signal(signal_obj: Any, *, gate_path: str | Path = DEFAULT_GATE_PATH) -> dict[str, Any]:
    """Convenience wrapper that extracts setup_id from the engine SignalDecision.

    Accepts either a Signal dataclass or a plain dict (post-asdict). The
    setup_id lives at ``signal.forecast.setup_identity.setup_id`` per Codex's
    contract.
    """
    forecast: Any
    if hasattr(signal_obj, "forecast"):
        forecast = signal_obj.forecast
    elif isinstance(signal_obj, dict):
        forecast = signal_obj.get("forecast")
    else:
        forecast = None

    setup_id: str | None = None
    if isinstance(forecast, dict):
        identity = forecast.get("setup_identity")
        if isinstance(identity, dict):
            sid = identity.get("setup_id")
            if isinstance(sid, str) and sid:
                setup_id = sid

    return shadow_match_for(setup_id, gate_path=gate_path)


def reset_cache_for_tests() -> None:
    """Test-only: drop the in-process cache so subsequent calls re-read."""
    with _LOCK:
        _CACHE["path"] = ""
        _CACHE["mtime"] = 0.0
        _CACHE["loaded_at"] = 0.0
        _CACHE["by_setup"] = {}
        _CACHE["missing"] = True
