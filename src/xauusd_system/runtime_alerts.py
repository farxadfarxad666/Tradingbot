from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RUNTIME_ALERTS_PATH = Path("data/runtime/alerts.jsonl")


def append_runtime_alert(
    category: str,
    message: str,
    *,
    severity: str = "warning",
    path: Path = RUNTIME_ALERTS_PATH,
    **details: Any,
) -> None:
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "severity": severity,
        "category": category,
        "message": message,
        "details": details,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=str) + "\n")
    except OSError:
        return


def latest_runtime_alerts(limit: int = 20, *, path: Path = RUNTIME_ALERTS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    alerts: list[dict[str, Any]] = []
    for line in reversed(lines[-max(limit * 3, limit) :]):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            alerts.append(payload)
        if len(alerts) >= limit:
            break
    return alerts
