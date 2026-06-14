"""Bull/bear regime-flip alert for gold (EMA50/200 daily).

Reports the moment gold's daily trend crosses bull<->bear, so the operator
knows exactly when shorts switch ON (EMA50 crosses below EMA200 = bear) or
back OFF (bull). Persists the last-seen regime so a flip is announced once,
not every cycle.
"""
from __future__ import annotations

import json
from pathlib import Path

from xauusd_system.models import Candle
from xauusd_system.research.regime_filter import (
    REGIME_BEAR,
    REGIME_BULL,
    REGIME_UNKNOWN,
    daily_regime,
)

_LABEL = {REGIME_BULL: "bull", REGIME_BEAR: "bear", REGIME_UNKNOWN: "unknown"}
DEFAULT_REGIME_STATE = "data/runtime/regime_state.json"


def check_regime_transition(
    m15_candles: list[Candle], *, state_path: str | Path = DEFAULT_REGIME_STATE
) -> dict:
    """Compute the current daily regime and detect a flip vs the persisted one.

    Returns {regime, label, flipped, [transition, alert]}. Writes the current
    regime back to ``state_path`` so the next call can detect the next flip.
    """
    regime = daily_regime(m15_candles)
    path = Path(state_path)
    prev: int | None = None
    if path.exists():
        try:
            prev = json.loads(path.read_text(encoding="utf-8")).get("regime")
        except (OSError, json.JSONDecodeError, ValueError):
            prev = None

    flipped = prev is not None and prev != regime and regime != REGIME_UNKNOWN
    out: dict = {"regime": regime, "label": _LABEL[regime], "flipped": flipped}
    if flipped:
        out["transition"] = f"{_LABEL.get(prev, '?')}->{_LABEL[regime]}"
        out["alert"] = (
            "BEAR REGIME ENTERED — shorts now ON (with-trend)"
            if regime == REGIME_BEAR
            else "BULL REGIME ENTERED — longs only, shorts OFF"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"regime": regime, "label": _LABEL[regime]}), encoding="utf-8")
    return out
