"""Bull/bear regime-flip alert."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from xauusd_system.models import Candle
from xauusd_system.research.regime_alert import check_regime_transition

_BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _m15(days: int, start: float, step: float) -> list[Candle]:
    out: list[Candle] = []
    for d in range(days):
        op = start + step * d
        for b in range(96):
            price = op + step * b / 96
            out.append(Candle(time=_BASE + timedelta(days=d, minutes=15 * b),
                              open=price, high=price + 0.5, low=price - 0.5, close=price))
    return out


def test_flip_bull_to_bear_alerts(tmp_path) -> None:
    sp = tmp_path / "regime.json"
    # Seed a bull state.
    sp.write_text(json.dumps({"regime": 1, "label": "bull"}), encoding="utf-8")
    # A falling series → bear regime → flip detected.
    out = check_regime_transition(_m15(260, 4000.0, -5.0), state_path=sp)
    assert out["label"] == "bear" and out["flipped"]
    assert "shorts now ON" in out["alert"]


def test_no_flip_when_regime_unchanged(tmp_path) -> None:
    sp = tmp_path / "regime.json"
    rising = _m15(260, 2000.0, 5.0)
    first = check_regime_transition(rising, state_path=sp)
    second = check_regime_transition(rising, state_path=sp)
    assert first["label"] == "bull"
    assert not second["flipped"]  # same regime, no repeat alert


def test_state_persists(tmp_path) -> None:
    sp = tmp_path / "regime.json"
    check_regime_transition(_m15(260, 2000.0, 5.0), state_path=sp)
    assert json.loads(sp.read_text(encoding="utf-8"))["regime"] == 1
