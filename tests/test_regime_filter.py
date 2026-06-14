"""EMA50/200 daily regime filter — gold trend gate."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from xauusd_system.config import AppConfig
from xauusd_system.models import Candle
from xauusd_system.research.regime_filter import (
    REGIME_BEAR,
    REGIME_BULL,
    REGIME_UNKNOWN,
    daily_regime,
    regime_allows,
)
from xauusd_system.research.swing_trader import SwingTraderState
from xauusd_system.research.unified_swing_trader import make_risk_gate

_BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _m15_trend(days: int, start: float, step_per_day: float) -> list[Candle]:
    """Synthetic M15 series rising/falling step_per_day per day."""
    out: list[Candle] = []
    per_day = 96
    for d in range(days):
        day_open = start + step_per_day * d
        for b in range(per_day):
            price = day_open + (step_per_day * b / per_day)
            t = _BASE + timedelta(days=d, minutes=15 * b)
            out.append(Candle(time=t, open=price, high=price + 0.5, low=price - 0.5, close=price))
    return out


def test_regime_allows_logic() -> None:
    assert regime_allows(REGIME_BULL, "BUY") and not regime_allows(REGIME_BULL, "SELL")
    assert regime_allows(REGIME_BEAR, "SELL") and not regime_allows(REGIME_BEAR, "BUY")
    assert regime_allows(REGIME_UNKNOWN, "BUY") and regime_allows(REGIME_UNKNOWN, "SELL")


def test_daily_regime_bull_and_bear() -> None:
    assert daily_regime(_m15_trend(260, 2000.0, 5.0)) == REGIME_BULL
    assert daily_regime(_m15_trend(260, 4000.0, -5.0)) == REGIME_BEAR


def test_daily_regime_unknown_on_short_history() -> None:
    assert daily_regime(_m15_trend(20, 2000.0, 5.0)) == REGIME_UNKNOWN


def test_gate_blocks_countertrend_short_in_bull() -> None:
    gate = make_risk_gate(risk_pct=0.01)
    sig = {
        "direction": "SELL", "entry_price": 2600.0, "stop_loss": 2620.0, "atr": 10.0,
        "bar_time": "2026-06-10T10:00:00+00:00", "regime": REGIME_BULL,
    }
    allow, reason, _ = gate("daily_swing", sig, SwingTraderState(balance=50_000.0))
    assert not allow and "regime_filter" in reason


def test_gate_allows_trend_aligned_long_in_bull() -> None:
    gate = make_risk_gate(risk_pct=0.01)
    sig = {
        "direction": "BUY", "entry_price": 2600.0, "stop_loss": 2580.0, "atr": 10.0,
        "bar_time": "2026-06-10T10:00:00+00:00", "regime": REGIME_BULL,
    }
    allow, reason, lot = gate("daily_swing", sig, SwingTraderState(balance=50_000.0))
    assert allow and reason == "ok" and lot and lot > 0
