"""TrendContextAgent — higher-timeframe (D1+H4) trend authority."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from xauusd_system.agents.trend_context import TrendContextAgent
from xauusd_system.models import Bias, Candle, MacroState, MarketSnapshot, PoliticalState, Tick


def _series(n: int, start: float, step: float) -> list[Candle]:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        price = start + step * i
        out.append(Candle(time=base + timedelta(days=i), open=price, high=price + 1, low=price - 1, close=price + step * 0.5))
    return out


def _snapshot(d1: list[Candle], h4: list[Candle], price: float) -> MarketSnapshot:
    now = datetime(2026, 4, 1, tzinfo=timezone.utc)
    return MarketSnapshot(
        symbol="XAUUSD",
        tick=Tick(time=now, bid=price, ask=price),
        candles_m5=[], candles_m15=[], candles_h1=[],
        candles_h4=h4, candles_d1=d1,
        macro=MacroState(), political=PoliticalState(),
    )


def test_aligned_uptrend_votes_buy() -> None:
    d1 = _series(80, 2000.0, 5.0)   # rising
    h4 = _series(80, 2000.0, 5.0)
    dec = TrendContextAgent().analyze(_snapshot(d1, h4, price=2450.0))
    assert dec.bias == Bias.BUY
    assert dec.confidence >= 60


def test_aligned_downtrend_votes_sell() -> None:
    d1 = _series(80, 3000.0, -5.0)  # falling
    h4 = _series(80, 3000.0, -5.0)
    dec = TrendContextAgent().analyze(_snapshot(d1, h4, price=2550.0))
    assert dec.bias == Bias.SELL


def test_insufficient_history_is_neutral() -> None:
    dec = TrendContextAgent().analyze(_snapshot(_series(10, 2000, 5), _series(10, 2000, 5), 2050.0))
    assert dec.bias == Bias.NEUTRAL
    assert dec.confidence == 0
