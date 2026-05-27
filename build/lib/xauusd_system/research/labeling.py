from __future__ import annotations

from xauusd_system.models import Candle


def label_future_return(
    candles: list[Candle],
    index: int,
    horizon_bars: int = 12,
    threshold: float = 0.0025,
) -> tuple[str, float]:
    future_index = index + horizon_bars
    if future_index >= len(candles):
        return "NEUTRAL", 0.0
    current = candles[index].close
    future = candles[future_index].close
    future_return = (future / current) - 1.0 if current else 0.0
    if future_return >= threshold:
        return "BUY", future_return
    if future_return <= -threshold:
        return "SELL", future_return
    return "NEUTRAL", future_return

