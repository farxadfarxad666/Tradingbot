from __future__ import annotations

from .models import Candle


def ema(values: list[float], period: int) -> list[float]:
    """Exponential moving average seeded from the SMA of the first `period`"""
    if not values:
        return []
    if period <= 1:
        return list(values)
    alpha = 2.0 / (period + 1.0)
    n = len(values)
    if n < period:
        running_total = 0.0
        result: list[float] = []
        for idx, value in enumerate(values):
            running_total += value
            result.append(running_total / (idx + 1))
        return result
    seed = sum(values[:period]) / period
    result = [values[0]]
    for i in range(1, period):
        result.append(sum(values[: i + 1]) / (i + 1))
    result[period - 1] = seed
    last = seed
    for value in values[period:]:
        last = (value * alpha) + (last * (1.0 - alpha))
        result.append(last)
    return result


def atr(candles: list[Candle], period: int = 14) -> float:
    if len(candles) < 2:
        return 0.0
    true_ranges: list[float] = []
    for previous, current in zip(candles, candles[1:]):
        true_ranges.append(
            max(
                current.high - current.low,
                abs(current.high - previous.close),
                abs(current.low - previous.close),
            )
        )
    window = true_ranges[-period:]
    return sum(window) / len(window) if window else 0.0


def rsi(values: list[float], period: int = 14) -> float:
    """Wilder's RSI (RMA smoothing)."""
    if len(values) <= period:
        return 50.0
    diffs = [values[i] - values[i - 1] for i in range(1, len(values))]
    gains = [max(d, 0.0) for d in diffs]
    losses = [-min(d, 0.0) for d in diffs]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(diffs)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def adx(candles: list[Candle], period: int = 14) -> float:
    """Wilder's ADX with cumulative RMA smoothing on TR/+DM/-DM/DX."""
    if len(candles) <= period * 2:
        return 0.0
    plus_dm: list[float] = []
    minus_dm: list[float] = []
    true_ranges: list[float] = []
    for previous, current in zip(candles, candles[1:]):
        up_move = current.high - previous.high
        down_move = previous.low - current.low
        plus_dm.append(up_move if (up_move > down_move and up_move > 0) else 0.0)
        minus_dm.append(down_move if (down_move > up_move and down_move > 0) else 0.0)
        true_ranges.append(
            max(
                current.high - current.low,
                abs(current.high - previous.close),
                abs(current.low - previous.close),
            )
        )
    if len(true_ranges) < period:
        return 0.0

    smoothed_tr = sum(true_ranges[:period])
    smoothed_plus_dm = sum(plus_dm[:period])
    smoothed_minus_dm = sum(minus_dm[:period])
    dx_series: list[float] = []
    for i in range(period, len(true_ranges)):
        smoothed_tr = smoothed_tr - (smoothed_tr / period) + true_ranges[i]
        smoothed_plus_dm = smoothed_plus_dm - (smoothed_plus_dm / period) + plus_dm[i]
        smoothed_minus_dm = smoothed_minus_dm - (smoothed_minus_dm / period) + minus_dm[i]
        if smoothed_tr == 0:
            continue
        plus_di = 100.0 * (smoothed_plus_dm / smoothed_tr)
        minus_di = 100.0 * (smoothed_minus_dm / smoothed_tr)
        denom = plus_di + minus_di
        if denom == 0:
            dx_series.append(0.0)
            continue
        dx_series.append(100.0 * abs(plus_di - minus_di) / denom)
    if len(dx_series) < period:
        return dx_series[-1] if dx_series else 0.0
    adx_value = sum(dx_series[:period]) / period
    for i in range(period, len(dx_series)):
        adx_value = (adx_value * (period - 1) + dx_series[i]) / period
    return adx_value


def recent_high(candles: list[Candle], lookback: int = 20) -> float:
    """Highest high over the last `lookback` bars — INCLUDING the current/last bar."""
    window = candles[-lookback:]
    return max((c.high for c in window), default=0.0)


def recent_low(candles: list[Candle], lookback: int = 20) -> float:
    """Lowest low over the last `lookback` bars — INCLUDING the current/last bar."""
    window = candles[-lookback:]
    return min((c.low for c in window), default=0.0)

