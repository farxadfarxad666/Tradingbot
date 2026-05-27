from __future__ import annotations

from .models import Candle


def ema(values: list[float], period: int) -> list[float]:
    """Exponential moving average seeded from the SMA of the first `period`
    values, then smoothed exponentially.

    Industry standard (TradingView, MetaTrader, most quant libraries):
    EMA is seeded from a simple-moving-average of the first `period`
    samples; only after the seed do values flow through the exponential
    smoothing. Seeding from `values[0]` (the previous implementation)
    biases EMA200 toward a single sample for the first ~200 bars and
    yields values that differ from external sources by 10-20% during
    the cold-start window. Round-3 audit #8.

    For len(values) < period we fall back to a cumulative SMA so callers
    that only ever read `result[-1]` still get something meaningful.
    """
    if not values:
        return []
    if period <= 1:
        return list(values)
    alpha = 2.0 / (period + 1.0)
    n = len(values)
    if n < period:
        # Not enough history for a proper SMA seed; emit a running average
        # of the available values so the sequence still has the right shape.
        running_total = 0.0
        result: list[float] = []
        for idx, value in enumerate(values):
            running_total += value
            result.append(running_total / (idx + 1))
        return result
    seed = sum(values[:period]) / period
    result = [values[0]]  # padding so output length matches input
    # Replicate the seed for the first `period-1` slots so result[i] for
    # i < period stays a reasonable approximation (a cumulative-SMA value)
    # without making downstream `result[-1]` consumers see jumps.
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
    if len(values) <= period:
        return 50.0
    gains: list[float] = []
    losses: list[float] = []
    for previous, current in zip(values[-period - 1 :], values[-period:]):
        change = current - previous
        gains.append(max(change, 0.0))
        losses.append(abs(min(change, 0.0)))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def adx(candles: list[Candle], period: int = 14) -> float:
    if len(candles) <= period + 1:
        return 0.0

    plus_dm: list[float] = []
    minus_dm: list[float] = []
    true_ranges: list[float] = []

    for previous, current in zip(candles, candles[1:]):
        up_move = current.high - previous.high
        down_move = previous.low - current.low
        plus_dm.append(up_move if up_move > down_move and up_move > 0 else 0.0)
        minus_dm.append(down_move if down_move > up_move and down_move > 0 else 0.0)
        true_ranges.append(
            max(
                current.high - current.low,
                abs(current.high - previous.close),
                abs(current.low - previous.close),
            )
        )

    tr_window = true_ranges[-period:]
    tr_sum = sum(tr_window)
    if tr_sum == 0:
        return 0.0

    plus_di = 100.0 * (sum(plus_dm[-period:]) / tr_sum)
    minus_di = 100.0 * (sum(minus_dm[-period:]) / tr_sum)
    denominator = plus_di + minus_di
    if denominator == 0:
        return 0.0
    return 100.0 * abs(plus_di - minus_di) / denominator


def recent_high(candles: list[Candle], lookback: int = 20) -> float:
    window = candles[-lookback:]
    return max((c.high for c in window), default=0.0)


def recent_low(candles: list[Candle], lookback: int = 20) -> float:
    window = candles[-lookback:]
    return min((c.low for c in window), default=0.0)

