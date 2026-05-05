from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from xauusd_system.indicators import adx, atr, ema, rsi
from xauusd_system.models import Candle
from xauusd_system.research.dataset import FundamentalRow, PoliticalRow


@dataclass(frozen=True)
class FeatureCache:
    ema50: list[float]
    ema200: list[float]
    atr14: list[float]
    adx14: list[float]
    rsi14: list[float]


def build_feature_cache(candles: list[Candle]) -> FeatureCache:
    closes = [item.close for item in candles]
    return FeatureCache(
        ema50=ema(closes, 50),
        ema200=ema(closes, 200),
        atr14=_rolling_atr(candles, 14),
        adx14=_rolling_adx(candles, 14),
        rsi14=_rolling_rsi(closes, 14),
    )


def build_feature_row(
    candles: list[Candle],
    index: int,
    fundamentals: list[FundamentalRow],
    politics: list[PoliticalRow],
    cache: FeatureCache | None = None,
) -> dict[str, float]:
    current = candles[index]
    previous = candles[index - 1]
    if cache is None:
        window = candles[: index + 1]
        closes = [item.close for item in window]
        ema50 = ema(closes, 50)[-1]
        ema200 = ema(closes, 200)[-1]
        atr14 = atr(window, 14)
        adx14 = adx(window, 14)
        rsi14 = rsi(closes, 14)
    else:
        ema50 = cache.ema50[index]
        ema200 = cache.ema200[index]
        atr14 = cache.atr14[index]
        adx14 = cache.adx14[index]
        rsi14 = cache.rsi14[index]
    fundamental = _latest_fundamental(current, fundamentals)
    political = _latest_political(current, politics)

    return {
        "return_1": (current.close / previous.close) - 1.0,
        "range_pct": ((current.high - current.low) / current.close) if current.close else 0.0,
        "ema50_distance": (current.close / ema50) - 1.0 if ema50 else 0.0,
        "ema200_distance": (current.close / ema200) - 1.0 if ema200 else 0.0,
        "ema50_ema200_gap": (ema50 / ema200) - 1.0 if ema200 else 0.0,
        "atr14_pct": atr14 / current.close if current.close else 0.0,
        "adx14": adx14,
        "rsi14": rsi14,
        "dxy_trend": fundamental.dxy_trend if fundamental else 0.0,
        "us10y_trend": fundamental.us10y_trend if fundamental else 0.0,
        "real_yield_trend": fundamental.real_yield_trend if fundamental else 0.0,
        "fed_bias": fundamental.fed_bias if fundamental else 0.0,
        "inflation_surprise": fundamental.inflation_surprise if fundamental else 0.0,
        "jobs_surprise": fundamental.jobs_surprise if fundamental else 0.0,
        "political_safe_haven_pressure": political.safe_haven_pressure if political else 0.0,
        "political_regime_score": _regime_score(political.regime.value if political else "NORMAL"),
    }


def _latest_fundamental(candle: Candle, rows: list[FundamentalRow]) -> FundamentalRow | None:
    if not rows:
        return None
    times = [row.time for row in rows]
    position = bisect_right(times, candle.time) - 1
    return rows[position] if position >= 0 else None


def _latest_political(candle: Candle, rows: list[PoliticalRow]) -> PoliticalRow | None:
    if not rows:
        return None
    times = [row.time for row in rows]
    position = bisect_right(times, candle.time) - 1
    return rows[position] if position >= 0 else None


def _regime_score(regime: str) -> float:
    return {
        "NORMAL": 0.0,
        "CAUTION": 0.35,
        "HIGH": 0.7,
        "EXTREME": 1.0,
    }.get(regime, 0.0)


def _rolling_atr(candles: list[Candle], period: int) -> list[float]:
    values = [0.0] * len(candles)
    true_ranges = [0.0] * len(candles)
    for index in range(1, len(candles)):
        previous = candles[index - 1]
        current = candles[index]
        true_ranges[index] = max(
            current.high - current.low,
            abs(current.high - previous.close),
            abs(current.low - previous.close),
        )
    rolling_sum = 0.0
    for index, value in enumerate(true_ranges):
        rolling_sum += value
        if index > period:
            rolling_sum -= true_ranges[index - period]
        window = min(index, period)
        values[index] = rolling_sum / window if window else 0.0
    return values


def _rolling_rsi(closes: list[float], period: int) -> list[float]:
    values = [50.0] * len(closes)
    gains = [0.0] * len(closes)
    losses = [0.0] * len(closes)
    for index in range(1, len(closes)):
        change = closes[index] - closes[index - 1]
        gains[index] = max(change, 0.0)
        losses[index] = abs(min(change, 0.0))
    gain_sum = 0.0
    loss_sum = 0.0
    for index in range(1, len(closes)):
        gain_sum += gains[index]
        loss_sum += losses[index]
        if index > period:
            gain_sum -= gains[index - period]
            loss_sum -= losses[index - period]
        if index >= period:
            avg_gain = gain_sum / period
            avg_loss = loss_sum / period
            if avg_loss == 0:
                values[index] = 100.0
            else:
                rs = avg_gain / avg_loss
                values[index] = 100.0 - (100.0 / (1.0 + rs))
    return values


def _rolling_adx(candles: list[Candle], period: int) -> list[float]:
    values = [0.0] * len(candles)
    plus_dm = [0.0] * len(candles)
    minus_dm = [0.0] * len(candles)
    true_ranges = [0.0] * len(candles)
    for index in range(1, len(candles)):
        previous = candles[index - 1]
        current = candles[index]
        up_move = current.high - previous.high
        down_move = previous.low - current.low
        plus_dm[index] = up_move if up_move > down_move and up_move > 0 else 0.0
        minus_dm[index] = down_move if down_move > up_move and down_move > 0 else 0.0
        true_ranges[index] = max(
            current.high - current.low,
            abs(current.high - previous.close),
            abs(current.low - previous.close),
        )
    plus_sum = minus_sum = tr_sum = 0.0
    for index in range(1, len(candles)):
        plus_sum += plus_dm[index]
        minus_sum += minus_dm[index]
        tr_sum += true_ranges[index]
        if index > period:
            plus_sum -= plus_dm[index - period]
            minus_sum -= minus_dm[index - period]
            tr_sum -= true_ranges[index - period]
        if index >= period and tr_sum:
            plus_di = 100.0 * (plus_sum / tr_sum)
            minus_di = 100.0 * (minus_sum / tr_sum)
            denominator = plus_di + minus_di
            values[index] = 100.0 * abs(plus_di - minus_di) / denominator if denominator else 0.0
    return values
