from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

from xauusd_system.indicators import adx, atr, ema, rsi
from xauusd_system.models import Bias, Candle


@dataclass(frozen=True)
class Pivot:
    index: int
    kind: str
    price: float


@dataclass(frozen=True)
class StructureOpinion:
    bias: Bias
    confidence: int
    reason: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class IndicatorDiscoveryRow:
    indicator: str
    rule: str
    direction: str
    horizon_bars: int
    sample_count: int
    winrate_pct: float
    avg_move_points: float
    avg_abs_move_points: float
    score: float
    recommendation: str


FIB_RATIOS = (0.236, 0.382, 0.5, 0.618, 0.786)


def build_structure_opinion(candles_h1: list[Candle], candles_m15: list[Candle]) -> StructureOpinion:
    if len(candles_h1) < 200 or len(candles_m15) < 80:
        return StructureOpinion(
            bias=Bias.NEUTRAL,
            confidence=0,
            reason="not enough candle history for Fibonacci/Elliott structure",
            metadata={},
        )

    h1_closes = [item.close for item in candles_h1]
    ema50 = ema(h1_closes, 50)[-1]
    ema200 = ema(h1_closes, 200)[-1]
    trend_adx = adx(candles_h1, 14)
    price = candles_m15[-1].close
    trend_bias = Bias.BUY if ema50 > ema200 and price > ema50 else Bias.SELL if ema50 < ema200 and price < ema50 else Bias.NEUTRAL
    fib = fibonacci_context(candles_m15, lookback=96)
    elliott = elliott_wave_context(candles_m15, lookback=144)

    score = 0
    reasons: list[str] = []
    if trend_bias == Bias.BUY:
        score += 18
        reasons.append("H1 trend supports BUY")
    elif trend_bias == Bias.SELL:
        score -= 18
        reasons.append("H1 trend supports SELL")
    else:
        reasons.append("H1 trend is mixed")

    if fib["in_retracement_zone"] and trend_bias == Bias.BUY:
        score += 28
        reasons.append(f"price is near Fibonacci retracement {fib['nearest_ratio']}")
    elif fib["in_retracement_zone"] and trend_bias == Bias.SELL:
        score -= 28
        reasons.append(f"price is near Fibonacci retracement {fib['nearest_ratio']}")

    pattern = str(elliott["pattern"])
    if pattern.startswith("bull"):
        score += 22
        reasons.append(pattern)
    elif pattern.startswith("bear"):
        score -= 22
        reasons.append(pattern)
    else:
        reasons.append(pattern)

    if trend_adx >= 25:
        score += 8 if score > 0 else -8 if score < 0 else 0
        reasons.append("ADX confirms directional structure")

    confidence = min(abs(score), 78)
    bias = Bias.BUY if score >= 45 else Bias.SELL if score <= -45 else Bias.NEUTRAL
    return StructureOpinion(
        bias=bias,
        confidence=int(confidence),
        reason=", ".join(reasons),
        metadata={
            "ema50_h1": round(ema50, 5),
            "ema200_h1": round(ema200, 5),
            "adx_h1": round(trend_adx, 5),
            "trend_bias": trend_bias.value,
            "fibonacci": fib,
            "elliott": elliott,
            "advisory_only": True,
        },
    )


def fibonacci_context(candles: list[Candle], lookback: int = 96) -> dict[str, Any]:
    window = candles[-lookback:] if len(candles) >= lookback else candles
    if len(window) < 20:
        return {
            "lookback": len(window),
            "range_low": None,
            "range_high": None,
            "position": None,
            "nearest_ratio": None,
            "distance_to_ratio": None,
            "in_retracement_zone": False,
        }
    high = max(item.high for item in window)
    low = min(item.low for item in window)
    range_size = high - low
    price = window[-1].close
    if range_size <= 0:
        position = 0.5
    else:
        position = (price - low) / range_size
    nearest = min(FIB_RATIOS, key=lambda ratio: abs(position - ratio))
    distance = abs(position - nearest)
    tolerance = max(0.035, min(0.08, atr(window, 14) / range_size if range_size else 0.035))
    return {
        "lookback": len(window),
        "range_low": round(low, 5),
        "range_high": round(high, 5),
        "range_points": round(range_size, 5),
        "position": round(position, 5),
        "nearest_ratio": nearest,
        "distance_to_ratio": round(distance, 5),
        "tolerance": round(tolerance, 5),
        "in_retracement_zone": distance <= tolerance,
    }


def elliott_wave_context(candles: list[Candle], lookback: int = 144) -> dict[str, Any]:
    window = candles[-lookback:] if len(candles) >= lookback else candles
    pivots = swing_pivots(window, radius=3)
    if len(pivots) < 5:
        return {
            "lookback": len(window),
            "pattern": "not_enough_swings",
            "pivot_count": len(pivots),
            "pivots": [asdict(item) for item in pivots[-6:]],
        }
    clean = _alternating_pivots(pivots)
    recent = clean[-5:]
    highs = [item.price for item in recent if item.kind == "H"]
    lows = [item.price for item in recent if item.kind == "L"]
    pattern = "corrective_or_unclear"
    if len(highs) >= 2 and len(lows) >= 2:
        higher_highs = all(left < right for left, right in zip(highs, highs[1:]))
        higher_lows = all(left < right for left, right in zip(lows, lows[1:]))
        lower_highs = all(left > right for left, right in zip(highs, highs[1:]))
        lower_lows = all(left > right for left, right in zip(lows, lows[1:]))
        if higher_highs and higher_lows:
            pattern = "bull_impulse_candidate"
        elif lower_highs and lower_lows:
            pattern = "bear_impulse_candidate"
    return {
        "lookback": len(window),
        "pattern": pattern,
        "pivot_count": len(clean),
        "pivots": [asdict(item) for item in clean[-6:]],
    }


def swing_pivots(candles: list[Candle], radius: int = 3) -> list[Pivot]:
    if len(candles) < radius * 2 + 1:
        return []
    baseline_atr = atr(candles, 14)
    min_separation = max(baseline_atr * 0.35, 0.01)
    pivots: list[Pivot] = []
    for index in range(radius, len(candles) - radius):
        candle = candles[index]
        left_right = candles[index - radius : index] + candles[index + 1 : index + radius + 1]
        if candle.high >= max(item.high for item in left_right):
            _append_pivot(pivots, Pivot(index=index, kind="H", price=candle.high), min_separation)
        if candle.low <= min(item.low for item in left_right):
            _append_pivot(pivots, Pivot(index=index, kind="L", price=candle.low), min_separation)
    return pivots


def discover_indicator_edges(candles: list[Candle], horizon_bars: int = 16) -> list[IndicatorDiscoveryRow]:
    if len(candles) < 260:
        return []
    closes = [item.close for item in candles]
    ema50_values = ema(closes, 50)
    ema200_values = ema(closes, 200)
    rsi_values = _rolling_rsi(closes, 14)
    adx_values = _rolling_adx(candles, 14)
    rows: list[IndicatorDiscoveryRow] = []
    outcomes: dict[tuple[str, str, str], list[float]] = {}
    start = 224
    end = len(candles) - horizon_bars
    for index in range(start, end):
        candle = candles[index]
        window = candles[max(0, index - 96) : index + 1]
        current_rsi = rsi_values[index]
        current_adx = adx_values[index]
        fib = fibonacci_context(window, lookback=96)
        elliott = elliott_wave_context(candles[max(0, index - 144) : index + 1], lookback=144)
        move = candles[index + horizon_bars].close - candle.close
        ema_bull = candle.close > ema50_values[index] > ema200_values[index]
        ema_bear = candle.close < ema50_values[index] < ema200_values[index]
        breakout_up = candle.close > max(item.high for item in candles[index - 24 : index])
        breakdown_down = candle.close < min(item.low for item in candles[index - 24 : index])

        _maybe_add(outcomes, ("EMA", "ema50_ema200_trend", "BUY"), move, ema_bull)
        _maybe_add(outcomes, ("EMA", "ema50_ema200_trend", "SELL"), -move, ema_bear)
        _maybe_add(outcomes, ("ADX+EMA", "trend_with_adx_ge_25", "BUY"), move, ema_bull and current_adx >= 25)
        _maybe_add(outcomes, ("ADX+EMA", "trend_with_adx_ge_25", "SELL"), -move, ema_bear and current_adx >= 25)
        _maybe_add(outcomes, ("RSI", "trend_pullback_rsi", "BUY"), move, ema_bull and 38 <= current_rsi <= 52)
        _maybe_add(outcomes, ("RSI", "trend_pullback_rsi", "SELL"), -move, ema_bear and 48 <= current_rsi <= 62)
        _maybe_add(outcomes, ("Fibonacci", "trend_retracement_zone", "BUY"), move, ema_bull and bool(fib["in_retracement_zone"]))
        _maybe_add(outcomes, ("Fibonacci", "trend_retracement_zone", "SELL"), -move, ema_bear and bool(fib["in_retracement_zone"]))
        _maybe_add(outcomes, ("Elliott", "impulse_candidate", "BUY"), move, str(elliott["pattern"]).startswith("bull"))
        _maybe_add(outcomes, ("Elliott", "impulse_candidate", "SELL"), -move, str(elliott["pattern"]).startswith("bear"))
        _maybe_add(outcomes, ("Breakout", "m15_24_bar_breakout", "BUY"), move, breakout_up)
        _maybe_add(outcomes, ("Breakout", "m15_24_bar_breakdown", "SELL"), -move, breakdown_down)

    for (indicator, rule, direction), values in outcomes.items():
        rows.append(_summarize_indicator(indicator, rule, direction, horizon_bars, values))
    return sorted(rows, key=lambda item: (item.score, item.sample_count), reverse=True)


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
            values[index] = 100.0 if avg_loss == 0 else 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss)))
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


def _append_pivot(pivots: list[Pivot], pivot: Pivot, min_separation: float) -> None:
    if not pivots:
        pivots.append(pivot)
        return
    last = pivots[-1]
    if pivot.kind == last.kind:
        if (pivot.kind == "H" and pivot.price > last.price) or (pivot.kind == "L" and pivot.price < last.price):
            pivots[-1] = pivot
        return
    if abs(pivot.price - last.price) >= min_separation:
        pivots.append(pivot)


def _alternating_pivots(pivots: list[Pivot]) -> list[Pivot]:
    clean: list[Pivot] = []
    for pivot in pivots:
        _append_pivot(clean, pivot, 0.0)
    return clean


def _maybe_add(
    outcomes: dict[tuple[str, str, str], list[float]],
    key: tuple[str, str, str],
    signed_move: float,
    condition: bool,
) -> None:
    if condition:
        outcomes.setdefault(key, []).append(signed_move)


def _summarize_indicator(
    indicator: str,
    rule: str,
    direction: str,
    horizon_bars: int,
    values: list[float],
) -> IndicatorDiscoveryRow:
    avg = mean(values) if values else 0.0
    avg_abs = mean(abs(item) for item in values) if values else 0.0
    winrate = 100.0 * sum(1 for item in values if item > 0) / len(values) if values else 0.0
    sample_factor = min(len(values) / 100.0, 1.0)
    edge_score = max(avg, 0.0) * sample_factor + max(winrate - 50.0, 0.0) * 0.15
    recommendation = "candidate" if len(values) >= 50 and avg > 0 and winrate >= 52.0 else "watch" if len(values) >= 20 else "too_small"
    return IndicatorDiscoveryRow(
        indicator=indicator,
        rule=rule,
        direction=direction,
        horizon_bars=horizon_bars,
        sample_count=len(values),
        winrate_pct=round(winrate, 2),
        avg_move_points=round(avg, 2),
        avg_abs_move_points=round(avg_abs, 2),
        score=round(edge_score, 4),
        recommendation=recommendation,
    )
