from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from xauusd_system.models import Candle
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.features import build_feature_cache


@dataclass(frozen=True)
class MixedRegimeRow:
    setup: str
    horizon_bars: int
    sample_count: int
    avg_move_points: float
    avg_abs_move_points: float
    up_rate_pct: float
    down_rate_pct: float
    preferred_direction: str
    confidence: float


def build_mixed_regime_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    output_path: str | Path | None = "artifacts/mixed_regime_report.json",
) -> dict[str, Any]:
    candles = load_price_csv(prices_path)
    cache = build_feature_cache(candles) if candles else None
    rows = _study_mixed_regimes(candles, cache)
    report = {
        "status": "mixed-regime-report-ready",
        "symbol": "GOLD",
        "data_coverage": {
            "price_rows": len(candles),
            "price_start": candles[0].time.isoformat() if candles else None,
            "price_end": candles[-1].time.isoformat() if candles else None,
            "timeframe": "M15",
        },
        "principle": "Study only mixed H1 GOLD regimes where classic trend alignment is unclear.",
        "rows": [asdict(row) for row in rows],
        "best_candidates": [asdict(row) for row in _best_candidates(rows)],
        "implementation_note": (
            "Only promote a mixed-regime candidate to live strategy when it also improves walk-forward "
            "and does not increase drawdown. Current live code may use high-confidence M15 breakout/breakdown "
            "only for SHORT horizon."
        ),
    }
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _study_mixed_regimes(candles: list[Candle], cache: Any) -> list[MixedRegimeRow]:
    if cache is None or len(candles) < 300:
        return []
    buckets: dict[tuple[str, int], list[float]] = defaultdict(list)
    for index in range(224, len(candles) - 64):
        setup = _mixed_setup(candles, cache, index)
        if setup is None:
            continue
        for horizon in (4, 16, 64):
            buckets[(setup, horizon)].append(candles[index + horizon].close - candles[index].close)
    rows = [_summary(setup, horizon, moves) for (setup, horizon), moves in buckets.items()]
    return sorted(rows, key=lambda item: (item.setup, item.horizon_bars))


def _mixed_setup(candles: list[Candle], cache: Any, index: int) -> str | None:
    candle = candles[index]
    ema50 = cache.ema50[index]
    ema200 = cache.ema200[index]
    adx = cache.adx14[index]
    rsi = cache.rsi14[index]
    if adx < 28:
        return None

    price_above_ema50 = candle.close > ema50
    ema50_above_ema200 = ema50 > ema200
    recent = candles[index - 24 : index]
    resistance = max(item.high for item in recent)
    support = min(item.low for item in recent)
    broke_up = candle.close > resistance
    broke_down = candle.close < support

    if not ema50_above_ema200 and price_above_ema50:
        if broke_up and rsi < 72:
            return "mixed_reclaim_breakout_buy_filter"
        if broke_down and rsi > 28:
            return "mixed_reclaim_failed_breakdown_sell_filter"
        return "mixed_reclaim_inside_range"

    if ema50_above_ema200 and not price_above_ema50:
        if broke_down and rsi > 28:
            return "mixed_reject_breakdown_sell_filter"
        if broke_up and rsi < 72:
            return "mixed_reject_failed_breakout_buy_filter"
        return "mixed_reject_inside_range"

    return None


def _summary(setup: str, horizon: int, moves: list[float]) -> MixedRegimeRow:
    avg = mean(moves) if moves else 0.0
    avg_abs = mean(abs(item) for item in moves) if moves else 0.0
    up_rate = 100.0 * sum(1 for item in moves if item > 0) / len(moves) if moves else 0.0
    down_rate = 100.0 * sum(1 for item in moves if item < 0) / len(moves) if moves else 0.0
    direction = "BUY" if avg > 0 and up_rate >= 52 else "SELL" if avg < 0 and down_rate >= 52 else "NO_TRADE"
    confidence = abs(up_rate - 50.0) * 2.0 if direction == "BUY" else abs(down_rate - 50.0) * 2.0 if direction == "SELL" else 0.0
    return MixedRegimeRow(
        setup=setup,
        horizon_bars=horizon,
        sample_count=len(moves),
        avg_move_points=round(avg, 2),
        avg_abs_move_points=round(avg_abs, 2),
        up_rate_pct=round(up_rate, 2),
        down_rate_pct=round(down_rate, 2),
        preferred_direction=direction,
        confidence=round(confidence, 2),
    )


def _best_candidates(rows: list[MixedRegimeRow]) -> list[MixedRegimeRow]:
    candidates = [
        row
        for row in rows
        if row.preferred_direction != "NO_TRADE"
        and row.sample_count >= 50
        and abs(row.avg_move_points) >= 1.0
        and row.confidence >= 5.0
    ]
    return sorted(candidates, key=lambda row: (row.confidence, abs(row.avg_move_points), row.sample_count), reverse=True)[:8]
