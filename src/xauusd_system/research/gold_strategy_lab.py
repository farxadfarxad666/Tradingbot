from __future__ import annotations

import csv
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from xauusd_system.models import Candle, PoliticalRegime
from xauusd_system.research.dataset import (
    FundamentalRow,
    PoliticalRow,
    load_fundamental_csv,
    load_political_csv,
    load_price_csv,
)
from xauusd_system.research.features import build_feature_cache, build_feature_row


@dataclass(frozen=True)
class RegimeStudy:
    regime: str
    horizon_bars: int
    sample_count: int
    avg_move_points: float
    avg_abs_move_points: float
    up_rate_pct: float
    down_rate_pct: float
    preferred_direction: str
    confidence: float


@dataclass(frozen=True)
class CandidateRule:
    name: str
    direction: str
    horizon_bars: int
    evidence: str
    conditions: list[str]
    implementation_target: str
    validation_gate: str


def build_gold_strategy_blueprint(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    fundamentals_path: str | Path = "data/raw/fundamentals.csv",
    political_path: str | Path = "data/raw/political.csv",
    political_news_path: str | Path = "data/raw/political_news.csv",
    calendar_path: str | Path = "data/raw/economic_calendar.csv",
    output_path: str | Path | None = "artifacts/gold_strategy_blueprint.json",
) -> dict[str, Any]:
    candles = load_price_csv(prices_path)
    fundamentals = _load_optional_fundamentals(fundamentals_path)
    politics = _load_optional_politics(political_path)
    political_news = _load_political_news(political_news_path)
    calendar_events = _load_calendar_events(calendar_path)
    cache = build_feature_cache(candles)

    regime_studies = _study_regimes(candles, fundamentals, politics, cache)
    macro_studies = _study_macro(candles, fundamentals, politics, cache)
    political_studies = _study_political(candles, fundamentals, politics, cache)
    news_studies = _study_news_reactions(candles, political_news, calendar_events)
    candidate_rules = _candidate_rules(regime_studies, macro_studies, political_studies, news_studies)
    blueprint = {
        "status": "gold-strategy-blueprint-ready",
        "symbol": "GOLD",
        "principle": "XAUUSD-specific system built from gold price structure, real-yield sensitivity, USD macro events, and safe-haven political/news shocks.",
        "data_coverage": _data_coverage(candles, fundamentals, politics, political_news, calendar_events),
        "gold_specific_assumptions": [
            "Gold is treated as a macro/safe-haven instrument, not a generic FX pair.",
            "Real yields and USD labor/inflation surprises are primary macro context.",
            "Political/news shocks are directional only when they create safe-haven pressure or sanctions/systemic risk.",
            "Spread is handled by session-aware RiskEngine gates and kept for execution analytics.",
            "No strategy candidate is live-approved until walk-forward validation beats the current approved baseline.",
        ],
        "regime_studies": [asdict(item) for item in regime_studies],
        "macro_studies": macro_studies,
        "political_studies": political_studies,
        "news_studies": news_studies,
        "candidate_rules": [asdict(item) for item in candidate_rules],
        "target_live_modules": [
            "GoldRegimeAgent: classify bull/bear/mixed/reclaim/reject using H1/M15 structure.",
            "GoldMacroImpulseAgent: score real-yield, jobs, inflation, Fed and USD pressure for XAUUSD.",
            "GoldPoliticalNewsAgent: convert political_news.csv categories into decayed safe-haven pressure.",
            "GoldStrategyComposer: combine regime + macro + political evidence into BUY/SELL/NO_TRADE.",
            "GoldValidationGate: reject candidates that fail walk-forward and journal-forward checks.",
        ],
        "next_code_prompt": _next_code_prompt(candidate_rules),
    }
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(blueprint, indent=2), encoding="utf-8")
    return blueprint


def _data_coverage(
    candles: list[Candle],
    fundamentals: list[FundamentalRow],
    politics: list[PoliticalRow],
    political_news: list[dict[str, Any]],
    calendar_events: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "price_rows": len(candles),
        "price_start": candles[0].time.isoformat() if candles else None,
        "price_end": candles[-1].time.isoformat() if candles else None,
        "timeframe": "M15",
        "fundamental_rows": len(fundamentals),
        "fundamental_start": fundamentals[0].time.isoformat() if fundamentals else None,
        "fundamental_end": fundamentals[-1].time.isoformat() if fundamentals else None,
        "political_rows": len(politics),
        "political_start": politics[0].time.isoformat() if politics else None,
        "political_end": politics[-1].time.isoformat() if politics else None,
        "political_news_rows": len(political_news),
        "calendar_rows": len(calendar_events),
    }


def _study_regimes(
    candles: list[Candle],
    fundamentals: list[FundamentalRow],
    politics: list[PoliticalRow],
    cache: Any,
) -> list[RegimeStudy]:
    buckets: dict[tuple[str, int], list[float]] = defaultdict(list)
    for index in range(200, len(candles) - 64):
        features = build_feature_row(candles, index, fundamentals, politics, cache)
        regime = _gold_regime(features)
        for horizon in (4, 16, 64):
            buckets[(regime, horizon)].append(candles[index + horizon].close - candles[index].close)
    studies = [_regime_study(regime, horizon, moves) for (regime, horizon), moves in buckets.items()]
    return sorted(studies, key=lambda item: (item.regime, item.horizon_bars))


def _study_macro(
    candles: list[Candle],
    fundamentals: list[FundamentalRow],
    politics: list[PoliticalRow],
    cache: Any,
) -> list[dict[str, Any]]:
    rows: dict[str, list[float]] = defaultdict(list)
    for index in range(200, len(candles) - 16):
        features = build_feature_row(candles, index, fundamentals, politics, cache)
        move = candles[index + 16].close - candles[index].close
        rows[f"real_yield:{_bucket(features['real_yield_trend'], -0.01, 0.01)}"].append(move)
        rows[f"jobs_surprise:{_bucket(features['jobs_surprise'], -0.2, 0.2)}"].append(move)
        rows[f"inflation_surprise:{_bucket(features['inflation_surprise'], -0.1, 0.1)}"].append(move)
        rows[f"fed_bias:{_bucket(features['fed_bias'], -0.1, 0.1)}"].append(move)
    return _summaries(rows, min_count=50)


def _study_political(
    candles: list[Candle],
    fundamentals: list[FundamentalRow],
    politics: list[PoliticalRow],
    cache: Any,
) -> list[dict[str, Any]]:
    rows: dict[str, list[float]] = defaultdict(list)
    for index in range(200, len(candles) - 16):
        features = build_feature_row(candles, index, fundamentals, politics, cache)
        move = candles[index + 16].close - candles[index].close
        rows[f"safe_haven:{_bucket(features['political_safe_haven_pressure'], 0.25, 0.7)}"].append(move)
        rows[f"political_regime:{features['political_regime_score']:.2f}"].append(move)
    return _summaries(rows, min_count=20)


def _study_news_reactions(
    candles: list[Candle],
    political_news: list[dict[str, Any]],
    calendar_events: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    by_category: dict[str, list[float]] = defaultdict(list)
    by_calendar: dict[str, list[float]] = defaultdict(list)
    times = [item.time for item in candles]
    for item in political_news:
        score = float(item.get("risk_score") or 0.0)
        if score < 0.1:
            continue
        index = _nearest_index(times, item["time"])
        if index is None or index + 16 >= len(candles):
            continue
        by_category[str(item.get("category") or "unknown")].append(candles[index + 16].close - candles[index].close)
    for item in calendar_events:
        if item.get("currency") != "USD" or item.get("impact") != "HIGH":
            continue
        index = _nearest_index(times, item["time"])
        if index is None or index + 4 >= len(candles):
            continue
        by_calendar[str(item.get("event") or "HIGH_USD")].append(candles[index + 4].close - candles[index].close)
    return {
        "political_news_16bar": _summaries(by_category, min_count=1)[:12],
        "high_impact_calendar_4bar": _summaries(by_calendar, min_count=1)[:12],
    }


def _candidate_rules(
    regimes: list[RegimeStudy],
    macro: list[dict[str, Any]],
    political: list[dict[str, Any]],
    news: dict[str, list[dict[str, Any]]],
) -> list[CandidateRule]:
    candidates: list[CandidateRule] = []
    for item in sorted(regimes, key=lambda row: row.confidence, reverse=True):
        if item.sample_count < 200 or item.preferred_direction == "NO_TRADE" or item.confidence < 8:
            continue
        candidates.append(
            CandidateRule(
                name=f"gold_{item.regime}_{item.horizon_bars}bar",
                direction=item.preferred_direction,
                horizon_bars=item.horizon_bars,
                evidence=(
                    f"{item.regime} {item.horizon_bars} bars: avg={item.avg_move_points} pts, "
                    f"up={item.up_rate_pct}%, down={item.down_rate_pct}%, n={item.sample_count}"
                ),
                conditions=_regime_conditions(item.regime),
                implementation_target="GoldRegimeAgent + GoldStrategyComposer",
                validation_gate="Must pass train/2025 validation/2026 forward against approved LONG+SHORT baseline.",
            )
        )
        if len(candidates) >= 4:
            break
    macro_edge = [item for item in macro if abs(float(item["avg_move_points"])) >= 1.0 and int(item["sample_count"]) >= 50]
    if macro_edge:
        best = max(macro_edge, key=lambda item: abs(float(item["avg_move_points"])))
        candidates.append(
            CandidateRule(
                name="gold_macro_impulse_filter",
                direction="BUY" if float(best["avg_move_points"]) > 0 else "SELL",
                horizon_bars=16,
                evidence=f"{best['bucket']}: avg={best['avg_move_points']} pts, n={best['sample_count']}",
                conditions=["Use macro as confirmation/filter, not standalone entry.", str(best["bucket"])],
                implementation_target="GoldMacroImpulseAgent",
                validation_gate="Must improve expectancy and reduce false positives in mixed regimes.",
            )
        )
    political_edge = [item for item in political if abs(float(item["avg_move_points"])) >= 1.0 and int(item["sample_count"]) >= 20]
    if political_edge:
        best = max(political_edge, key=lambda item: abs(float(item["avg_move_points"])))
        candidates.append(
            CandidateRule(
                name="gold_safe_haven_pressure_filter",
                direction="BUY" if float(best["avg_move_points"]) > 0 else "SELL",
                horizon_bars=16,
                evidence=f"{best['bucket']}: avg={best['avg_move_points']} pts, n={best['sample_count']}",
                conditions=["Political/news pressure must be fresh and decayed by age.", str(best["bucket"])],
                implementation_target="GoldPoliticalNewsAgent",
                validation_gate="Must not convert stale political rows into live directional bias.",
            )
        )
    news_items = news.get("political_news_16bar", [])
    if news_items:
        best = max(news_items, key=lambda item: abs(float(item["avg_move_points"])))
        candidates.append(
            CandidateRule(
                name="gold_news_category_reaction",
                direction="BUY" if float(best["avg_move_points"]) > 0 else "SELL",
                horizon_bars=16,
                evidence=f"{best['bucket']}: avg={best['avg_move_points']} pts, n={best['sample_count']}",
                conditions=["Use scored political_news.csv category only when risk_score >= 0.1.", str(best["bucket"])],
                implementation_target="GoldPoliticalNewsAgent",
                validation_gate="Must validate with enough future news samples before live approval.",
            )
        )
    return candidates


def _regime_study(regime: str, horizon: int, moves: list[float]) -> RegimeStudy:
    avg = mean(moves) if moves else 0.0
    avg_abs = mean(abs(item) for item in moves) if moves else 0.0
    up_rate = 100.0 * sum(1 for item in moves if item > 0) / len(moves) if moves else 0.0
    down_rate = 100.0 * sum(1 for item in moves if item < 0) / len(moves) if moves else 0.0
    sigma = pstdev(moves) if len(moves) > 1 else 0.0
    confidence = min(abs(avg) / sigma * 100.0, 100.0) if sigma else 0.0
    direction = "BUY" if avg > 0 and up_rate >= 52 else "SELL" if avg < 0 and down_rate >= 52 else "NO_TRADE"
    return RegimeStudy(
        regime=regime,
        horizon_bars=horizon,
        sample_count=len(moves),
        avg_move_points=round(avg, 2),
        avg_abs_move_points=round(avg_abs, 2),
        up_rate_pct=round(up_rate, 2),
        down_rate_pct=round(down_rate, 2),
        preferred_direction=direction,
        confidence=round(confidence, 2),
    )


def _gold_regime(features: dict[str, float]) -> str:
    price_above_ema50 = features["ema50_distance"] > 0
    ema50_above_ema200 = features["ema50_ema200_gap"] > 0
    strong_adx = features["adx14"] >= 28
    if ema50_above_ema200 and price_above_ema50:
        return "gold_bull_trend_strong" if strong_adx else "gold_bull_trend_soft"
    if not ema50_above_ema200 and not price_above_ema50:
        return "gold_bear_trend_strong" if strong_adx else "gold_bear_trend_soft"
    if not ema50_above_ema200 and price_above_ema50:
        return "gold_mixed_reclaim_strong" if strong_adx else "gold_mixed_reclaim_soft"
    return "gold_mixed_reject_strong" if strong_adx else "gold_mixed_reject_soft"


def _regime_conditions(regime: str) -> list[str]:
    conditions = ["classify on H1 EMA50/EMA200 and price-vs-EMA50 structure"]
    if "bull" in regime:
        conditions.extend(["EMA50 > EMA200", "price > EMA50"])
    elif "bear" in regime:
        conditions.extend(["EMA50 < EMA200", "price < EMA50"])
    elif "reclaim" in regime:
        conditions.extend(["EMA50 < EMA200", "price > EMA50"])
    elif "reject" in regime:
        conditions.extend(["EMA50 > EMA200", "price < EMA50"])
    if "strong" in regime:
        conditions.append("ADX14 >= 28")
    return conditions


def _summaries(rows: dict[str, list[float]], *, min_count: int) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for bucket, moves in rows.items():
        if len(moves) < min_count:
            continue
        avg = mean(moves)
        summaries.append(
            {
                "bucket": bucket,
                "sample_count": len(moves),
                "avg_move_points": round(avg, 2),
                "avg_abs_move_points": round(mean(abs(item) for item in moves), 2),
                "up_rate_pct": round(100.0 * sum(1 for item in moves if item > 0) / len(moves), 2),
                "down_rate_pct": round(100.0 * sum(1 for item in moves if item < 0) / len(moves), 2),
            }
        )
    return sorted(summaries, key=lambda item: abs(float(item["avg_move_points"])), reverse=True)


def _bucket(value: float, low: float, high: float) -> str:
    if value <= low:
        return "negative"
    if value >= high:
        return "positive"
    return "flat"


def _nearest_index(times: list[datetime], value: datetime) -> int | None:
    position = bisect_left(times, value)
    if position >= len(times):
        return None
    return position


def _load_optional_fundamentals(path: str | Path) -> list[FundamentalRow]:
    return load_fundamental_csv(path) if Path(path).exists() else []


def _load_optional_politics(path: str | Path) -> list[PoliticalRow]:
    return load_political_csv(path) if Path(path).exists() else []


def _load_political_news(path: str | Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                event_time = datetime.fromisoformat(str(row.get("time", "")).replace("Z", "+00:00"))
            except ValueError:
                continue
            rows.append(
                {
                    "time": event_time,
                    "source": row.get("source") or "",
                    "title": row.get("title") or "",
                    "risk_score": float(row.get("risk_score") or 0.0),
                    "category": row.get("category") or "unknown",
                }
            )
    return rows


def _load_calendar_events(path: str | Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                event_time = datetime.fromisoformat(str(row.get("time", "")).replace("Z", "+00:00"))
            except ValueError:
                continue
            rows.append(
                {
                    "time": event_time,
                    "currency": (row.get("currency") or "").upper(),
                    "impact": (row.get("impact") or "").upper(),
                    "event": row.get("event") or "",
                }
            )
    return rows


def _next_code_prompt(candidates: list[CandidateRule]) -> str:
    names = ", ".join(candidate.name for candidate in candidates[:4]) or "no candidate passed evidence gate"
    return (
        "Implement the XAUUSD-specific live strategy in stages: first add GoldRegimeAgent, "
        "then GoldMacroImpulseAgent and GoldPoliticalNewsAgent, then validate candidate rules "
        f"({names}) with walk-forward before enabling them in GoldStrategyComposer."
    )
