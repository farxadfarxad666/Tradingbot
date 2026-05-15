from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from xauusd_system.models import Candle
from xauusd_system.research.dataset import (
    FundamentalRow,
    PoliticalRow,
    load_fundamental_csv,
    load_political_csv,
    load_price_csv,
)
from xauusd_system.research.features import FeatureCache, build_feature_cache, build_feature_row


Predicate = Callable[[dict[str, float]], bool]


@dataclass(frozen=True)
class StrategyRule:
    key: str
    family: str
    description: str
    predicates: tuple[Predicate, ...]
    features: tuple[str, ...]

    def matches(self, features: dict[str, float]) -> bool:
        return all(predicate(features) for predicate in self.predicates)


@dataclass(frozen=True)
class RuleStats:
    sample_count: int
    wins: int
    losses: int
    winrate_pct: float
    avg_net_points: float
    total_net_points: float
    best_points: float
    worst_points: float


@dataclass(frozen=True)
class StrategyCandidate:
    rule_key: str
    family: str
    direction: str
    description: str
    features: tuple[str, ...]
    train: RuleStats
    validation: RuleStats
    forward: RuleStats
    score: float
    recommendation: str
    rationale: str


def build_strategy_miner_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    fundamentals_path: str | Path = "data/raw/fundamentals.csv",
    political_path: str | Path = "data/raw/political.csv",
    output_path: str | Path | None = "artifacts/strategy_miner.json",
    use_cache: bool = True,
    horizon_bars: int = 16,
    step: int = 4,
    cost_points: float = 60.0,
) -> dict[str, Any]:
    target = Path(output_path) if output_path else None
    if use_cache and target is not None:
        cached = _load_cached_report(target)
        if cached is not None:
            return cached

    candles = load_price_csv(prices_path)
    fundamentals = load_fundamental_csv(fundamentals_path) if Path(fundamentals_path).exists() else []
    politics = load_political_csv(political_path) if Path(political_path).exists() else []
    candidates = mine_strategy_candidates(
        candles,
        fundamentals=fundamentals,
        politics=politics,
        horizon_bars=horizon_bars,
        step=step,
        cost_points=cost_points,
    )
    report = _report_payload(candles, candidates, horizon_bars=horizon_bars, step=step, cost_points=cost_points)
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def mine_strategy_candidates(
    candles: list[Candle],
    *,
    fundamentals: list[FundamentalRow] | None = None,
    politics: list[PoliticalRow] | None = None,
    horizon_bars: int = 16,
    step: int = 4,
    cost_points: float = 60.0,
    point: float = 0.01,
) -> list[StrategyCandidate]:
    if len(candles) <= horizon_bars + 220:
        return []
    fundamentals = fundamentals or []
    politics = politics or []
    cache = build_feature_cache(candles)
    rows = _feature_rows(candles, fundamentals, politics, cache, horizon_bars=horizon_bars, step=step, point=point)
    rules = _candidate_rules()
    candidates: list[StrategyCandidate] = []
    for rule in rules:
        for direction in ("BUY", "SELL"):
            train = _stats_for(rows, rule, direction, "train", cost_points)
            validation = _stats_for(rows, rule, direction, "validation", cost_points)
            forward = _stats_for(rows, rule, direction, "forward", cost_points)
            score = _candidate_score(train, validation, forward)
            recommendation, rationale = _recommendation(train, validation, forward, score)
            candidates.append(
                StrategyCandidate(
                    rule_key=rule.key,
                    family=rule.family,
                    direction=direction,
                    description=rule.description,
                    features=rule.features,
                    train=train,
                    validation=validation,
                    forward=forward,
                    score=score,
                    recommendation=recommendation,
                    rationale=rationale,
                )
            )
    return sorted(candidates, key=lambda item: item.score, reverse=True)


def _feature_rows(
    candles: list[Candle],
    fundamentals: list[FundamentalRow],
    politics: list[PoliticalRow],
    cache: FeatureCache,
    *,
    horizon_bars: int,
    step: int,
    point: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    start = 220
    stop = len(candles) - horizon_bars
    split_by_date = _has_calendar_splits(candles)
    for index in range(start, stop, max(1, step)):
        current = candles[index]
        future = candles[index + horizon_bars]
        features = build_feature_row(candles, index, fundamentals, politics, cache)
        features["hour_utc"] = float(current.time.hour)
        features["trend_bull"] = 1.0 if features["ema50_distance"] > 0 and features["ema50_ema200_gap"] > 0 else 0.0
        features["trend_bear"] = 1.0 if features["ema50_distance"] < 0 and features["ema50_ema200_gap"] < 0 else 0.0
        features["range_regime"] = 1.0 if features["adx14"] < 22 else 0.0
        features["high_volatility"] = 1.0 if features["atr14_pct"] >= 0.0025 else 0.0
        move_points = (future.close - current.close) / point if point else 0.0
        rows.append(
            {
                "time": current.time,
                "index": index,
                "split": _split_for(current.time, index, start, stop, split_by_date=split_by_date),
                "features": features,
                "move_points": move_points,
            }
        )
    return rows


def _candidate_rules() -> list[StrategyRule]:
    base = [
        _rule("trend_bull", "technical", "Price above EMA50 and EMA50 above EMA200", ("trend_bull",), lambda f: f["trend_bull"] > 0),
        _rule("trend_bear", "technical", "Price below EMA50 and EMA50 below EMA200", ("trend_bear",), lambda f: f["trend_bear"] > 0),
        _rule("strong_adx", "technical", "ADX >= 35 trend strength", ("adx14",), lambda f: f["adx14"] >= 35),
        _rule("weak_adx_range", "technical", "ADX < 22 range/chop regime", ("adx14",), lambda f: f["adx14"] < 22),
        _rule("rsi_oversold", "technical", "RSI <= 30 oversold", ("rsi14",), lambda f: f["rsi14"] <= 30),
        _rule("rsi_buy_zone", "technical", "RSI 30-45 pullback zone", ("rsi14",), lambda f: 30 < f["rsi14"] <= 45),
        _rule("rsi_mid_zone", "technical", "RSI 45-55 balanced zone", ("rsi14",), lambda f: 45 < f["rsi14"] <= 55),
        _rule("rsi_sell_zone", "technical", "RSI 55-70 momentum zone", ("rsi14",), lambda f: 55 < f["rsi14"] <= 70),
        _rule("rsi_overbought", "technical", "RSI >= 70 overbought", ("rsi14",), lambda f: f["rsi14"] >= 70),
        _rule("dxy_positive", "fundamental", "DXY trend positive", ("dxy_trend",), lambda f: f["dxy_trend"] >= 0.05),
        _rule("dxy_negative", "fundamental", "DXY trend negative", ("dxy_trend",), lambda f: f["dxy_trend"] <= -0.05),
        _rule("real_yield_positive", "fundamental", "Real yield trend positive", ("real_yield_trend",), lambda f: f["real_yield_trend"] >= 0.01),
        _rule("real_yield_negative", "fundamental", "Real yield trend negative", ("real_yield_trend",), lambda f: f["real_yield_trend"] <= -0.01),
        _rule("strong_jobs", "fundamental", "Jobs surprise positive", ("jobs_surprise",), lambda f: f["jobs_surprise"] >= 0.2),
        _rule("weak_jobs", "fundamental", "Jobs surprise negative", ("jobs_surprise",), lambda f: f["jobs_surprise"] <= -0.2),
        _rule("safe_haven_pressure", "political", "Political safe-haven pressure >= 0.25", ("political_safe_haven_pressure",), lambda f: f["political_safe_haven_pressure"] >= 0.25),
        _rule("political_risk", "political", "Political regime caution or worse", ("political_regime_score",), lambda f: f["political_regime_score"] >= 0.35),
        _rule("london_ny_overlap", "session", "London/New York overlap 12-16 UTC", ("hour_utc",), lambda f: 12 <= f["hour_utc"] <= 16),
        _rule("late_us_session", "session", "Late US session 18-21 UTC", ("hour_utc",), lambda f: 18 <= f["hour_utc"] <= 21),
        _rule(
            "bear_macro_alignment",
            "combo",
            "Bear trend with USD/real-yield pressure",
            ("trend_bear", "dxy_trend", "real_yield_trend"),
            lambda f: f["trend_bear"] > 0 and (f["dxy_trend"] >= 0.05 or f["real_yield_trend"] >= 0.01),
        ),
        _rule(
            "bull_macro_alignment",
            "combo",
            "Bull trend with weaker USD/real-yields",
            ("trend_bull", "dxy_trend", "real_yield_trend"),
            lambda f: f["trend_bull"] > 0 and (f["dxy_trend"] <= -0.05 or f["real_yield_trend"] <= -0.01),
        ),
        _rule(
            "range_oversold_reversion",
            "combo",
            "Range regime with oversold RSI",
            ("range_regime", "rsi14"),
            lambda f: f["range_regime"] > 0 and f["rsi14"] <= 35,
        ),
        _rule(
            "range_overbought_reversion",
            "combo",
            "Range regime with overbought RSI",
            ("range_regime", "rsi14"),
            lambda f: f["range_regime"] > 0 and f["rsi14"] >= 65,
        ),
    ]
    return base + _mined_combo_rules(base)


def _rule(key: str, family: str, description: str, features: tuple[str, ...], predicate: Predicate) -> StrategyRule:
    return StrategyRule(key=key, family=family, description=description, predicates=(predicate,), features=features)


def _mined_combo_rules(base: list[StrategyRule]) -> list[StrategyRule]:
    by_key = {rule.key: rule for rule in base}
    technical_keys = (
        "trend_bull",
        "trend_bear",
        "strong_adx",
        "weak_adx_range",
        "rsi_oversold",
        "rsi_buy_zone",
        "rsi_mid_zone",
        "rsi_sell_zone",
        "rsi_overbought",
    )
    macro_keys = (
        "dxy_positive",
        "dxy_negative",
        "real_yield_positive",
        "real_yield_negative",
        "strong_jobs",
        "weak_jobs",
        "safe_haven_pressure",
        "political_risk",
    )
    session_keys = ("london_ny_overlap", "late_us_session")
    combo_pairs: list[tuple[str, str, str]] = []
    combo_pairs.extend(("tech_macro", left, right) for left in technical_keys for right in macro_keys)
    combo_pairs.extend(("tech_session", left, right) for left in technical_keys for right in session_keys)
    combo_pairs.extend(("macro_session", left, right) for left in macro_keys for right in session_keys)

    combos: list[StrategyRule] = []
    for family, left_key, right_key in combo_pairs:
        left = by_key[left_key]
        right = by_key[right_key]
        combos.append(
            StrategyRule(
                key=f"{left.key}__{right.key}",
                family=family,
                description=f"{left.description} AND {right.description}",
                predicates=left.predicates + right.predicates,
                features=tuple(dict.fromkeys(left.features + right.features)),
            )
        )
    return combos


def _stats_for(
    rows: list[dict[str, Any]],
    rule: StrategyRule,
    direction: str,
    split: str,
    cost_points: float,
) -> RuleStats:
    values: list[float] = []
    for row in rows:
        if row["split"] != split or not rule.matches(row["features"]):
            continue
        gross = float(row["move_points"]) if direction == "BUY" else -float(row["move_points"])
        values.append(gross - cost_points)
    if not values:
        return RuleStats(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    wins = sum(1 for value in values if value > 0)
    losses = len(values) - wins
    total = sum(values)
    return RuleStats(
        sample_count=len(values),
        wins=wins,
        losses=losses,
        winrate_pct=round(wins / len(values) * 100.0, 2),
        avg_net_points=round(total / len(values), 2),
        total_net_points=round(total, 2),
        best_points=round(max(values), 2),
        worst_points=round(min(values), 2),
    )


def _candidate_score(train: RuleStats, validation: RuleStats, forward: RuleStats) -> float:
    sample_penalty = 0.0
    for stats in (train, validation, forward):
        if 0 < stats.sample_count < 20:
            sample_penalty += 20.0
    if train.sample_count == 0:
        return -9999.0
    score = train.avg_net_points * 0.15
    score += validation.avg_net_points * 0.30 if validation.sample_count else -20.0
    score += forward.avg_net_points * 0.55 if forward.sample_count else -30.0
    score += min(train.sample_count, 200) / 200.0 * 5.0
    return round(score - sample_penalty, 2)


def _recommendation(train: RuleStats, validation: RuleStats, forward: RuleStats, score: float) -> tuple[str, str]:
    if min(train.sample_count, validation.sample_count, forward.sample_count) >= 20:
        if train.avg_net_points > 0 and validation.avg_net_points > 0 and forward.avg_net_points > 0:
            return "candidate", "positive net points survived train, validation, and forward"
        if forward.avg_net_points < 0:
            return "reject", "forward window is negative after estimated costs"
    if train.avg_net_points > 0 and score > 0:
        return "watch", "historically interesting but needs more forward evidence"
    return "reject", "insufficient or negative evidence"


def _report_payload(
    candles: list[Candle],
    candidates: list[StrategyCandidate],
    *,
    horizon_bars: int,
    step: int,
    cost_points: float,
) -> dict[str, Any]:
    top = [asdict(item) for item in candidates[:30]]
    approved = [item for item in candidates if item.recommendation == "candidate"]
    return {
        "status": "strategy-miner-ready",
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "symbol": "GOLD",
        "data_coverage": {
            "price_rows": len(candles),
            "price_start": candles[0].time.isoformat() if candles else None,
            "price_end": candles[-1].time.isoformat() if candles else None,
            "timeframe": "M15",
        },
        "method": {
            "horizon_bars": horizon_bars,
            "step": step,
            "estimated_cost_points": cost_points,
            "splits": ["train", "validation", "forward"],
            "principle": "Rules are mined from history but must survive validation and forward before live code changes.",
        },
        "candidate_count": len(candidates),
        "approved_candidate_count": len(approved),
        "top_candidates": top,
        "approved_candidates": [asdict(item) for item in approved[:10]],
        "self_development_queue": _self_development_queue(candidates),
    }


def _self_development_queue(candidates: list[StrategyCandidate]) -> list[dict[str, Any]]:
    queue: list[dict[str, Any]] = []
    for item in candidates:
        if item.recommendation != "candidate":
            continue
        queue.append(
            {
                "type": "strategy_patch_prompt",
                "priority": "high" if item.score > 20 else "medium",
                "rule_key": item.rule_key,
                "direction": item.direction,
                "prompt": (
                    f"Implement {item.direction} rule '{item.rule_key}' as advisory strategy candidate. "
                    "Do not enable live trading until rolling walk-forward confirms it beats baseline."
                ),
                "validation_required": [
                    "unit tests for BUY/SELL/NO_TRADE behavior",
                    "rolling walk-forward train/validation/forward report",
                    "live-shadow quarantine before promotion",
                ],
            }
        )
    if not queue:
        queue.append(
            {
                "type": "research_prompt",
                "priority": "high",
                "rule_key": "no_forward_safe_candidate",
                "direction": "NO_TRADE",
                "prompt": "No mined rule survived all splits. Expand feature set and test mean-reversion/range-specific candidates.",
                "validation_required": ["do not change live entry logic from this report alone"],
            }
        )
    return queue[:10]


def _has_calendar_splits(candles: list[Candle]) -> bool:
    years = {item.time.year for item in candles}
    return any(year <= 2024 for year in years) and 2025 in years and any(year >= 2026 for year in years)


def _split_for(time: datetime, index: int, start: int, stop: int, *, split_by_date: bool) -> str:
    if split_by_date:
        if time.year <= 2024:
            return "train"
        if time.year == 2025:
            return "validation"
        return "forward"
    progress = (index - start) / max(1, stop - start)
    if progress < 0.6:
        return "train"
    if progress < 0.8:
        return "validation"
    return "forward"


def _load_cached_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("status") != "strategy-miner-ready":
        return None
    return payload
