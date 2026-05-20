from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.models import Candle
from xauusd_system.research.dataset import (
    FundamentalRow,
    PoliticalRow,
    load_fundamental_csv,
    load_political_csv,
    load_price_csv,
)
from xauusd_system.research.features import FeatureCache, build_feature_cache, build_feature_row
from xauusd_system.research.meta_filter import _outcome_points, _session
from xauusd_system.research.mean_reversion_replay import _barriers, _metrics
from xauusd_system.research.strategy_miner import (
    StrategyCandidate,
    StrategyRule,
    _candidate_rules,
    _has_calendar_splits,
    _split_for,
    mine_strategy_candidates,
)
from xauusd_system.research.triple_barrier_replay import label_triple_barrier


DEFAULT_TP_SL_HORIZON_GRID: tuple[tuple[float, float, int], ...] = (
    (100.0, 100.0, 16),
    (100.0, 120.0, 16),
    (150.0, 120.0, 16),
)


def build_strategy_lab_v2_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    fundamentals_path: str | Path = "data/raw/fundamentals.csv",
    political_path: str | Path = "data/raw/political.csv",
    m1_prices_path: str | Path = "data/raw/xauusd_prices_m1.csv",
    candles: list[Candle] | None = None,
    m1_candles: list[Candle] | None = None,
    output_path: str | Path | None = "artifacts/strategy_lab_v2.json",
    top_n: int = 5,
    stride_bars: int = 1,
    warmup_bars: int = 220,
    tp_sl_horizon_grid: tuple[tuple[float, float, int], ...] = DEFAULT_TP_SL_HORIZON_GRID,
    min_forward_sample: int = 50,
    target_winrate_pct: float = 60.0,
    min_profit_factor: float = 1.5,
    min_avg_points: float = 15.0,
    point: float = 0.01,
) -> dict[str, Any]:
    """Validate mined strategy candidates with strict triple-barrier labels.

    Report-only. This is the promotion evidence layer for Strategy Miner
    candidates; it does not change live entry logic.
    """

    price_rows = candles if candles is not None else load_price_csv(prices_path)
    m1_rows = _load_optional_m1_candles(m1_prices_path, m1_candles)
    label_coverage = _label_coverage(m1_rows)
    fundamentals = load_fundamental_csv(fundamentals_path) if Path(fundamentals_path).exists() else []
    politics = load_political_csv(political_path) if Path(political_path).exists() else []
    candidates = mine_strategy_candidates(
        price_rows,
        fundamentals=fundamentals,
        politics=politics,
        horizon_bars=16,
        step=4,
        cost_points=48.0,
        point=point,
    )[: max(1, top_n)]
    rules = {rule.key: rule for rule in _candidate_rules()}
    cache = build_feature_cache(price_rows) if price_rows else None
    candidate_reports = [
        _candidate_report(
            candidate,
            rules.get(candidate.rule_key),
            price_rows,
            fundamentals,
            politics,
            cache,
            warmup_bars=warmup_bars,
            stride_bars=stride_bars,
            tp_sl_horizon_grid=tp_sl_horizon_grid,
            min_forward_sample=min_forward_sample,
            target_winrate_pct=target_winrate_pct,
            min_profit_factor=min_profit_factor,
            min_avg_points=min_avg_points,
            point=point,
            label_candles=m1_rows if m1_rows else price_rows,
            label_horizon_multiplier=15 if m1_rows else 1,
            label_coverage=label_coverage,
        )
        for candidate in candidates
    ]
    label_timeframe = "M1" if m1_rows else "M15"
    report = {
        "status": "strategy-lab-v2-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "report_only_strict_triple_barrier_candidate_validation",
            "source": "Strategy Miner top candidates",
            "timeframe": "M15",
            "label_timeframe": label_timeframe,
            "m1_or_tick_data": "m1_csv" if m1_rows else "not_available",
            "m1_prices_path": str(m1_prices_path),
            "warmup_bars": warmup_bars,
            "stride_bars": stride_bars,
            "tp_sl_horizon_grid": [
                {"tp_points": tp, "sl_points": sl, "horizon_bars": horizon}
                for tp, sl, horizon in tp_sl_horizon_grid
            ],
            "min_forward_sample": min_forward_sample,
            "target_winrate_pct": target_winrate_pct,
            "min_profit_factor": min_profit_factor,
            "min_avg_points": min_avg_points,
            "live_integration": "disabled",
        },
        "data_coverage": {
            "candles": len(price_rows),
            "price_start": price_rows[0].time.isoformat() if price_rows else None,
            "price_end": price_rows[-1].time.isoformat() if price_rows else None,
            "m1_candles": len(m1_rows),
            "m1_price_start": m1_rows[0].time.isoformat() if m1_rows else None,
            "m1_price_end": m1_rows[-1].time.isoformat() if m1_rows else None,
            "m1_coverage_note": _m1_coverage_note(price_rows, m1_rows),
            "strategy_miner_candidates_checked": len(candidates),
        },
        "promotion_summary": {
            "shadow_count": sum(1 for item in candidate_reports if item.get("promotion_verdict") == "shadow"),
            "reject_count": sum(1 for item in candidate_reports if item.get("promotion_verdict") == "reject"),
        },
        "candidates": candidate_reports,
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _candidate_report(
    candidate: StrategyCandidate,
    rule: StrategyRule | None,
    candles: list[Candle],
    fundamentals: list[FundamentalRow],
    politics: list[PoliticalRow],
    cache: FeatureCache | None,
    *,
    warmup_bars: int,
    stride_bars: int,
    tp_sl_horizon_grid: tuple[tuple[float, float, int], ...],
    min_forward_sample: int,
    target_winrate_pct: float,
    min_profit_factor: float,
    min_avg_points: float,
    point: float,
    label_candles: list[Candle],
    label_horizon_multiplier: int,
    label_coverage: tuple[datetime, datetime] | None,
) -> dict[str, Any]:
    if rule is None or cache is None:
        return {
            "rule_key": candidate.rule_key,
            "direction": candidate.direction,
            "promotion_verdict": "reject",
            "promotion_rationale": "rule not available",
            "strategy_miner_candidate": asdict(candidate),
            "grid": [],
        }
    grid = []
    for tp_points, sl_points, horizon_bars in tp_sl_horizon_grid:
        rows = _candidate_rows(
            candles,
            fundamentals,
            politics,
            cache,
            rule,
            candidate.direction,
            warmup_bars=warmup_bars,
            stride_bars=stride_bars,
            horizon_bars=horizon_bars,
            tp_points=tp_points,
            sl_points=sl_points,
            point=point,
            label_candles=label_candles,
            label_horizon_multiplier=label_horizon_multiplier,
            label_coverage=label_coverage,
        )
        split_metrics = {
            split: _metrics([row for row in rows if row["split"] == split])
            for split in ("train", "validation", "forward")
        }
        verdict, rationale = _promotion_verdict(
            split_metrics,
            min_forward_sample=min_forward_sample,
            target_winrate_pct=target_winrate_pct,
            min_profit_factor=min_profit_factor,
            min_avg_points=min_avg_points,
        )
        grid.append(
            {
                "tp_points": tp_points,
                "sl_points": sl_points,
                "horizon_bars": horizon_bars,
                "candidate_votes": len(rows),
                "promotion_verdict": verdict,
                "promotion_rationale": rationale,
                "splits": split_metrics,
                "examples": rows[:20],
            }
        )
    grid.sort(
        key=lambda item: (
            item["promotion_verdict"] == "shadow",
            float(item["splits"]["forward"].get("profit_factor_proxy") or 0.0),
            float(item["splits"]["forward"].get("avg_points_pessimistic") or -9999.0),
        ),
        reverse=True,
    )
    best = grid[0] if grid else {}
    return {
        "rule_key": candidate.rule_key,
        "direction": candidate.direction,
        "description": candidate.description,
        "setup_id": _setup_id(candidate),
        "promotion_verdict": best.get("promotion_verdict", "reject"),
        "promotion_rationale": best.get("promotion_rationale", "no grid rows"),
        "best_config": {
            "tp_points": best.get("tp_points"),
            "sl_points": best.get("sl_points"),
            "horizon_bars": best.get("horizon_bars"),
        },
        "strategy_miner_candidate": asdict(candidate),
        "grid": grid,
    }


def _candidate_rows(
    candles: list[Candle],
    fundamentals: list[FundamentalRow],
    politics: list[PoliticalRow],
    cache: FeatureCache,
    rule: StrategyRule,
    direction: str,
    *,
    warmup_bars: int,
    stride_bars: int,
    horizon_bars: int,
    tp_points: float,
    sl_points: float,
    point: float,
    label_candles: list[Candle],
    label_horizon_multiplier: int,
    label_coverage: tuple[datetime, datetime] | None,
) -> list[dict[str, Any]]:
    if len(candles) <= warmup_bars + horizon_bars:
        return []
    rows: list[dict[str, Any]] = []
    stop = len(candles) - horizon_bars
    split_by_date = _has_calendar_splits(candles)
    for index in range(warmup_bars, stop, max(1, stride_bars)):
        candle = candles[index]
        if label_coverage is not None and not _inside_label_coverage(candle.time, label_coverage):
            continue
        features = build_feature_row(candles, index, fundamentals, politics, cache)
        features["hour_utc"] = float(candle.time.hour)
        features["trend_bull"] = 1.0 if features["ema50_distance"] > 0 and features["ema50_ema200_gap"] > 0 else 0.0
        features["trend_bear"] = 1.0 if features["ema50_distance"] < 0 and features["ema50_ema200_gap"] < 0 else 0.0
        features["range_regime"] = 1.0 if features["adx14"] < 22 else 0.0
        features["high_volatility"] = 1.0 if features["atr14_pct"] >= 0.0025 else 0.0
        if not rule.matches(features):
            continue
        stop_loss, take_profit = _barriers(
            action=direction,
            entry_price=candle.close,
            tp_points=tp_points,
            sl_points=sl_points,
            point=point,
        )
        label = label_triple_barrier(
            label_candles,
            entry_time=candle.time,
            action=direction,
            entry_price=candle.close,
            stop_loss=stop_loss,
            take_profit=take_profit,
            horizon_bars=horizon_bars * max(1, label_horizon_multiplier),
            point=point,
        )
        rows.append(
            {
                "time": candle.time.isoformat(),
                "index": index,
                "split": _split_for(candle.time, index, warmup_bars, stop, split_by_date=split_by_date),
                "setup": rule.key,
                "action": direction,
                "session": _session(candle.time),
                "label_timeframe": "M1" if label_horizon_multiplier > 1 else "M15",
                "entry_price": round(candle.close, 5),
                "label": label.to_dict(),
                "outcome": label.outcome,
                "outcome_points": _outcome_points(
                    label,
                    action=direction,
                    entry_price=candle.close,
                    point=point,
                    sl_points=sl_points,
                ),
                "features": {
                    key: round(float(features[key]), 6)
                    for key in rule.features
                    if key in features
                },
            }
        )
    return rows


def _promotion_verdict(
    split_metrics: dict[str, dict[str, object]],
    *,
    min_forward_sample: int,
    target_winrate_pct: float,
    min_profit_factor: float,
    min_avg_points: float,
) -> tuple[str, str]:
    failures: list[str] = []
    forward = split_metrics["forward"]
    if int(forward.get("matured_count") or 0) < min_forward_sample:
        failures.append(f"forward sample too small: {forward.get('matured_count')} < {min_forward_sample}")
    for split in ("train", "validation", "forward"):
        metrics = split_metrics[split]
        winrate = metrics.get("winrate_ex_ambiguous_pct")
        avg_points = metrics.get("avg_points_pessimistic")
        profit_factor = metrics.get("profit_factor_proxy")
        if winrate is None or float(winrate) < target_winrate_pct:
            failures.append(f"{split} winrate {winrate} < {target_winrate_pct}")
        if avg_points is None or float(avg_points) < min_avg_points:
            failures.append(f"{split} avg_points {avg_points} < {min_avg_points}")
        if profit_factor is None or float(profit_factor) < min_profit_factor:
            failures.append(f"{split} PF {profit_factor} < {min_profit_factor}")
    if failures:
        return "reject", "; ".join(failures[:4])
    return "shadow", "candidate passed strict report-only gate; needs shadow before live"


def _setup_id(candidate: StrategyCandidate) -> str:
    return f"setup:v2:gold:{candidate.direction.lower()}:{candidate.rule_key}"


def _load_optional_m1_candles(path: str | Path, candles: list[Candle] | None) -> list[Candle]:
    if candles is not None:
        return candles
    target = Path(path)
    if not target.exists():
        return []
    return _dedupe_candles(load_price_csv(target))


def _dedupe_candles(candles: list[Candle]) -> list[Candle]:
    by_time: dict[datetime, Candle] = {}
    for candle in candles:
        by_time[candle.time] = candle
    return [by_time[key] for key in sorted(by_time)]


def _label_coverage(m1_rows: list[Candle]) -> tuple[datetime, datetime] | None:
    if not m1_rows:
        return None
    return m1_rows[0].time, m1_rows[-1].time


def _inside_label_coverage(moment: datetime, coverage: tuple[datetime, datetime]) -> bool:
    start, end = coverage
    return start <= moment <= end


def _m1_coverage_note(price_rows: list[Candle], m1_rows: list[Candle]) -> str | None:
    if not m1_rows:
        return "M1 CSV not found; labels use M15 scouting candles."
    if price_rows and m1_rows[0].time > price_rows[0].time:
        return (
            f"M1 coverage starts at {m1_rows[0].time.isoformat()}, after M15 start "
            f"{price_rows[0].time.isoformat()}; older setup candidates are excluded from M1 label metrics."
        )
    return None
