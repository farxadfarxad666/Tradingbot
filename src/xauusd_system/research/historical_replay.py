from __future__ import annotations

import json
from itertools import product
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.models import Candle
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.features import build_feature_cache
from xauusd_system.research.meta_filter import (
    MetaFilterFeatures,
    _atr_percentile,
    _barriers,
    _by_key,
    _filter_candles,
    _metrics,
    _outcome_points,
    _promotion_verdict,
    _session,
    _threshold_sweep,
    _uplift,
    _walk_forward_verdict,
    score_meta_candidate,
)
from xauusd_system.research.triple_barrier_replay import TripleBarrierLabel, _barrier_hits, _update_excursions


def build_historical_replay_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    candles: list[Candle] | None = None,
    output_path: str | Path | None = "artifacts/historical_replay_report.json",
    day: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    warmup_bars: int = 220,
    stride_bars: int = 1,
    horizon_bars: int = 16,
    tp_points: float = 100.0,
    sl_points: float = 100.0,
    take_threshold: float = 0.60,
    min_promotion_sample: int = 500,
    target_winrate_pct: float = 60.0,
    allowed_sessions: tuple[str, ...] | None = None,
    allowed_gold_regime_prefixes: tuple[str, ...] | None = None,
    point: float = 0.01,
) -> dict[str, Any]:
    """Build report-only synthetic candidate replay from historical candles.

    This is a future research tool, not a live trading component. It creates
    proxy technical/gold-regime votes from closed candles, labels each candidate
    with triple-barrier outcomes, and runs the same meta-filter promotion gate.
    """

    price_rows = candles if candles is not None else load_price_csv(prices_path)
    price_rows = _filter_candles(price_rows, day=day, from_date=from_date, to_date=to_date)
    rows = _candidate_rows(
        price_rows,
        warmup_bars=warmup_bars,
        stride_bars=stride_bars,
        horizon_bars=horizon_bars,
        tp_points=tp_points,
        sl_points=sl_points,
        take_threshold=take_threshold,
        point=point,
    )
    rows = _filter_rows_by_context(
        rows,
        allowed_sessions=allowed_sessions,
        allowed_gold_regime_prefixes=allowed_gold_regime_prefixes,
    )
    baseline = _metrics(rows)
    filtered = _metrics([row for row in rows if row["meta"]["decision"] == "TAKE"])
    verdict, rationale = _promotion_verdict(
        filtered,
        baseline,
        min_sample=min_promotion_sample,
        target_winrate_pct=target_winrate_pct,
    )
    report = {
        "status": "historical-replay-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": {"day": day, "from_date": from_date, "to_date": to_date},
        "method": {
            "mode": "historical_candle_replay_report_only",
            "candidate_source": "synthetic_proxy_votes_from_closed_candles",
            "proxy_warning": "proxy votes are not exact live agents; use this to discover candidate rules before shadow/live",
            "warmup_bars": warmup_bars,
            "stride_bars": stride_bars,
            "horizon_bars": horizon_bars,
            "tp_points": tp_points,
            "sl_points": sl_points,
            "take_threshold": take_threshold,
            "target_winrate_pct": target_winrate_pct,
            "min_promotion_sample": min_promotion_sample,
            "allowed_sessions": allowed_sessions,
            "allowed_gold_regime_prefixes": allowed_gold_regime_prefixes,
            "live_integration": "disabled",
        },
        "data_coverage": {
            "candles": len(price_rows),
            "price_start": price_rows[0].time.isoformat() if price_rows else None,
            "price_end": price_rows[-1].time.isoformat() if price_rows else None,
            "candidate_votes": len(rows),
        },
        "promotion_verdict": verdict,
        "promotion_rationale": rationale,
        "label_quality": _label_quality(baseline),
        "baseline": baseline,
        "filtered": filtered,
        "uplift": _uplift(filtered, baseline),
        "threshold_sweep": _threshold_sweep(rows, thresholds=(0.55, 0.60, 0.65, 0.70, 0.75, 0.80)),
        "by_session": _by_key(rows, "session"),
        "by_gold_regime": _by_key(rows, "gold_regime"),
        "examples": rows[:50],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_historical_replay_walk_forward_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    candles: list[Candle] | None = None,
    output_path: str | Path | None = "artifacts/historical_replay_walk_forward.json",
    periods: dict[str, tuple[str | None, str | None]] | None = None,
    warmup_bars: int = 220,
    stride_bars: int = 1,
    horizon_bars: int = 16,
    tp_points: float = 100.0,
    sl_points: float = 100.0,
    take_threshold: float = 0.60,
    min_promotion_sample: int = 500,
    target_winrate_pct: float = 60.0,
    allowed_sessions: tuple[str, ...] | None = None,
    allowed_gold_regime_prefixes: tuple[str, ...] | None = None,
    point: float = 0.01,
) -> dict[str, Any]:
    price_rows = candles if candles is not None else load_price_csv(prices_path)
    selected_periods = periods or {
        "train_to_2024": (None, "2024-12-31T23:59:59+00:00"),
        "validation_2025": ("2025-01-01T00:00:00+00:00", "2025-12-31T23:59:59+00:00"),
        "forward_2026": ("2026-01-01T00:00:00+00:00", None),
    }
    period_reports: dict[str, dict[str, Any]] = {}
    for name, (start, end) in selected_periods.items():
        period_reports[name] = build_historical_replay_report(
            prices_path=prices_path,
            candles=price_rows,
            output_path=None,
            from_date=start,
            to_date=end,
            warmup_bars=warmup_bars,
            stride_bars=stride_bars,
            horizon_bars=horizon_bars,
            tp_points=tp_points,
            sl_points=sl_points,
            take_threshold=take_threshold,
            min_promotion_sample=min_promotion_sample,
            target_winrate_pct=target_winrate_pct,
            allowed_sessions=allowed_sessions,
            allowed_gold_regime_prefixes=allowed_gold_regime_prefixes,
            point=point,
        )
    verdict, rationale = _walk_forward_verdict(period_reports)
    report = {
        "status": "historical-replay-walk-forward-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "historical_candle_replay_walk_forward_report_only",
            "periods": selected_periods,
            "proxy_warning": "proxy votes are not exact live agents; promotion requires independent validation",
            "allowed_sessions": allowed_sessions,
            "allowed_gold_regime_prefixes": allowed_gold_regime_prefixes,
            "live_integration": "disabled",
        },
        "promotion_verdict": verdict,
        "promotion_rationale": rationale,
        "periods": period_reports,
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_historical_replay_grid_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    candles: list[Candle] | None = None,
    output_path: str | Path | None = "artifacts/historical_replay_grid.json",
    periods: dict[str, tuple[str | None, str | None]] | None = None,
    tp_points_grid: tuple[float, ...] = (100.0, 150.0),
    sl_points_grid: tuple[float, ...] = (80.0, 120.0),
    horizon_bars_grid: tuple[int, ...] = (8, 16),
    session_profiles: dict[str, tuple[str, ...] | None] | None = None,
    regime_profiles: dict[str, tuple[str, ...] | None] | None = None,
    warmup_bars: int = 220,
    stride_bars: int = 4,
    take_threshold: float = 0.60,
    min_promotion_sample: int = 120,
    target_winrate_pct: float = 60.0,
    point: float = 0.01,
) -> dict[str, Any]:
    """Run a compact report-only grid over replay parameters.

    Defaults intentionally use `stride_bars=4`: this is a scouting grid, not a
    promotion run. Any candidate that looks good here must be rerun with stride
    1 and M1/tick labels before shadow/live consideration.
    """

    price_rows = candles if candles is not None else load_price_csv(prices_path)
    sessions = session_profiles or {
        "all": None,
        "active": ("london", "overlap", "new_york"),
        "london_overlap": ("london", "overlap"),
    }
    regimes = regime_profiles or {
        "all": None,
        "clean_trend": ("gold_bull_trend", "gold_bear_trend"),
        "bear_trend": ("gold_bear_trend",),
    }
    candidates: list[dict[str, Any]] = []
    for tp_points, sl_points, horizon_bars, session_name, regime_name in product(
        tp_points_grid,
        sl_points_grid,
        horizon_bars_grid,
        sessions,
        regimes,
    ):
        walk = build_historical_replay_walk_forward_report(
            prices_path=prices_path,
            candles=price_rows,
            output_path=None,
            periods=periods,
            warmup_bars=warmup_bars,
            stride_bars=stride_bars,
            horizon_bars=horizon_bars,
            tp_points=tp_points,
            sl_points=sl_points,
            take_threshold=take_threshold,
            min_promotion_sample=min_promotion_sample,
            target_winrate_pct=target_winrate_pct,
            allowed_sessions=sessions[session_name],
            allowed_gold_regime_prefixes=regimes[regime_name],
            point=point,
        )
        candidates.append(
            {
                "tp_points": tp_points,
                "sl_points": sl_points,
                "horizon_bars": horizon_bars,
                "session_profile": session_name,
                "regime_profile": regime_name,
                "promotion_verdict": walk["promotion_verdict"],
                "promotion_rationale": walk["promotion_rationale"],
                "period_summary": _grid_period_summary(walk),
            }
        )
    ranked = sorted(candidates, key=_grid_rank_key, reverse=True)
    passed = [row for row in ranked if row["promotion_verdict"] in {"shadow", "promote"}]
    report = {
        "status": "historical-replay-grid-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "historical_candle_replay_grid_report_only",
            "proxy_warning": "scouting grid uses M15 proxy labels; candidates require stride=1 and M1/tick validation",
            "tp_points_grid": tp_points_grid,
            "sl_points_grid": sl_points_grid,
            "horizon_bars_grid": horizon_bars_grid,
            "session_profiles": sessions,
            "regime_profiles": regimes,
            "warmup_bars": warmup_bars,
            "stride_bars": stride_bars,
            "take_threshold": take_threshold,
            "target_winrate_pct": target_winrate_pct,
            "min_promotion_sample": min_promotion_sample,
            "live_integration": "disabled",
        },
        "data_coverage": {
            "candles": len(price_rows),
            "price_start": price_rows[0].time.isoformat() if price_rows else None,
            "price_end": price_rows[-1].time.isoformat() if price_rows else None,
            "candidate_count": len(candidates),
            "passed_count": len(passed),
        },
        "promotion_verdict": "shadow" if passed else "reject",
        "promotion_rationale": f"{len(passed)} candidates passed walk-forward report-only gate" if passed else "no candidates passed walk-forward report-only gate",
        "best_candidates": ranked[:20],
        "passed_candidates": passed[:20],
        "all_candidates": ranked,
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _candidate_rows(
    candles: list[Candle],
    *,
    warmup_bars: int,
    stride_bars: int,
    horizon_bars: int,
    tp_points: float,
    sl_points: float,
    take_threshold: float,
    point: float,
) -> list[dict[str, Any]]:
    if not candles:
        return []
    if stride_bars <= 0:
        raise ValueError("stride_bars must be positive")

    cache = build_feature_cache(candles)
    rows: list[dict[str, Any]] = []
    last_entry = len(candles) - horizon_bars - 1
    for index in range(max(1, warmup_bars), max(1, last_entry + 1), stride_bars):
        candle = candles[index]
        technical = _technical_proxy(candles, cache, index)
        if technical["action"] not in {"BUY", "SELL"}:
            continue
        regime = _gold_regime_proxy(candles, cache, index)
        action = str(technical["action"])
        entry_price = candle.close
        stop_loss, take_profit = _barriers(
            action=action,
            entry_price=entry_price,
            tp_points=tp_points,
            sl_points=sl_points,
            point=point,
        )
        label = _label_from_index(
            candles,
            entry_index=index,
            action=action,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            horizon_bars=horizon_bars,
            point=point,
        )
        features = _meta_features(
            candles,
            cache,
            index,
            action=action,
            confidence=float(technical["confidence"]),
            regime=regime,
            point=point,
        )
        meta = score_meta_candidate(features, take_threshold=take_threshold)
        rows.append(
            {
                "time": candle.time.isoformat(),
                "candle_index": index,
                "agent": features.agent,
                "action": action,
                "confidence": features.confidence,
                "session": features.session,
                "gold_regime": features.gold_regime,
                "features": asdict(features),
                "proxy": {
                    "technical_score": technical["score"],
                    "technical_reasons": technical["reasons"],
                    "gold_regime_bias": regime["bias"],
                    "gold_regime_confidence": regime["confidence"],
                },
                "meta": meta.to_dict(),
                "label": label.to_dict(),
                "outcome_points": _outcome_points(
                    label,
                    action=action,
                    entry_price=entry_price,
                    point=point,
                    sl_points=sl_points,
                ),
            }
        )
    return rows


def _filter_rows_by_context(
    rows: list[dict[str, Any]],
    *,
    allowed_sessions: tuple[str, ...] | None,
    allowed_gold_regime_prefixes: tuple[str, ...] | None,
) -> list[dict[str, Any]]:
    selected = rows
    if allowed_sessions:
        allowed = set(allowed_sessions)
        selected = [row for row in selected if str(row.get("session") or "") in allowed]
    if allowed_gold_regime_prefixes:
        prefixes = tuple(allowed_gold_regime_prefixes)
        selected = [row for row in selected if str(row.get("gold_regime") or "").startswith(prefixes)]
    return selected


def _grid_period_summary(walk_report: dict[str, Any]) -> dict[str, object]:
    summary: dict[str, object] = {}
    periods = walk_report.get("periods") if isinstance(walk_report.get("periods"), dict) else {}
    for name, report in periods.items():
        if not isinstance(report, dict):
            continue
        filtered = report.get("filtered") if isinstance(report.get("filtered"), dict) else {}
        baseline = report.get("baseline") if isinstance(report.get("baseline"), dict) else {}
        summary[str(name)] = {
            "candidate_votes": report.get("data_coverage", {}).get("candidate_votes") if isinstance(report.get("data_coverage"), dict) else None,
            "verdict": report.get("promotion_verdict"),
            "filtered_matured": filtered.get("matured_count"),
            "filtered_winrate": filtered.get("winrate_ex_ambiguous_pct"),
            "filtered_strict_winrate": filtered.get("strict_winrate_pct"),
            "filtered_avg_points": filtered.get("avg_points_pessimistic"),
            "baseline_winrate": baseline.get("winrate_ex_ambiguous_pct"),
        }
    return summary


def _grid_rank_key(row: dict[str, Any]) -> tuple[float, ...]:
    summary = row.get("period_summary") if isinstance(row.get("period_summary"), dict) else {}
    values = [value for value in summary.values() if isinstance(value, dict)]
    verdict_bonus = 1.0 if row.get("promotion_verdict") in {"shadow", "promote"} else 0.0
    winrates = [float(value.get("filtered_winrate") or 0.0) for value in values]
    strict = [float(value.get("filtered_strict_winrate") or 0.0) for value in values]
    avg_points = [float(value.get("filtered_avg_points") or -9999.0) for value in values]
    matured = [float(value.get("filtered_matured") or 0.0) for value in values]
    return (
        verdict_bonus,
        min(winrates) if winrates else 0.0,
        min(strict) if strict else 0.0,
        min(avg_points) if avg_points else -9999.0,
        min(matured) if matured else 0.0,
    )


def _label_from_index(
    candles: list[Candle],
    *,
    entry_index: int,
    action: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    horizon_bars: int,
    point: float,
) -> TripleBarrierLabel:
    end_index = min(entry_index + horizon_bars, len(candles) - 1)
    future = candles[entry_index + 1 : end_index + 1]
    if not future:
        return TripleBarrierLabel(
            entry_time=candles[entry_index].time.isoformat(),
            action=action,
            entry_price=round(entry_price, 5),
            stop_loss=round(stop_loss, 5),
            take_profit=round(take_profit, 5),
            vertical_barrier_time=None,
            outcome="not_matured",
            exit_time=None,
            exit_price=None,
            bars_held=0,
            mfe_points=0.0,
            mae_points=0.0,
            reason="no future candles",
        )

    mfe_points = 0.0
    mae_points = 0.0
    for offset, candle in enumerate(future, start=1):
        mfe_points, mae_points = _update_excursions(
            action=action,
            candle=candle,
            entry_price=entry_price,
            point=point,
            mfe_points=mfe_points,
            mae_points=mae_points,
        )
        hit_tp, hit_sl = _barrier_hits(action=action, candle=candle, stop_loss=stop_loss, take_profit=take_profit)
        if hit_tp and hit_sl:
            return _label(
                candles,
                entry_index=entry_index,
                end_index=end_index,
                action=action,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                outcome="ambiguous",
                exit_index=entry_index + offset,
                exit_price=None,
                bars_held=offset,
                mfe_points=mfe_points,
                mae_points=mae_points,
                reason="tp and sl touched inside same candle",
            )
        if hit_tp:
            return _label(
                candles,
                entry_index=entry_index,
                end_index=end_index,
                action=action,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                outcome="win",
                exit_index=entry_index + offset,
                exit_price=take_profit,
                bars_held=offset,
                mfe_points=mfe_points,
                mae_points=mae_points,
                reason="take_profit touched before stop_loss",
            )
        if hit_sl:
            return _label(
                candles,
                entry_index=entry_index,
                end_index=end_index,
                action=action,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                outcome="loss",
                exit_index=entry_index + offset,
                exit_price=stop_loss,
                bars_held=offset,
                mfe_points=mfe_points,
                mae_points=mae_points,
                reason="stop_loss touched before take_profit",
            )

    final = candles[end_index]
    matured = end_index == entry_index + horizon_bars
    return _label(
        candles,
        entry_index=entry_index,
        end_index=end_index,
        action=action,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        outcome="timeout" if matured else "not_matured",
        exit_index=end_index,
        exit_price=final.close,
        bars_held=len(future),
        mfe_points=mfe_points,
        mae_points=mae_points,
        reason="vertical barrier reached" if matured else "not enough future candles",
    )


def _label(
    candles: list[Candle],
    *,
    entry_index: int,
    end_index: int,
    action: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    outcome: str,
    exit_index: int,
    exit_price: float | None,
    bars_held: int,
    mfe_points: float,
    mae_points: float,
    reason: str,
) -> TripleBarrierLabel:
    return TripleBarrierLabel(
        entry_time=candles[entry_index].time.isoformat(),
        action=action,
        entry_price=round(entry_price, 5),
        stop_loss=round(stop_loss, 5),
        take_profit=round(take_profit, 5),
        vertical_barrier_time=candles[end_index].time.isoformat(),
        outcome=outcome,  # type: ignore[arg-type]
        exit_time=candles[exit_index].time.isoformat(),
        exit_price=round(exit_price, 5) if exit_price is not None else None,
        bars_held=bars_held,
        mfe_points=round(mfe_points, 2),
        mae_points=round(mae_points, 2),
        reason=reason,
    )


def _label_quality(metrics: dict[str, object]) -> dict[str, object]:
    matured = int(metrics.get("matured_count") or 0)
    ambiguous = int(metrics.get("ambiguous") or 0)
    ambiguous_pct = round(ambiguous / matured * 100.0, 2) if matured else None
    warnings: list[str] = []
    if ambiguous_pct is not None and ambiguous_pct >= 30.0:
        warnings.append("high ambiguous rate on M15 labels; use M1/tick replay or wider barriers before promotion")
    if metrics.get("strict_winrate_pct") is not None and float(metrics["strict_winrate_pct"]) < 50.0:
        warnings.append("strict winrate fails when ambiguous labels are treated as non-wins")
    return {
        "ambiguous_pct": ambiguous_pct,
        "warnings": warnings,
    }


def _technical_proxy(candles: list[Candle], cache: Any, index: int) -> dict[str, object]:
    candle = candles[index]
    ema50 = cache.ema50[index]
    ema200 = cache.ema200[index]
    adx14 = cache.adx14[index]
    rsi14 = cache.rsi14[index]
    score = 0.0
    reasons: list[str] = []

    if ema50 > ema200:
        score += 35.0
        reasons.append("ema50>ema200:+35")
    else:
        score -= 35.0
        reasons.append("ema50<=ema200:-35")

    if candle.close > ema50:
        score += 20.0
        reasons.append("close>ema50:+20")
    else:
        score -= 20.0
        reasons.append("close<=ema50:-20")

    if adx14 >= 25.0:
        score += 15.0 if score >= 0 else -15.0
        reasons.append("adx>=25:trend_boost")
    elif adx14 < 15.0:
        score *= 0.65
        reasons.append("adx<15:range_discount")

    if score > 0 and 45.0 <= rsi14 <= 72.0:
        score += 10.0
        reasons.append("buy_rsi_zone:+10")
    elif score < 0 and 28.0 <= rsi14 <= 55.0:
        score -= 10.0
        reasons.append("sell_rsi_zone:-10")
    elif rsi14 >= 82.0 and score > 0:
        score -= 8.0
        reasons.append("buy_overbought:-8")
    elif rsi14 <= 18.0 and score < 0:
        score += 8.0
        reasons.append("sell_oversold:+8")

    action = "BUY" if score >= 45.0 else "SELL" if score <= -45.0 else "NEUTRAL"
    confidence = min(95.0, max(0.0, abs(score)))
    return {"action": action, "confidence": round(confidence, 2), "score": round(score, 2), "reasons": reasons}


def _gold_regime_proxy(candles: list[Candle], cache: Any, index: int) -> dict[str, object]:
    candle = candles[index]
    ema50 = cache.ema50[index]
    ema200 = cache.ema200[index]
    adx14 = cache.adx14[index]
    strength = "strong" if adx14 >= 28.0 else "soft"
    confidence = 72.0 if strength == "strong" else 62.0

    if ema50 > ema200 and candle.close > ema50:
        return {"regime": f"gold_bull_trend_{strength}", "bias": "BUY", "confidence": confidence}
    if ema50 <= ema200 and candle.close < ema50:
        return {"regime": f"gold_bear_trend_{strength}", "bias": "SELL", "confidence": confidence}
    if ema50 > ema200:
        return {"regime": f"gold_mixed_reject_{strength}", "bias": "NEUTRAL", "confidence": 45.0}
    return {"regime": f"gold_mixed_reclaim_{strength}", "bias": "NEUTRAL", "confidence": 45.0}


def _meta_features(
    candles: list[Candle],
    cache: Any,
    index: int,
    *,
    action: str,
    confidence: float,
    regime: dict[str, object],
    point: float,
) -> MetaFilterFeatures:
    candle = candles[index]
    support, resistance = _support_resistance(candles, index)
    regime_bias = str(regime["bias"])
    agreement = 1 if regime_bias == action and float(regime["confidence"]) >= 50.0 else 0
    conflict = 1 if regime_bias in {"BUY", "SELL"} and regime_bias != action else 0
    return MetaFilterFeatures(
        agent="historical_technical_proxy",
        action=action,
        confidence=confidence,
        agreement_count=agreement,
        conflict_count=conflict,
        gold_regime=str(regime["regime"]),
        gold_regime_bias=regime_bias,
        gold_regime_confidence=float(regime["confidence"]),
        session=_session(candle.time),
        atr_percentile=_atr_percentile(cache.atr14, index),
        support_distance_points=round((candle.close - support) / point, 2) if support < candle.close else None,
        resistance_distance_points=round((resistance - candle.close) / point, 2) if resistance > candle.close else None,
        news_state="none",
        spread_points=None,
    )


def _support_resistance(candles: list[Candle], index: int, lookback: int = 48) -> tuple[float, float]:
    window = candles[max(0, index - lookback) : index]
    if not window:
        candle = candles[index]
        return candle.low, candle.high
    return min(item.low for item in window), max(item.high for item in window)
