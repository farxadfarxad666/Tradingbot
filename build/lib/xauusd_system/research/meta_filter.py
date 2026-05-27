from __future__ import annotations

import json
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from xauusd_system.models import Candle
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.features import build_feature_cache
from xauusd_system.research.journal_db import connect_journal
from xauusd_system.research.triple_barrier_replay import TripleBarrierLabel, label_triple_barrier


MetaDecision = Literal["TAKE", "SKIP"]


@dataclass(frozen=True)
class MetaFilterFeatures:
    agent: str
    action: str
    confidence: float
    agreement_count: int
    conflict_count: int
    gold_regime: str
    gold_regime_bias: str
    gold_regime_confidence: float
    session: str
    atr_percentile: float | None
    support_distance_points: float | None
    resistance_distance_points: float | None
    news_state: str
    spread_points: float | None


@dataclass(frozen=True)
class MetaFilterResult:
    decision: MetaDecision
    take_probability: float
    score: float
    reasons: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def score_meta_candidate(
    features: MetaFilterFeatures,
    *,
    take_threshold: float = 0.60,
) -> MetaFilterResult:
    """Deterministic take/skip filter over a primary agent side signal."""

    score = 0.45
    reasons: list[str] = ["base=0.45"]

    if features.confidence >= 75:
        score += 0.12
        reasons.append("strong_agent_confidence:+0.12")
    elif features.confidence >= 60:
        score += 0.06
        reasons.append("acceptable_agent_confidence:+0.06")
    else:
        score -= 0.08
        reasons.append("weak_agent_confidence:-0.08")

    if features.agreement_count >= 2:
        score += 0.12
        reasons.append("direction_agreement>=2:+0.12")
    elif features.agreement_count == 1:
        score += 0.04
        reasons.append("direction_agreement=1:+0.04")
    else:
        score -= 0.08
        reasons.append("no_direction_agreement:-0.08")

    if features.conflict_count:
        penalty = min(0.18, features.conflict_count * 0.09)
        score -= penalty
        reasons.append(f"direction_conflict={features.conflict_count}:-{penalty:.2f}")

    clean_regime = _clean_gold_regime(features)
    if clean_regime:
        score += 0.10
        reasons.append("clean_gold_regime:+0.10")
    else:
        score -= 0.08
        reasons.append("mixed_or_weak_gold_regime:-0.08")

    if features.session in {"london", "overlap", "new_york"}:
        score += 0.05
        reasons.append(f"active_session_{features.session}:+0.05")
    elif features.session in {"night", "rollover"}:
        score -= 0.10
        reasons.append(f"weak_session_{features.session}:-0.10")

    if features.atr_percentile is not None:
        if 30.0 <= features.atr_percentile <= 70.0:
            score += 0.08
            reasons.append("atr_percentile_30_70:+0.08")
        elif features.atr_percentile < 20.0 or features.atr_percentile > 80.0:
            score -= 0.10
            reasons.append("atr_percentile_extreme:-0.10")

    structure_adj = _structure_adjustment(features)
    if structure_adj:
        score += structure_adj
        reasons.append(f"structure_room:{structure_adj:+.2f}")

    if features.news_state in {"active", "soon"}:
        score -= 0.20
        reasons.append(f"news_{features.news_state}:-0.20")

    if features.spread_points is not None:
        if features.spread_points <= 30:
            score += 0.03
            reasons.append("spread<=30:+0.03")
        elif features.spread_points > 50:
            score -= 0.10
            reasons.append("spread>50:-0.10")

    probability = max(0.0, min(0.95, score))
    decision: MetaDecision = "TAKE" if probability >= take_threshold else "SKIP"
    return MetaFilterResult(
        decision=decision,
        take_probability=round(probability, 4),
        score=round(score, 4),
        reasons=reasons,
    )


def build_meta_filter_report(
    *,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    candles: list[Candle] | None = None,
    output_path: str | Path | None = "artifacts/meta_filter_report.json",
    day: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    horizon_bars: int = 16,
    tp_points: float = 100.0,
    sl_points: float = 100.0,
    min_confidence: float = 50.0,
    take_threshold: float = 0.60,
    min_promotion_sample: int = 80,
    target_winrate_pct: float = 60.0,
    point: float = 0.01,
) -> dict[str, Any]:
    price_rows = candles if candles is not None else load_price_csv(prices_path)
    price_rows = _filter_candles(price_rows, day=day, from_date=from_date, to_date=to_date)
    decisions = _load_decisions(Path(journal_path), day=day, from_date=from_date, to_date=to_date)
    rows = _candidate_rows(
        decisions,
        price_rows,
        horizon_bars=horizon_bars,
        tp_points=tp_points,
        sl_points=sl_points,
        min_confidence=min_confidence,
        take_threshold=take_threshold,
        point=point,
    )
    baseline = _metrics(rows)
    filtered = _metrics([row for row in rows if row["meta"]["decision"] == "TAKE"])
    by_agent = _by_key(rows, "agent")
    by_session = _by_key(rows, "session")
    reason_counts = Counter(
        reason
        for row in rows
        if row["meta"]["decision"] == "SKIP"
        for reason in row["meta"]["reasons"]
        if ":-" in reason
    )
    verdict, rationale = _promotion_verdict(
        filtered,
        baseline,
        min_sample=min_promotion_sample,
        target_winrate_pct=target_winrate_pct,
    )
    report = {
        "status": "meta-filter-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": {"day": day, "from_date": from_date, "to_date": to_date},
        "method": {
            "mode": "deterministic_report_only",
            "horizon_bars": horizon_bars,
            "tp_points": tp_points,
            "sl_points": sl_points,
            "min_confidence": min_confidence,
            "take_threshold": take_threshold,
            "target_winrate_pct": target_winrate_pct,
            "min_promotion_sample": min_promotion_sample,
            "ambiguous_policy": "ambiguous is not a win; strict winrate counts it against the filter",
            "live_integration": "disabled",
        },
        "data_coverage": {
            "candles": len(price_rows),
            "price_start": price_rows[0].time.isoformat() if price_rows else None,
            "price_end": price_rows[-1].time.isoformat() if price_rows else None,
            "journal_decisions": len(decisions),
            "candidate_votes": len(rows),
        },
        "promotion_verdict": verdict,
        "promotion_rationale": rationale,
        "baseline": baseline,
        "filtered": filtered,
        "uplift": _uplift(filtered, baseline),
        "threshold_sweep": _threshold_sweep(rows, thresholds=(0.55, 0.60, 0.65, 0.70, 0.75, 0.80)),
        "by_agent": by_agent,
        "by_session": by_session,
        "top_skip_reasons": [{"reason": key, "count": value} for key, value in reason_counts.most_common(12)],
        "examples": rows[:50],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_meta_filter_walk_forward_report(
    *,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    candles: list[Candle] | None = None,
    output_path: str | Path | None = "artifacts/meta_filter_walk_forward.json",
    periods: dict[str, tuple[str | None, str | None]] | None = None,
    horizon_bars: int = 16,
    tp_points: float = 100.0,
    sl_points: float = 100.0,
    min_confidence: float = 50.0,
    take_threshold: float = 0.60,
    min_promotion_sample: int = 80,
    target_winrate_pct: float = 60.0,
    point: float = 0.01,
) -> dict[str, Any]:
    """Run meta-filter report over fixed periods.

    This is intentionally lightweight anti-overfit scaffolding. It records
    threshold trial count and forces every non-empty period to pass before a
    candidate can move past report-only status.
    """

    price_rows = candles if candles is not None else load_price_csv(prices_path)
    selected_periods = periods or {
        "train_to_2024": (None, "2024-12-31T23:59:59+00:00"),
        "validation_2025": ("2025-01-01T00:00:00+00:00", "2025-12-31T23:59:59+00:00"),
        "forward_2026": ("2026-01-01T00:00:00+00:00", None),
    }
    period_reports: dict[str, dict[str, Any]] = {}
    for name, (start, end) in selected_periods.items():
        period_reports[name] = build_meta_filter_report(
            journal_path=journal_path,
            prices_path=prices_path,
            candles=price_rows,
            output_path=None,
            from_date=start,
            to_date=end,
            horizon_bars=horizon_bars,
            tp_points=tp_points,
            sl_points=sl_points,
            min_confidence=min_confidence,
            take_threshold=take_threshold,
            min_promotion_sample=min_promotion_sample,
            target_winrate_pct=target_winrate_pct,
            point=point,
        )
    verdict, rationale = _walk_forward_verdict(period_reports)
    report = {
        "status": "meta-filter-walk-forward-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "report_only_walk_forward",
            "periods": selected_periods,
            "take_threshold": take_threshold,
            "threshold_trials": 6,
            "anti_overfit_note": "threshold_sweep is recorded; promotion requires all non-empty periods to pass",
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


def _candidate_rows(
    decisions: list[dict[str, object]],
    candles: list[Candle],
    *,
    horizon_bars: int,
    tp_points: float,
    sl_points: float,
    min_confidence: float,
    take_threshold: float,
    point: float,
) -> list[dict[str, Any]]:
    if not candles:
        return []
    times = [candle.time for candle in candles]
    cache = build_feature_cache(candles)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for decision in decisions:
        created_at = _parse_time(str(decision["created_at"]))
        candle_index = bisect_left(times, created_at)
        if candle_index >= len(candles):
            continue
        payload = _parse_payload(str(decision.get("payload_json") or "{}"))
        votes = _agent_votes(payload)
        directional_votes = [
            vote
            for vote in votes
            if str(vote.get("bias") or "").upper() in {"BUY", "SELL"} and _float(vote.get("confidence")) >= min_confidence
        ]
        for vote in directional_votes:
            agent = str(vote.get("agent") or "unknown")
            action = str(vote.get("bias") or "").upper()
            confidence = _float(vote.get("confidence"))
            key = (agent, action, candle_index)
            if key in seen:
                continue
            seen.add(key)
            entry_price = float(decision.get("price") or candles[candle_index].close)
            stop_loss, take_profit = _barriers(
                action=action,
                entry_price=entry_price,
                tp_points=tp_points,
                sl_points=sl_points,
                point=point,
            )
            label = label_triple_barrier(
                candles,
                entry_time=candles[candle_index].time,
                action=action,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                horizon_bars=horizon_bars,
                point=point,
            )
            features = _meta_features(
                agent=agent,
                action=action,
                confidence=confidence,
                votes=votes,
                payload=payload,
                candle=candles[candle_index],
                candle_index=candle_index,
                cache_atr=cache.atr14,
                decision=decision,
                point=point,
            )
            meta = score_meta_candidate(features, take_threshold=take_threshold)
            rows.append(
                {
                    "decision_id": decision["id"],
                    "time": created_at.isoformat(),
                    "candle_time": candles[candle_index].time.isoformat(),
                    "agent": agent,
                    "action": action,
                    "confidence": confidence,
                    "session": features.session,
                    "features": asdict(features),
                    "meta": meta.to_dict(),
                    "label": label.to_dict(),
                    "outcome_points": _outcome_points(label, action=action, entry_price=entry_price, point=point, sl_points=sl_points),
                }
            )
    return rows


def _meta_features(
    *,
    agent: str,
    action: str,
    confidence: float,
    votes: list[dict[str, object]],
    payload: dict[str, Any],
    candle: Candle,
    candle_index: int,
    cache_atr: list[float],
    decision: dict[str, object],
    point: float,
) -> MetaFilterFeatures:
    agreement = 0
    conflict = 0
    gold_regime = "unknown"
    gold_bias = "NEUTRAL"
    gold_confidence = 0.0
    support: float | None = None
    resistance: float | None = None
    for vote in votes:
        bias = str(vote.get("bias") or "").upper()
        vote_agent = str(vote.get("agent") or "")
        vote_conf = _float(vote.get("confidence"))
        if vote_agent != agent and vote_conf >= 50 and bias in {"BUY", "SELL"}:
            if bias == action:
                agreement += 1
            else:
                conflict += 1
        metadata = vote.get("metadata") if isinstance(vote.get("metadata"), dict) else {}
        if vote_agent == "gold_regime":
            gold_bias = bias or "NEUTRAL"
            gold_confidence = vote_conf
            gold_regime = str(metadata.get("regime") or "unknown")
        if support is None and metadata.get("support_m15") is not None:
            support = _float_or_none(metadata.get("support_m15"))
        if resistance is None and metadata.get("resistance_m15") is not None:
            resistance = _float_or_none(metadata.get("resistance_m15"))
    spread = _float_or_none(decision.get("spread"))
    return MetaFilterFeatures(
        agent=agent,
        action=action,
        confidence=confidence,
        agreement_count=agreement,
        conflict_count=conflict,
        gold_regime=gold_regime,
        gold_regime_bias=gold_bias,
        gold_regime_confidence=gold_confidence,
        session=_session(candle.time),
        atr_percentile=_atr_percentile(cache_atr, candle_index),
        support_distance_points=round((candle.close - support) / point, 2) if support and support < candle.close else None,
        resistance_distance_points=round((resistance - candle.close) / point, 2)
        if resistance and resistance > candle.close
        else None,
        news_state=_news_state(payload),
        spread_points=round(spread / point, 2) if spread is not None and point else None,
    )


def _metrics(rows: list[dict[str, Any]]) -> dict[str, object]:
    counts = Counter(str(row["label"]["outcome"]) for row in rows)
    total = len(rows)
    matured = total - counts.get("not_matured", 0)
    wins = counts.get("win", 0)
    losses = counts.get("loss", 0)
    ambiguous = counts.get("ambiguous", 0)
    points = [float(row.get("outcome_points") or 0.0) for row in rows if row["label"]["outcome"] != "not_matured"]
    gross_profit = sum(value for value in points if value > 0)
    gross_loss = abs(sum(value for value in points if value < 0))
    return {
        "sample_count": total,
        "matured_count": matured,
        "wins": wins,
        "losses": losses,
        "timeouts": counts.get("timeout", 0),
        "ambiguous": ambiguous,
        "not_matured": counts.get("not_matured", 0),
        "winrate_ex_ambiguous_pct": round(wins / (wins + losses) * 100.0, 2) if wins + losses else None,
        "strict_winrate_pct": round(wins / matured * 100.0, 2) if matured else None,
        "avg_points_pessimistic": round(sum(points) / len(points), 2) if points else None,
        "profit_factor_proxy": round(gross_profit / gross_loss, 3) if gross_loss else None,
    }


def _by_key(rows: list[dict[str, Any]], key: str) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key) or "unknown")].append(row)
    output: list[dict[str, object]] = []
    for value, items in sorted(groups.items()):
        baseline = _metrics(items)
        filtered = _metrics([row for row in items if row["meta"]["decision"] == "TAKE"])
        output.append({"key": value, "baseline": baseline, "filtered": filtered, "uplift": _uplift(filtered, baseline)})
    return output


def _threshold_sweep(rows: list[dict[str, Any]], *, thresholds: tuple[float, ...]) -> list[dict[str, object]]:
    baseline = _metrics(rows)
    output: list[dict[str, object]] = []
    for threshold in thresholds:
        filtered = _metrics(
            [
                row
                for row in rows
                if float(row["meta"].get("take_probability") or 0.0) >= threshold
            ]
        )
        output.append(
            {
                "take_threshold": threshold,
                "filtered": filtered,
                "uplift": _uplift(filtered, baseline),
            }
        )
    return output


def _promotion_verdict(
    filtered: dict[str, object],
    baseline: dict[str, object],
    *,
    min_sample: int,
    target_winrate_pct: float,
) -> tuple[str, str]:
    sample = int(filtered.get("matured_count") or 0)
    winrate = filtered.get("winrate_ex_ambiguous_pct")
    strict = filtered.get("strict_winrate_pct")
    avg_points = filtered.get("avg_points_pessimistic")
    base_winrate = baseline.get("winrate_ex_ambiguous_pct")
    if sample < min_sample:
        return "reject", f"filtered sample too small: {sample} < {min_sample}"
    if winrate is None or float(winrate) < target_winrate_pct:
        return "reject", f"filtered winrate below target: {winrate} < {target_winrate_pct}"
    if strict is None or float(strict) < 50.0:
        return "reject", f"strict winrate too weak after ambiguous penalty: {strict}"
    if avg_points is None or float(avg_points) <= 0:
        return "reject", f"pessimistic expectancy not positive: {avg_points}"
    if base_winrate is not None and float(winrate) <= float(base_winrate):
        return "shadow", "target passed but no winrate uplift vs baseline"
    return "shadow", "report-only candidate passed first deterministic gate; needs rolling walk-forward"


def _walk_forward_verdict(period_reports: dict[str, dict[str, Any]]) -> tuple[str, str]:
    non_empty = [
        (name, report)
        for name, report in period_reports.items()
        if int(report.get("data_coverage", {}).get("candidate_votes") or 0) > 0
    ]
    if not non_empty:
        return "reject", "no non-empty periods"
    failing = [
        f"{name}:{report.get('promotion_verdict')}({report.get('promotion_rationale')})"
        for name, report in non_empty
        if report.get("promotion_verdict") not in {"shadow", "promote"}
    ]
    if failing:
        return "reject", "period failures: " + "; ".join(failing[:4])
    if len(non_empty) < 2:
        return "reject", "not enough non-empty periods for walk-forward proof"
    return "shadow", "all non-empty periods passed report-only gate; still requires live shadow"


def _uplift(filtered: dict[str, object], baseline: dict[str, object]) -> dict[str, object]:
    return {
        "sample_delta": int(filtered.get("sample_count") or 0) - int(baseline.get("sample_count") or 0),
        "winrate_ex_ambiguous_delta": _delta(filtered.get("winrate_ex_ambiguous_pct"), baseline.get("winrate_ex_ambiguous_pct")),
        "strict_winrate_delta": _delta(filtered.get("strict_winrate_pct"), baseline.get("strict_winrate_pct")),
        "avg_points_delta": _delta(filtered.get("avg_points_pessimistic"), baseline.get("avg_points_pessimistic")),
    }


def _outcome_points(
    label: TripleBarrierLabel,
    *,
    action: str,
    entry_price: float,
    point: float,
    sl_points: float,
) -> float:
    if label.outcome == "win":
        return abs((float(label.exit_price or entry_price) - entry_price) / point)
    if label.outcome in {"loss", "ambiguous"}:
        return -abs(sl_points)
    if label.exit_price is None:
        return 0.0
    move = (float(label.exit_price) - entry_price) / point
    return round(move if action == "BUY" else -move, 2)


def _clean_gold_regime(features: MetaFilterFeatures) -> bool:
    if features.gold_regime_bias != features.action:
        return False
    if features.gold_regime_confidence < 55:
        return False
    return "mixed" not in features.gold_regime.lower()


def _structure_adjustment(features: MetaFilterFeatures) -> float:
    if features.action == "BUY":
        if features.resistance_distance_points is not None:
            if features.resistance_distance_points < 50:
                return -0.08
            if features.resistance_distance_points >= 100:
                return 0.05
    if features.action == "SELL":
        if features.support_distance_points is not None:
            if features.support_distance_points < 50:
                return -0.08
            if features.support_distance_points >= 100:
                return 0.05
    return 0.0


def _load_decisions(
    path: Path,
    *,
    day: str | None,
    from_date: str | None,
    to_date: str | None,
) -> list[dict[str, object]]:
    where: list[str] = []
    params: list[str] = []
    if day:
        where.append("substr(created_at, 1, 10) = ?")
        params.append(day)
    if from_date:
        where.append("created_at >= ?")
        params.append(from_date)
    if to_date:
        where.append("created_at <= ?")
        params.append(to_date)
    clause = "WHERE " + " AND ".join(where) if where else ""
    with connect_journal(path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, created_at, symbol, price, spread, action, score, confidence, payload_json
            FROM decisions
            {clause}
            ORDER BY created_at ASC, id ASC
            """,
            tuple(params),
        ).fetchall()
    return [dict(row) for row in rows]


def _filter_candles(
    candles: list[Candle],
    *,
    day: str | None,
    from_date: str | None,
    to_date: str | None,
) -> list[Candle]:
    rows = candles
    if day:
        rows = [candle for candle in rows if candle.time.date().isoformat() == day]
    if from_date:
        start = _parse_time(from_date)
        rows = [candle for candle in rows if candle.time >= start]
    if to_date:
        end = _parse_time(to_date)
        rows = [candle for candle in rows if candle.time <= end]
    return rows


def _barriers(*, action: str, entry_price: float, tp_points: float, sl_points: float, point: float) -> tuple[float, float]:
    if action == "BUY":
        return entry_price - sl_points * point, entry_price + tp_points * point
    return entry_price + sl_points * point, entry_price - tp_points * point


def _atr_percentile(values: list[float], index: int, window: int = 250) -> float | None:
    value = values[index] if 0 <= index < len(values) else 0.0
    if value <= 0:
        return None
    start = max(0, index - window)
    sample = [item for item in values[start:index] if item > 0]
    if len(sample) < 20:
        return None
    below = sum(1 for item in sample if item <= value)
    return round(below / len(sample) * 100.0, 2)


def _agent_votes(payload: dict[str, Any]) -> list[dict[str, object]]:
    signal = payload.get("signal") if isinstance(payload.get("signal"), dict) else {}
    rows = signal.get("agent_decisions") if isinstance(signal, dict) else []
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _news_state(payload: dict[str, Any]) -> str:
    risk = payload.get("risk") if isinstance(payload.get("risk"), dict) else {}
    reason = str(risk.get("reason") or "").lower()
    if "high-impact news active" in reason:
        return "active"
    if "high-impact news soon" in reason:
        return "soon"
    return "none"


def _session(value: datetime) -> str:
    hour = value.astimezone(timezone.utc).hour
    if 7 <= hour < 12:
        return "london"
    if 12 <= hour < 16:
        return "overlap"
    if 16 <= hour < 20:
        return "new_york"
    if hour >= 21 or hour < 1:
        return "rollover"
    if 1 <= hour < 7:
        return "night"
    return "off_session"


def _delta(left: object, right: object) -> float | None:
    if left is None or right is None:
        return None
    return round(float(left) - float(right), 2)


def _parse_payload(value: str) -> dict[str, Any]:
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _float(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
