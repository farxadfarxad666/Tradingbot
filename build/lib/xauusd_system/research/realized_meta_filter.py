from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.research.meta_filter import MetaFilterFeatures, score_meta_candidate
from xauusd_system.research.journal_db import connect_journal


def build_realized_meta_filter_report(
    *,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    output_path: str | Path | None = "artifacts/realized_meta_filter_report.json",
    symbol: str | None = "GOLD",
    min_confidence: float = 50.0,
    take_threshold: float = 0.60,
    min_promotion_sample: int = 50,
    target_winrate_pct: float = 60.0,
    point: float = 0.01,
) -> dict[str, Any]:
    rows = _candidate_rows(
        Path(journal_path),
        symbol=symbol,
        min_confidence=min_confidence,
        take_threshold=take_threshold,
        point=point,
    )
    baseline = _metrics(rows)
    filtered_rows = [row for row in rows if row["meta"]["decision"] == "TAKE"]
    filtered = _metrics(filtered_rows)
    verdict, rationale = _promotion_verdict(
        filtered,
        baseline,
        min_sample=min_promotion_sample,
        target_winrate_pct=target_winrate_pct,
    )
    report = {
        "status": "realized-meta-filter-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "realized_pnl_report_only",
            "source": "trade_outcomes joined to decisions.payload_json",
            "min_confidence": min_confidence,
            "take_threshold": take_threshold,
            "target_winrate_pct": target_winrate_pct,
            "min_promotion_sample": min_promotion_sample,
            "live_integration": "disabled",
        },
        "scope": {"symbol": symbol},
        "data_coverage": {
            "candidate_votes": len(rows),
            "source_trades": len({row["decision_id"] for row in rows}),
        },
        "promotion_verdict": verdict,
        "promotion_rationale": rationale,
        "baseline": baseline,
        "filtered": filtered,
        "uplift": _uplift(filtered, baseline),
        "threshold_sweep": _threshold_sweep(rows, thresholds=(0.55, 0.60, 0.65, 0.70, 0.75, 0.80)),
        "by_agent": _by_key(rows, "agent"),
        "by_session": _by_key(rows, "session"),
        "by_gold_regime": _by_key(rows, "gold_regime"),
        "examples": rows[:50],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _candidate_rows(
    journal_path: Path,
    *,
    symbol: str | None,
    min_confidence: float,
    take_threshold: float,
    point: float,
) -> list[dict[str, Any]]:
    source_rows = _load_rows(journal_path, symbol=symbol)
    rows: list[dict[str, Any]] = []
    for source in source_rows:
        payload = _parse_payload(str(source.get("payload_json") or "{}"))
        votes = _agent_votes(payload)
        directional_votes = [
            vote
            for vote in votes
            if str(vote.get("bias") or "").upper() in {"BUY", "SELL"}
            and _float(vote.get("confidence")) >= min_confidence
        ]
        for vote in directional_votes:
            action = str(vote.get("bias") or "").upper()
            confidence = _float(vote.get("confidence"))
            features = _features(
                source=source,
                agent=str(vote.get("agent") or "unknown"),
                action=action,
                confidence=confidence,
                votes=votes,
                payload=payload,
                point=point,
            )
            meta = score_meta_candidate(features, take_threshold=take_threshold)
            net_pnl = float(source.get("net_pnl") or 0.0)
            rows.append(
                {
                    "decision_id": int(source["decision_id"]),
                    "position_id": source["position_id"],
                    "entry_time": source["entry_time"],
                    "exit_time": source["exit_time"],
                    "agent": features.agent,
                    "action": action,
                    "confidence": confidence,
                    "session": features.session,
                    "gold_regime": features.gold_regime,
                    "net_pnl": round(net_pnl, 2),
                    "outcome": "win" if net_pnl > 0 else "loss" if net_pnl < 0 else "breakeven",
                    "features": asdict(features),
                    "meta": meta.to_dict(),
                }
            )
    return rows


def _load_rows(path: Path, *, symbol: str | None) -> list[dict[str, object]]:
    where = "WHERE t.symbol = ?" if symbol else ""
    params: tuple[object, ...] = (symbol,) if symbol else ()
    with connect_journal(path) as conn:
        rows = conn.execute(
            f"""
            SELECT t.decision_id, t.position_id, t.entry_time, t.exit_time, t.action,
                   t.symbol, t.net_pnl, t.outcome, d.payload_json, d.spread,
                   d.spread_at_send
            FROM trade_outcomes t
            JOIN decisions d ON d.id = t.decision_id
            {where}
            ORDER BY t.entry_time ASC, t.id ASC
            """,
            params,
        ).fetchall()
    return [dict(row) for row in rows]


def _features(
    *,
    source: dict[str, object],
    agent: str,
    action: str,
    confidence: float,
    votes: list[dict[str, object]],
    payload: dict[str, Any],
    point: float,
) -> MetaFilterFeatures:
    agreement = 0
    conflict = 0
    gold_regime = "unknown"
    gold_bias = "NEUTRAL"
    gold_confidence = 0.0
    for vote in votes:
        vote_agent = str(vote.get("agent") or "")
        bias = str(vote.get("bias") or "").upper()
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
    spread = _float_or_none(source.get("spread_at_send"))
    if spread is None:
        spread = _float_or_none(source.get("spread"))
    return MetaFilterFeatures(
        agent=agent,
        action=action,
        confidence=confidence,
        agreement_count=agreement,
        conflict_count=conflict,
        gold_regime=gold_regime,
        gold_regime_bias=gold_bias,
        gold_regime_confidence=gold_confidence,
        session=_session(_parse_time(str(source["entry_time"]))),
        atr_percentile=None,
        support_distance_points=None,
        resistance_distance_points=None,
        news_state=_news_state(payload),
        spread_points=round(spread / point, 2) if spread is not None and point else None,
    )


def _metrics(rows: list[dict[str, Any]]) -> dict[str, object]:
    wins = [row for row in rows if row["outcome"] == "win"]
    losses = [row for row in rows if row["outcome"] == "loss"]
    breakeven = [row for row in rows if row["outcome"] == "breakeven"]
    net_values = [float(row["net_pnl"]) for row in rows]
    gross_profit = sum(value for value in net_values if value > 0)
    gross_loss = abs(sum(value for value in net_values if value < 0))
    return {
        "sample_count": len(rows),
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": len(breakeven),
        "winrate_pct": round(len(wins) / (len(wins) + len(losses)) * 100.0, 2) if wins or losses else None,
        "net_pnl": round(sum(net_values), 2) if net_values else 0.0,
        "avg_net_pnl": round(sum(net_values) / len(net_values), 5) if net_values else None,
        "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss else None,
    }


def _promotion_verdict(
    filtered: dict[str, object],
    baseline: dict[str, object],
    *,
    min_sample: int,
    target_winrate_pct: float,
) -> tuple[str, str]:
    sample = int(filtered.get("sample_count") or 0)
    winrate = filtered.get("winrate_pct")
    net_pnl = float(filtered.get("net_pnl") or 0.0)
    avg_net = filtered.get("avg_net_pnl")
    base_winrate = baseline.get("winrate_pct")
    if sample < min_sample:
        return "reject", f"filtered sample too small: {sample} < {min_sample}"
    if winrate is None or float(winrate) < target_winrate_pct:
        return "reject", f"filtered realized winrate below target: {winrate} < {target_winrate_pct}"
    if net_pnl <= 0:
        return "reject", f"filtered realized net pnl not positive: {net_pnl}"
    if avg_net is None or float(avg_net) <= 0.0:
        return "reject", f"filtered realized expectancy not positive: {avg_net}"
    if base_winrate is not None and float(winrate) <= float(base_winrate):
        return "shadow", "target passed but no winrate uplift vs realized baseline"
    return "shadow", "realized PnL candidate passed report-only gate; needs walk-forward/shadow"


def _threshold_sweep(rows: list[dict[str, Any]], *, thresholds: tuple[float, ...]) -> list[dict[str, object]]:
    baseline = _metrics(rows)
    output: list[dict[str, object]] = []
    for threshold in thresholds:
        filtered = _metrics([row for row in rows if float(row["meta"].get("take_probability") or 0.0) >= threshold])
        output.append({"take_threshold": threshold, "filtered": filtered, "uplift": _uplift(filtered, baseline)})
    return output


def _by_key(rows: list[dict[str, Any]], key: str) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key) or "unknown")].append(row)
    return [
        {"key": value, "metrics": _metrics(items)}
        for value, items in sorted(groups.items())
    ]


def _uplift(filtered: dict[str, object], baseline: dict[str, object]) -> dict[str, object]:
    return {
        "sample_delta": int(filtered.get("sample_count") or 0) - int(baseline.get("sample_count") or 0),
        "winrate_delta": _delta(filtered.get("winrate_pct"), baseline.get("winrate_pct")),
        "net_pnl_delta": _delta(filtered.get("net_pnl"), baseline.get("net_pnl")),
        "avg_net_pnl_delta": _delta(filtered.get("avg_net_pnl"), baseline.get("avg_net_pnl")),
    }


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


def _delta(left: object, right: object) -> float | None:
    if left is None or right is None:
        return None
    return round(float(left) - float(right), 2)
