from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.core.setup_identity import (
    AGENT_CLUSTERS,
    build_setup_identity,
    cluster_summary_for,
    score_bucket_for,
)
from xauusd_system.research.journal_db import connect_journal, journal_source_exists


def build_agent_cluster_correlation_report(
    *,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    output_path: str | Path | None = "artifacts/agent_cluster_correlation.json",
    symbol: str | None = "GOLD",
    limit: int = 5000,
    high_score_threshold: float = 90.0,
    inflated_min_agents: int = 3,
    inflated_max_clusters: int = 2,
) -> dict[str, Any]:
    """Report how many independent signal clusters support each decision.

    Report-only: this does not change runtime scoring, risk, or execution. It
    diagnoses score inflation when several agents agree but belong to the same
    information cluster.
    """

    rows = [
        _row_features(row)
        for row in _load_rows(Path(journal_path), symbol=symbol, limit=max(1, limit))
    ]
    inflated = [
        row
        for row in rows
        if abs(float(row["score"])) >= high_score_threshold
        and int(row["directional_agent_count"]) >= inflated_min_agents
        and int(row["effective_confirming_clusters"]) <= inflated_max_clusters
    ]
    report = {
        "status": "agent-cluster-correlation-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "report_only_agent_cluster_independence",
            "source": "decisions.payload_json signal.agent_decisions",
            "agent_clusters": AGENT_CLUSTERS,
            "high_score_threshold": high_score_threshold,
            "inflated_rule": (
                f"abs(score)>={high_score_threshold}, directional_agents>={inflated_min_agents}, "
                f"effective_confirming_clusters<={inflated_max_clusters}"
            ),
            "live_integration": "disabled",
        },
        "scope": {"symbol": symbol, "limit": limit},
        "data_coverage": {
            "decisions": len(rows),
            "with_setup_identity": sum(1 for row in rows if row.get("setup_id")),
            "native_setup_identity": sum(1 for row in rows if row.get("has_native_setup_identity")),
            "inflated_high_score_count": len(inflated),
            "inflated_high_score_pct": round(len(inflated) / len(rows) * 100.0, 2) if rows else 0.0,
        },
        "summary": _summary(rows),
        "by_score_bucket": _by_key(rows, "score_bucket"),
        "by_setup": _by_key(rows, "setup_id"),
        "inflated_examples": inflated[:50],
        "examples": rows[:50],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _load_rows(path: Path, *, symbol: str | None, limit: int) -> list[dict[str, object]]:
    if not journal_source_exists(path):
        return []
    where = "WHERE symbol = ?" if symbol else ""
    params: tuple[object, ...] = (symbol, limit) if symbol else (limit,)
    with connect_journal(path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, created_at, source, symbol, action, score, confidence, payload_json
            FROM decisions
            {where}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return [dict(row) for row in rows]


def _row_features(row: dict[str, object]) -> dict[str, Any]:
    payload = _parse_payload(str(row.get("payload_json") or "{}"))
    signal = payload.get("signal") if isinstance(payload.get("signal"), dict) else {}
    forecast = signal.get("forecast") if isinstance(signal.get("forecast"), dict) else {}
    decisions = signal.get("agent_decisions") if isinstance(signal.get("agent_decisions"), list) else []
    action = str(row.get("action") or signal.get("action") or forecast.get("action") or "NO_TRADE")
    score = _float(row.get("score"))
    observed_at = _parse_time(str(row.get("created_at") or ""))
    setup_identity = forecast.get("setup_identity") if isinstance(forecast.get("setup_identity"), dict) else None
    has_native_setup_identity = setup_identity is not None
    if setup_identity is None:
        setup_identity = build_setup_identity(
            symbol=str(row.get("symbol") or signal.get("symbol") or "UNKNOWN"),
            action=action,
            score=score,
            forecast=forecast,
            decisions=decisions,
            observed_at=observed_at,
        )
    cluster_summary = setup_identity.get("agent_cluster_summary")
    if not isinstance(cluster_summary, dict):
        cluster_summary = cluster_summary_for(decisions, final_action=action)
    setup_key = setup_identity.get("setup_key") if isinstance(setup_identity.get("setup_key"), dict) else {}
    return {
        "decision_id": row.get("id"),
        "created_at": row.get("created_at"),
        "source": row.get("source"),
        "symbol": row.get("symbol"),
        "action": action,
        "score": round(score, 4),
        "confidence": round(_float(row.get("confidence")), 4),
        "score_bucket": str(setup_key.get("score_bucket") or score_bucket_for(abs(score))),
        "setup_id": setup_identity.get("setup_id"),
        "evidence_id": setup_identity.get("evidence_id"),
        "has_native_setup_identity": has_native_setup_identity,
        "signal_family": setup_key.get("signal_family"),
        "session": setup_key.get("session"),
        "gold_regime": setup_key.get("gold_regime"),
        "directional_agent_count": int(cluster_summary.get("directional_agent_count") or 0),
        "agreeing_agent_count": int(cluster_summary.get("agreeing_agent_count") or 0),
        "conflicting_agent_count": int(cluster_summary.get("conflicting_agent_count") or 0),
        "effective_confirming_clusters": int(cluster_summary.get("effective_confirming_clusters") or 0),
        "agreeing_clusters": cluster_summary.get("agreeing_clusters") or [],
        "clusters": cluster_summary.get("clusters") or {},
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "avg_directional_agents": None,
            "avg_effective_confirming_clusters": None,
            "avg_agents_per_confirming_cluster": None,
        }
    directional = [int(row["directional_agent_count"]) for row in rows]
    clusters = [int(row["effective_confirming_clusters"]) for row in rows]
    total_clusters = sum(clusters)
    return {
        "avg_directional_agents": round(sum(directional) / len(directional), 3),
        "avg_effective_confirming_clusters": round(sum(clusters) / len(clusters), 3),
        "avg_agents_per_confirming_cluster": round(sum(directional) / total_clusters, 3) if total_clusters else None,
        "max_directional_agents": max(directional),
        "max_effective_confirming_clusters": max(clusters),
    }


def _by_key(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key) or "unknown")].append(row)
    output: list[dict[str, Any]] = []
    for value, items in groups.items():
        output.append(
            {
                key: value,
                "sample_count": len(items),
                **_summary(items),
                "high_score_count": sum(1 for item in items if abs(float(item.get("score") or 0.0)) >= 90.0),
            }
        )
    output.sort(key=lambda item: int(item["sample_count"]), reverse=True)
    return output[:100]


def _parse_payload(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _float(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
