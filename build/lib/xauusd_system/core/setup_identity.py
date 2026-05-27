from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

from xauusd_system.models import AgentDecision, TradeAction


SETUP_CONTRACT_VERSION = "setup-identity.v1"

AGENT_CLUSTERS: dict[str, str] = {
    "technical": "price_trend",
    "gold_regime": "price_trend",
    "model_ranked_indicator": "price_trend",
    "volatility_regime": "price_trend",
    "structure_fibonacci": "structure",
    "rectangle_breakout": "structure",
    "fundamental": "macro",
    "correlation_veto": "macro",
    "political": "political",
    "ai_technical": "ai",
    "ai_fundamental": "ai",
    "ai_macro_political": "ai",
    "mean_reversion": "mean_reversion",
}


def build_setup_identity(
    *,
    symbol: str,
    action: TradeAction | str,
    score: float,
    forecast: dict[str, Any],
    decisions: list[AgentDecision] | list[dict[str, Any]],
    observed_at: datetime,
) -> dict[str, Any]:
    action_value = _enum_value(action).upper()
    horizon = _slug(str(forecast.get("horizon") or "unknown"))
    basis = _slug(str(forecast.get("basis") or "unknown"))
    session = session_for(observed_at)
    score_bucket = score_bucket_for(abs(float(score or 0.0)))
    regime = _slug(_gold_regime(decisions))
    family = _signal_family(forecast, decisions)
    cluster_summary = cluster_summary_for(decisions, final_action=action_value)
    setup_parts = [
        "setup",
        "v1",
        _slug(symbol),
        _slug(action_value),
        horizon,
        family,
        session,
        score_bucket,
        regime,
    ]
    setup_id = ":".join(setup_parts)
    evidence_source = {
        "setup_id": setup_id,
        "observed_at": observed_at.astimezone(timezone.utc).isoformat(),
        "basis": basis,
        "score": round(float(score or 0.0), 4),
        "agents": [
            {
                "agent": _decision_get(item, "agent"),
                "bias": _enum_value(_decision_get(item, "bias")),
                "confidence": _decision_get(item, "confidence"),
                "cluster": cluster_for(str(_decision_get(item, "agent") or "")),
            }
            for item in decisions
        ],
    }
    evidence_id = "evd_" + hashlib.sha1(repr(evidence_source).encode("utf-8")).hexdigest()[:16]
    return {
        "contract_version": SETUP_CONTRACT_VERSION,
        "setup_id": setup_id,
        "evidence_id": evidence_id,
        "setup_key": {
            "symbol": symbol,
            "action": action_value,
            "horizon": str(forecast.get("horizon") or "unknown"),
            "signal_family": family,
            "session": session,
            "score_bucket": score_bucket,
            "gold_regime": regime,
        },
        "agent_cluster_summary": cluster_summary,
    }


def cluster_for(agent: str) -> str:
    return AGENT_CLUSTERS.get(agent, "other")


def session_for(moment: datetime) -> str:
    hour = moment.astimezone(timezone.utc).hour
    if 7 <= hour < 12:
        return "london"
    if 12 <= hour < 17:
        return "overlap"
    if 17 <= hour < 22:
        return "new_york"
    if hour in {22, 23, 0}:
        return "rollover"
    return "night"


def score_bucket_for(value: float) -> str:
    if value < 50:
        return "lt_50"
    if value < 60:
        return "50_59"
    if value < 70:
        return "60_69"
    if value < 80:
        return "70_79"
    if value < 90:
        return "80_89"
    return "90_plus"


def cluster_summary_for(
    decisions: list[AgentDecision] | list[dict[str, Any]],
    *,
    final_action: str,
) -> dict[str, Any]:
    final_action = final_action.upper()
    clusters: dict[str, dict[str, Any]] = {}
    directional_agents = 0
    agreeing_agents = 0
    conflicting_agents = 0
    for decision in decisions:
        agent = str(_decision_get(decision, "agent") or "unknown")
        bias = _enum_value(_decision_get(decision, "bias")).upper()
        confidence = _float(_decision_get(decision, "confidence"))
        if bias not in {"BUY", "SELL"} or confidence <= 0:
            continue
        directional_agents += 1
        cluster = cluster_for(agent)
        item = clusters.setdefault(
            cluster,
            {
                "agents": [],
                "directional_agents": 0,
                "agreeing_agents": 0,
                "conflicting_agents": 0,
                "max_confidence": 0.0,
            },
        )
        item["agents"].append(agent)
        item["directional_agents"] = int(item["directional_agents"]) + 1
        item["max_confidence"] = max(float(item["max_confidence"]), confidence)
        if bias == final_action:
            agreeing_agents += 1
            item["agreeing_agents"] = int(item["agreeing_agents"]) + 1
        elif final_action in {"BUY", "SELL"}:
            conflicting_agents += 1
            item["conflicting_agents"] = int(item["conflicting_agents"]) + 1
    agreeing_clusters = [
        cluster
        for cluster, item in clusters.items()
        if int(item.get("agreeing_agents") or 0) > 0
    ]
    return {
        "directional_agent_count": directional_agents,
        "agreeing_agent_count": agreeing_agents,
        "conflicting_agent_count": conflicting_agents,
        "effective_confirming_clusters": len(agreeing_clusters),
        "agreeing_clusters": sorted(agreeing_clusters),
        "clusters": {
            cluster: {
                **item,
                "agents": sorted(set(str(agent) for agent in item["agents"])),
                "max_confidence": round(float(item["max_confidence"]), 2),
            }
            for cluster, item in sorted(clusters.items())
        },
    }


def _signal_family(forecast: dict[str, Any], decisions: list[AgentDecision] | list[dict[str, Any]]) -> str:
    basis = _slug(str(forecast.get("basis") or "weighted_agent_vote"))
    for decision in decisions:
        agent = str(_decision_get(decision, "agent") or "")
        bias = _enum_value(_decision_get(decision, "bias")).upper()
        if agent == "rectangle_breakout" and bias in {"BUY", "SELL"}:
            return "rectangle_breakout"
        if agent == "mean_reversion" and bias in {"BUY", "SELL"}:
            return "mean_reversion"
    if "gold_regime" in basis:
        return "gold_regime"
    if "technical" in basis or "alignment" in basis:
        return "technical_alignment"
    return basis


def _gold_regime(decisions: list[AgentDecision] | list[dict[str, Any]]) -> str:
    for decision in decisions:
        if str(_decision_get(decision, "agent") or "") != "gold_regime":
            continue
        metadata = _decision_get(decision, "metadata")
        if isinstance(metadata, dict) and metadata.get("regime"):
            return str(metadata["regime"])
    return "unknown"


def _decision_get(decision: AgentDecision | dict[str, Any], key: str) -> Any:
    if isinstance(decision, dict):
        return decision.get(key)
    return getattr(decision, key)


def _enum_value(value: Any) -> str:
    return str(getattr(value, "value", value) or "")


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower())
    return slug.strip("_") or "unknown"
