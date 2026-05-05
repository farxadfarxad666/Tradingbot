from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from xauusd_system.config import AppConfig
from xauusd_system.journal import TradeJournal


@dataclass(frozen=True)
class BusinessCorrection:
    agent: str
    key: str
    status: str
    correction: str
    reason: str
    applied: bool
    guardrail: str


def build_business_corrections(
    *,
    config: AppConfig,
    journal: TradeJournal,
    artifacts_dir: str | Path = "artifacts",
) -> dict[str, Any]:
    """Return deterministic business-agent corrections.

    These corrections are policy guidance and approved deterministic config
    state. Business agents can advise and mark approved changes, while the
    TradingEngine and RiskEngine keep final authority over actual orders.
    """

    analytics = _journal_analytics(journal)
    research = _research_summary(Path(artifacts_dir))
    top_block = _top_block_reason(analytics)
    corrections = [
        BusinessCorrection(
            agent="risk_agent",
            key="agent.risk.portfolio_guard.v1",
            status="applied",
            correction="Use session-aware spread/news gates for trade approval while keeping spread in execution analytics.",
            reason="Consensus P0 policy: XAUUSD entries must not pass through rollover/news/high-spread conditions unchecked.",
            applied=True,
            guardrail="Spread is saved at decision/send time and RiskEngine remains the final deterministic authority.",
        ),
        BusinessCorrection(
            agent="research_agent",
            key="agent.research.pattern_miner.v1",
            status="active",
            correction="Use approved LONG+SHORT historical profile as evidence, not as permission to force entries.",
            reason=_research_reason(research),
            applied=True,
            guardrail="Historical edge cannot override live NO_TRADE when all directional agents are neutral.",
        ),
        BusinessCorrection(
            agent="strategy_agent",
            key="agent.strategy.signal_architect.v1",
            status="watching",
            correction="Do not lower thresholds while latest block is no signal; fix missing directional evidence first.",
            reason=f"Top current block: {top_block}. Lowering min_signal_score will not help when action is NO_TRADE.",
            applied=False,
            guardrail="Any threshold reduction must be backtested and explicitly approved.",
        ),
        BusinessCorrection(
            agent="performance_agent",
            key="agent.performance.journal_analyst.v1",
            status="watching",
            correction="Track whether wins/losses depend on horizon, signal score, session, and spread gate policy.",
            reason=_performance_reason(analytics),
            applied=True,
            guardrail="Analytics can recommend changes; it cannot execute orders.",
        ),
    ]
    return {
        "status": "business-corrections-active",
        "risk_strategy": _risk_strategy(config),
        "research": research,
        "journal": {
            "decision_count": analytics.get("decision_count", 0),
            "blocked_count": analytics.get("blocked_count", 0),
            "accepted_trade_count": analytics.get("accepted_trade_count", 0),
            "top_block_reason": top_block,
        },
        "corrections": [asdict(item) for item in corrections],
    }


def _risk_strategy(config: AppConfig) -> dict[str, Any]:
    return {
        "max_open_positions": config.risk.max_open_positions,
        "risk_per_trade_pct": config.risk.risk_per_trade_pct,
        "position_risk_budget_pcts": list(config.risk.position_risk_budget_pcts),
        "max_total_open_risk_pct": config.risk.max_total_open_risk_pct,
        "max_lot_size": config.risk.max_lot_size,
        "spread_policy": "session_aware_entry_gate",
        "final_authority": "RiskEngine",
    }


def _journal_analytics(journal: TradeJournal) -> dict[str, Any]:
    try:
        payload = journal.journal_analytics(limit=2_000)
    except Exception as exc:
        return {"error": type(exc).__name__}
    return payload if isinstance(payload, dict) else {}


def _research_summary(artifacts_dir: Path) -> dict[str, Any]:
    backtest = _load_json(artifacts_dir / "backtest_report_approved_long_short.json")
    walk_forward = _load_json(artifacts_dir / "walk_forward_approved_long_short.json")
    return {
        "backtest_return_pct": backtest.get("return_pct"),
        "backtest_max_drawdown_pct": backtest.get("max_drawdown_pct"),
        "backtest_trade_count": backtest.get("trade_count"),
        "backtest_expectancy_r": backtest.get("expectancy_r"),
        "walk_forward_return_pct": walk_forward.get("return_pct"),
        "walk_forward_forward_2026": _forward_2026(walk_forward),
    }


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _forward_2026(payload: dict[str, Any]) -> Any:
    for key in ("forward_2026", "forward", "test"):
        value = payload.get(key)
        if isinstance(value, dict):
            return value.get("return_pct", value)
    return None


def _top_block_reason(analytics: dict[str, Any]) -> str:
    reasons = analytics.get("block_reasons")
    if isinstance(reasons, list) and reasons:
        first = reasons[0] if isinstance(reasons[0], dict) else {}
        category = first.get("category") or "unknown"
        latest = first.get("latest_reason") or ""
        count = first.get("count") or 0
        return f"{category} ({count}) {latest}".strip()
    return "none"


def _research_reason(research: dict[str, Any]) -> str:
    if not research:
        return "No approved research artifact found."
    return (
        f"Approved LONG+SHORT backtest return={research.get('backtest_return_pct')}%, "
        f"max_dd={research.get('backtest_max_drawdown_pct')}%, "
        f"trades={research.get('backtest_trade_count')}, "
        f"expectancy={research.get('backtest_expectancy_r')}R."
    )


def _performance_reason(analytics: dict[str, Any]) -> str:
    return (
        f"Journal sample decisions={analytics.get('decision_count', 0)}, "
        f"blocked={analytics.get('blocked_count', 0)}, "
        f"accepted={analytics.get('accepted_trade_count', 0)}."
    )
