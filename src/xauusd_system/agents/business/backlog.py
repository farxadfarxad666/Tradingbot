from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from xauusd_system.agents.business.corrections import build_business_corrections
from xauusd_system.agents.business.dev_prompts import build_business_dev_prompts
from xauusd_system.config import AppConfig
from xauusd_system.journal import TradeJournal


@dataclass(frozen=True)
class BacklogItem:
    rank: int
    priority: str
    owner_agent: str
    key: str
    title: str
    evidence: list[str]
    acceptance_criteria: list[str]
    linked_prompt_key: str | None = None


def build_supervisor_backlog(
    *,
    config: AppConfig,
    journal: TradeJournal,
    current_market: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ranked code backlog from business-agent prompts and live evidence."""

    corrections = build_business_corrections(config=config, journal=journal)
    dev_prompts = build_business_dev_prompts(
        config=config,
        journal=journal,
        current_market=current_market or {},
    )
    analytics = journal.journal_analytics(limit=2_000)
    execution = journal.execution_analytics(limit=500)
    prompt_by_key = {str(item.get("key")): item for item in dev_prompts.get("prompts", [])}

    items: list[BacklogItem] = []
    dominated = _dominating_blocker(analytics)
    if dominated is not None:
        items.append(_blocker_item(dominated, len(items) + 1))

    if int(execution.get("missing_telemetry") or 0) > 0 or not execution.get("items"):
        prompt = prompt_by_key.get("agent.execution.mt5_auditor.v1", {})
        items.append(
            BacklogItem(
                rank=len(items) + 1,
                priority="high" if int(execution.get("missing_telemetry") or 0) > 0 else "medium",
                owner_agent="execution_agent",
                key="backlog.execution.telemetry.v1",
                title="Make MT5 execution telemetry complete",
                evidence=[
                    f"execution rows={execution.get('total', 0)}",
                    f"missing telemetry={execution.get('missing_telemetry', 0)}",
                    f"order_send retcodes={execution.get('order_send_retcode_counts', {})}",
                ],
                acceptance_criteria=[
                    "Every real order_send/order_check path records requested_price when applicable.",
                    "Execution analytics shows retcode, latency, slippage, spread_at_send for accepted and rejected orders.",
                    "Unit tests cover accepted, rejected, and exception execution results without sending real orders.",
                ],
                linked_prompt_key=str(prompt.get("key") or "agent.execution.mt5_auditor.v1"),
            )
        )

    for prompt in _ordered_prompts(list(prompt_by_key.values())):
        key = str(prompt.get("key") or "")
        if key == "agent.supervisor.capital_allocator.v1":
            continue
        if any(item.linked_prompt_key == key for item in items):
            continue
        items.append(_prompt_item(prompt, len(items) + 1))

    items.append(
        BacklogItem(
            rank=len(items) + 1,
            priority="medium",
            owner_agent="supervisor_brain_agent",
            key="backlog.supervisor.backlog.v1",
            title="Keep this backlog reproducible on dashboard",
            evidence=[
                f"prompt_count={dev_prompts.get('prompt_count', 0)}",
                f"journal decisions={analytics.get('decision_count', 0)}",
                f"corrections={len(corrections.get('corrections', []))}",
            ],
            acceptance_criteria=[
                "Backlog endpoint ranks items from local journal, execution, research, and prompt evidence.",
                "UI shows owner, priority, evidence, and acceptance criteria.",
                "No code is auto-applied by agents without explicit operator request.",
            ],
            linked_prompt_key="agent.supervisor.capital_allocator.v1",
        )
    )

    return {
        "status": "supervisor-backlog-ready",
        "item_count": len(items),
        "top_blocker": dominated,
        "context": {
            "current_market": current_market or {},
            "journal": {
                "decision_count": analytics.get("decision_count", 0),
                "blocked_count": analytics.get("blocked_count", 0),
                "accepted_trade_count": analytics.get("accepted_trade_count", 0),
                "block_reasons": analytics.get("block_reasons", [])[:5],
            },
            "execution": {
                "total": execution.get("total", 0),
                "accepted": execution.get("accepted", 0),
                "rejected": execution.get("rejected", 0),
                "missing_telemetry": execution.get("missing_telemetry", 0),
                "order_send_retcode_counts": execution.get("order_send_retcode_counts", {}),
            },
            "research": corrections.get("research", {}),
            "risk_strategy": corrections.get("risk_strategy", {}),
        },
        "items": [asdict(item) for item in items],
    }


def _dominating_blocker(analytics: dict[str, Any]) -> dict[str, Any] | None:
    blocked_count = int(analytics.get("blocked_count") or 0)
    reasons = analytics.get("block_reasons")
    if blocked_count <= 0 or not isinstance(reasons, list) or not reasons:
        return None
    top = reasons[0] if isinstance(reasons[0], dict) else {}
    count = int(top.get("count") or 0)
    share = count / blocked_count if blocked_count else 0.0
    if share < 0.35:
        return None
    return {
        "category": top.get("category"),
        "count": count,
        "blocked_count": blocked_count,
        "share_pct": round(share * 100.0, 2),
        "latest_reason": top.get("latest_reason"),
        "latest_id": top.get("latest_id"),
    }


def _blocker_item(blocker: dict[str, Any], rank: int) -> BacklogItem:
    category = str(blocker.get("category") or "unknown")
    owner = _owner_for_blocker(category)
    prompt_key = _prompt_key_for_owner(owner)
    return BacklogItem(
        rank=rank,
        priority="critical",
        owner_agent=owner,
        key=f"backlog.top_blocker.{category.replace(' ', '_')}.v1",
        title=f"Fix dominant blocker: {category}",
        evidence=[
            f"{blocker.get('count')} of {blocker.get('blocked_count')} blocked decisions",
            f"share={blocker.get('share_pct')}%",
            f"latest={blocker.get('latest_reason')}",
        ],
        acceptance_criteria=[
            "Identify whether blocker is correct risk protection or missing strategy edge.",
            "If blocker is strategy-related, require historical validation before changing live signal logic.",
            "After deploy, journal analytics must show this blocker share falling without worse drawdown.",
        ],
        linked_prompt_key=prompt_key,
    )


def _prompt_item(prompt: dict[str, Any], rank: int) -> BacklogItem:
    priority = str(prompt.get("priority") or "medium")
    return BacklogItem(
        rank=rank,
        priority=priority,
        owner_agent=str(prompt.get("agent") or "unknown_agent"),
        key=f"backlog.prompt.{str(prompt.get('key') or 'unknown').replace('.', '_')}",
        title=str(prompt.get("title") or "Untitled development prompt"),
        evidence=[f"source={source}" for source in prompt.get("context_sources", [])],
        acceptance_criteria=[
            str(prompt.get("expected_code_change") or "Expected code change is documented."),
            *[str(rule) for rule in prompt.get("guardrails", [])],
        ],
        linked_prompt_key=str(prompt.get("key") or ""),
    )


def _ordered_prompts(prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    return sorted(
        prompts,
        key=lambda item: (
            priority_order.get(str(item.get("priority") or "medium"), 2),
            str(item.get("agent") or ""),
            str(item.get("key") or ""),
        ),
    )


def _owner_for_blocker(category: str) -> str:
    lowered = category.lower()
    if "no trade signal" in lowered or "signal score" in lowered:
        return "strategy_agent"
    if "risk" in lowered or "position" in lowered or "sl/tp" in lowered:
        return "risk_agent"
    if "daily" in lowered or "monthly" in lowered:
        return "risk_agent"
    return "performance_agent"


def _prompt_key_for_owner(owner: str) -> str:
    return {
        "strategy_agent": "agent.strategy.rule_builder.v1",
        "risk_agent": "agent.risk.portfolio_guard.v1",
        "execution_agent": "agent.execution.mt5_auditor.v1",
        "performance_agent": "agent.performance.edge_tracker.v1",
    }.get(owner, "agent.supervisor.capital_allocator.v1")
