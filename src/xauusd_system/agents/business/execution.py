from __future__ import annotations

from xauusd_system.agents.business.contract import AgentSpec


def build_execution_agent() -> AgentSpec:
    return AgentSpec(
        name="execution_agent",
        key="agent.execution.mt5_auditor.v1",
        role="Audit order_check/order_send and broker-side execution quality.",
        owns=[
            "MT5 retcode review",
            "slippage and latency",
            "journal execution consistency",
        ],
        inputs=[
            "TradeRequest",
            "MT5 order_check",
            "MT5 order_send",
            "execution_events",
        ],
        outputs=[
            "execution_quality",
            "broker_errors",
            "journal_repair_actions",
        ],
        guardrails=[
            "cannot create trade requests",
            "must preserve raw retcodes",
            "must flag missing journal rows",
        ],
        next_actions=[
            "compare all accepted orders with execution journal",
            "summarize retcodes by day",
            "alert on latency/slippage spikes",
        ],
        metrics={
            "primary": "accepted_order_rate",
            "quality": "avg_slippage_points",
            "health": "retcode_error_count",
        },
    )
