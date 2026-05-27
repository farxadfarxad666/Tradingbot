from __future__ import annotations

from xauusd_system.agents.business.contract import AgentSpec


def build_risk_agent() -> AgentSpec:
    return AgentSpec(
        name="risk_agent",
        key="agent.risk.portfolio_guard.v1",
        role="Protect account survival before any order reaches execution.",
        owns=[
            "portfolio risk",
            "slot risk",
            "emergency stop logic",
            "min-lot risk exception review",
        ],
        inputs=[
            "strategy_intent",
            "AccountState",
            "open positions",
        ],
        outputs=[
            "risk_decision",
            "risk_controls",
            "block_reason",
        ],
        guardrails=[
            "final deterministic veto remains in RiskEngine",
            "must not increase risk without explicit config",
            "must record every block reason",
        ],
        next_actions=[
            "add min-lot exception policy switch",
            "track risk by direction",
            "add daily kill-switch report",
        ],
        metrics={
            "primary": "open_risk_pct",
            "budget": "max_total_open_risk_pct",
            "survival": "max_loss_streak",
        },
    )
