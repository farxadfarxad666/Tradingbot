from __future__ import annotations

from xauusd_system.agents.business.contract import AgentSpec


def build_strategy_agent() -> AgentSpec:
    return AgentSpec(
        name="strategy_agent",
        key="agent.strategy.rule_builder.v1",
        role="Convert validated patterns into live strategy rules.",
        owns=[
            "entry criteria",
            "horizon selection",
            "SL/TP rule selection",
        ],
        inputs=[
            "validated_patterns",
            "current market snapshot",
            "horizon profiles",
        ],
        outputs=[
            "strategy_intent",
            "pattern_id",
            "trade_direction",
        ],
        guardrails=[
            "can only use validated patterns",
            "cannot bypass RiskEngine",
            "must explain rule id for every trade",
        ],
        next_actions=[
            "add pattern_id to journal decisions",
            "map validated patterns to BUY/SELL intents",
            "rank active patterns by recent performance",
        ],
        metrics={
            "primary": "live_pattern_expectancy",
            "freshness": "last_100_decisions",
        },
    )
