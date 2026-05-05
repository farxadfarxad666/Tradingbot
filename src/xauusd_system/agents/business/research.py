from __future__ import annotations

from xauusd_system.agents.business.contract import AgentSpec


def build_research_agent() -> AgentSpec:
    return AgentSpec(
        name="research_agent",
        key="agent.research.pattern_miner.v1",
        role="Find candidate market patterns on archived XAUUSD data.",
        owns=[
            "historical feature generation",
            "pattern candidate discovery",
            "train period scoring",
        ],
        inputs=[
            "data/market/market.sqlite3:prices",
            "economic_calendar",
            "fundamentals",
        ],
        outputs=[
            "candidate_patterns",
            "feature_importance",
            "train_expectancy",
        ],
        guardrails=[
            "never publishes live rules directly",
            "must include sample size",
            "must tag train date range",
        ],
        next_actions=[
            "mine BUY/SELL 15m patterns by session",
            "bucket RSI/ADX/EMA/ATR regimes",
            "save top candidates into pattern registry",
        ],
        metrics={
            "primary": "expectancy_r",
            "minimum_sample": "50 trades per candidate",
            "split": "2022-2024 train",
        },
    )
