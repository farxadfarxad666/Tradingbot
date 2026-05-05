from __future__ import annotations

from xauusd_system.agents.business.contract import AgentSpec


def build_validation_agent() -> AgentSpec:
    return AgentSpec(
        name="validation_agent",
        key="agent.validation.walk_forward.v1",
        role="Reject overfit patterns and approve only stable rules.",
        owns=[
            "walk-forward validation",
            "year-by-year stability",
            "drawdown and losing streak checks",
        ],
        inputs=[
            "candidate_patterns",
            "2025 validation data",
            "2026 forward data",
        ],
        outputs=[
            "validated_patterns",
            "disabled_patterns",
            "overfit_warnings",
        ],
        guardrails=[
            "cannot approve a pattern that fails forward test",
            "must report max drawdown",
            "must report worst losing streak",
        ],
        next_actions=[
            "build train/validation/forward split report",
            "score stability across years",
            "mark weak candidates as disabled",
        ],
        metrics={
            "primary": "forward_expectancy_r",
            "secondary": "profit_factor",
            "risk": "max_drawdown_pct",
        },
    )
