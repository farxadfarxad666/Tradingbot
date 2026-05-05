from __future__ import annotations

from xauusd_system.agents.business.contract import AgentSpec


def build_performance_agent() -> AgentSpec:
    return AgentSpec(
        name="performance_agent",
        key="agent.performance.edge_tracker.v1",
        role="Measure which agents, patterns, scores, and sessions make money.",
        owns=[
            "agent accuracy",
            "pattern expectancy",
            "session/spread outcome analysis",
        ],
        inputs=[
            "journal decisions",
            "journal outcomes",
            "execution events",
        ],
        outputs=[
            "agent_scorecard",
            "pattern_scorecard",
            "disable_recommendations",
        ],
        guardrails=[
            "must separate blocked signals from executed trades",
            "must report sample size",
            "cannot change live rules directly",
        ],
        next_actions=[
            "rank technical/fundamental/political accuracy",
            "create pattern scorecard page",
            "recommend weak rule disable list",
        ],
        metrics={
            "primary": "expectancy_r",
            "accuracy": "direction_correct_pct",
            "sample": "decision_count",
        },
    )
