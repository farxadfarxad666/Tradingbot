from __future__ import annotations

from xauusd_system.agents.business.contract import AgentSpec


def build_supervisor_brain_agent() -> AgentSpec:
    return AgentSpec(
        name="supervisor_brain_agent",
        key="agent.supervisor.capital_allocator.v1",
        role="Coordinate the agent system and decide active/defensive modes.",
        owns=[
            "agent health",
            "mode selection",
            "capital allocation policy",
        ],
        inputs=[
            "agent reports",
            "risk dashboard",
            "performance scorecards",
        ],
        outputs=[
            "system_mode",
            "active_agent_keys",
            "operator_alerts",
        ],
        guardrails=[
            "cannot bypass deterministic risk veto",
            "must prefer defensive mode on missing data",
            "must expose active keys to UI/API",
        ],
        next_actions=[
            "add mode: research/demo_live/defensive",
            "wire agent scorecards into mode selection",
            "show active agent keys on dashboard",
        ],
        metrics={
            "primary": "system_uptime",
            "risk": "current_drawdown_pct",
            "quality": "validated_pattern_count",
        },
    )
