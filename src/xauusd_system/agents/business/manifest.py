from __future__ import annotations

from xauusd_system.agents.business.contract import AgentSpec
from xauusd_system.agents.business.execution import build_execution_agent
from xauusd_system.agents.business.performance import build_performance_agent
from xauusd_system.agents.business.research import build_research_agent
from xauusd_system.agents.business.risk import build_risk_agent
from xauusd_system.agents.business.strategy import build_strategy_agent
from xauusd_system.agents.business.supervisor import build_supervisor_brain_agent
from xauusd_system.agents.business.validation import build_validation_agent


def build_business_agents() -> list[AgentSpec]:
    """Create deterministic business-agent contracts.

    The current layer emits stable keys and integration contracts only. Real
    research, validation, and live performance logic can be added agent by agent
    without changing the API shape.
    """

    return [
        build_research_agent(),
        build_validation_agent(),
        build_strategy_agent(),
        build_risk_agent(),
        build_execution_agent(),
        build_performance_agent(),
        build_supervisor_brain_agent(),
    ]


def business_agent_manifest() -> dict[str, object]:
    reports = [agent.report() for agent in build_business_agents()]
    keys = [report.key for report in reports]
    return {
        "agent_count": len(reports),
        "keys": keys,
        "agents": reports,
        "status": "key-ready",
    }
