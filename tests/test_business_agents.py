from __future__ import annotations

from xauusd_system.agents.business import business_agent_manifest, build_business_agents
from xauusd_system.agents.business.backlog import build_supervisor_backlog
from xauusd_system.config import AppConfig


class _FakeJournal:
    def journal_analytics(self, limit: int = 1000):
        return {
            "decision_count": 100,
            "blocked_count": 80,
            "accepted_trade_count": 4,
            "block_reasons": [
                {
                    "category": "no trade signal",
                    "count": 60,
                    "latest_reason": "no trade signal: score=0.0",
                    "latest_id": 10,
                }
            ],
            "profit_loss": {"winrate_pct": 40.0, "avg_signed_points": -2.5},
        }

    def latest_explanations(self, limit: int = 1):
        return []

    def execution_analytics(self, limit: int = 100):
        return {
            "total": 2,
            "accepted": 1,
            "rejected": 1,
            "missing_telemetry": 1,
            "order_send_retcode_counts": {"10009": 1, "10021": 1},
            "items": [{"id": 1}],
        }


def test_business_agents_emit_stable_keys() -> None:
    agents = build_business_agents()
    keys = [agent.key for agent in agents]

    assert len(agents) == 7
    assert len(set(keys)) == len(keys)
    assert "agent.research.pattern_miner.v1" in keys
    assert "agent.validation.walk_forward.v1" in keys
    assert "agent.strategy.rule_builder.v1" in keys
    assert "agent.risk.portfolio_guard.v1" in keys
    assert "agent.execution.mt5_auditor.v1" in keys
    assert "agent.performance.edge_tracker.v1" in keys
    assert "agent.supervisor.capital_allocator.v1" in keys


def test_business_agent_manifest_has_contract_fields() -> None:
    manifest = business_agent_manifest()
    first = manifest["agents"][0]

    assert manifest["agent_count"] == 7
    assert manifest["status"] == "key-ready"
    assert first.key == "agent.research.pattern_miner.v1"
    assert first.role
    assert first.owns
    assert first.inputs
    assert first.outputs
    assert first.guardrails
    assert first.next_actions


def test_supervisor_backlog_ranks_dominant_blocker_first() -> None:
    backlog = build_supervisor_backlog(
        config=AppConfig(),
        journal=_FakeJournal(),
        current_market={"symbol": "GOLD", "price": 2300.0},
    )

    assert backlog["status"] == "supervisor-backlog-ready"
    assert backlog["top_blocker"]["category"] == "no trade signal"
    assert backlog["items"][0]["priority"] == "critical"
    assert backlog["items"][0]["owner_agent"] == "strategy_agent"
    assert backlog["items"][0]["linked_prompt_key"] == "agent.strategy.rule_builder.v1"
    assert any(item["owner_agent"] == "execution_agent" for item in backlog["items"])
