from __future__ import annotations

from xauusd_system.agents.ai_technical import AITechnicalAgent
from xauusd_system.ai.provider import build_llm_provider
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.models import Bias


def test_ai_provider_reports_missing_openai_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    provider = build_llm_provider(use_openai=True)
    result = provider.complete_json("Return JSON.", "technical analysis agent")

    assert result.provider == "mock"
    assert "OPENAI_API_KEY is not set" in result.diagnostic


def test_ai_agent_handles_provider_runtime_error() -> None:
    class BrokenProvider:
        def complete_json(self, instructions: str, input_text: str):
            raise RuntimeError("network unavailable")

    agent = AITechnicalAgent(provider=BrokenProvider(), enabled=True)
    decision = agent.analyze(MockMarketData().snapshot())

    assert decision.bias == Bias.NEUTRAL
    assert decision.reason == "AI provider error: RuntimeError"
    assert decision.metadata["provider"] == "error"
