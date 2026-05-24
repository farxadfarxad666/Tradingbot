"""Tests for C6: OpenAI request timeout + parallel AI-agent execution."""
from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest


def test_openai_provider_default_timeout(monkeypatch) -> None:
    """OpenAILLMProvider should default to an 8s request timeout."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    # Force the env-derived module-level default to be re-read after monkeypatching.
    monkeypatch.delenv("OPENAI_REQUEST_TIMEOUT", raising=False)
    import importlib

    import xauusd_system.ai.provider as provider_module
    importlib.reload(provider_module)

    fake_openai = MagicMock()
    fake_openai.OpenAI.return_value = MagicMock()
    with patch.dict("sys.modules", {"openai": fake_openai, "httpx": MagicMock()}):
        prov = provider_module.OpenAILLMProvider()
    assert prov.request_timeout == 8.0


def test_openai_provider_custom_timeout(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    import xauusd_system.ai.provider as provider_module

    fake_openai = MagicMock()
    fake_openai.OpenAI.return_value = MagicMock()
    with patch.dict("sys.modules", {"openai": fake_openai, "httpx": MagicMock()}):
        prov = provider_module.OpenAILLMProvider(request_timeout=15.0)
    assert prov.request_timeout == 15.0


def test_openai_complete_json_passes_timeout(monkeypatch) -> None:
    """`responses.create` must receive the timeout kwarg."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    import xauusd_system.ai.provider as provider_module

    fake_response = MagicMock()
    fake_response.output_text = '{"bias":"NEUTRAL","confidence":0}'

    fake_client = MagicMock()
    fake_client.responses.create.return_value = fake_response

    fake_openai = MagicMock()
    fake_openai.OpenAI.return_value = fake_client

    with patch.dict("sys.modules", {"openai": fake_openai, "httpx": MagicMock()}):
        prov = provider_module.OpenAILLMProvider(request_timeout=5.0)
        prov.complete_json("instructions", "input")

    call_kwargs = fake_client.responses.create.call_args.kwargs
    assert call_kwargs.get("timeout") == 5.0


def test_ai_parallel_fanout_completes_faster_than_sequential() -> None:
    """The new ThreadPoolExecutor fan-out in engine.evaluate_once must run AI
    agents concurrently. Mirrors the inner logic without booting full engine."""
    import concurrent.futures

    class SlowAgent:
        def __init__(self, name: str, delay: float) -> None:
            self.name = name
            self.delay = delay
            self.enabled = True

        def analyze(self, snapshot, *, context=""):  # noqa: ARG002
            time.sleep(self.delay)
            return MagicMock(agent=self.name)

    ai_jobs = [
        ("technical", SlowAgent("technical", 0.3), "ctx", True),
        ("fundamental", SlowAgent("fundamental", 0.3), "ctx", True),
        ("macro_political", SlowAgent("macro_political", 0.3), "ctx", True),
    ]

    t0 = time.perf_counter()
    ai_decisions: list[object | None] = [None] * len(ai_jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ai_jobs)) as pool:
        futures = {
            pool.submit(agent.analyze, MagicMock(), context=context): idx
            for idx, (_, agent, context, _) in enumerate(ai_jobs)
        }
        for fut in concurrent.futures.as_completed(futures):
            ai_decisions[futures[fut]] = fut.result()
    elapsed = time.perf_counter() - t0

    assert all(d is not None for d in ai_decisions)
    # 3 × 0.3s sequential = 0.9s. Parallel = ~0.3s. Allow generous margin.
    assert elapsed < 0.7, f"parallel fan-out too slow: {elapsed:.2f}s (looks sequential)"


def test_provider_module_default_timeout_constant() -> None:
    """Module-level DEFAULT_REQUEST_TIMEOUT_SECONDS should be 8.0 (configurable via env)."""
    import xauusd_system.ai.provider as provider_module
    import importlib

    importlib.reload(provider_module)
    assert provider_module.DEFAULT_REQUEST_TIMEOUT_SECONDS == 8.0


def test_openai_provider_default_max_retries(monkeypatch) -> None:
    """Audit-2 C-C: OpenAI client must be constructed with max_retries=2."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_MAX_RETRIES", raising=False)
    import importlib
    import xauusd_system.ai.provider as provider_module

    importlib.reload(provider_module)
    assert provider_module.DEFAULT_MAX_RETRIES == 2

    fake_openai = MagicMock()
    fake_openai.OpenAI.return_value = MagicMock()
    with patch.dict("sys.modules", {"openai": fake_openai, "httpx": MagicMock()}):
        prov = provider_module.OpenAILLMProvider()
    # OpenAI() should have been called with max_retries kwarg
    call_kwargs = fake_openai.OpenAI.call_args.kwargs
    assert call_kwargs.get("max_retries") == 2
    assert prov.max_retries == 2


def test_neutral_ai_decision_helper() -> None:
    """Audit-2 C-C: when an AI thread crashes, the engine returns a NEUTRAL
    decision with provider=error metadata — no synchronous retry."""
    from datetime import datetime, timezone

    from xauusd_system.core.engine import _neutral_ai_decision
    from xauusd_system.models import Bias, MarketSnapshot, Tick

    snapshot = MarketSnapshot(
        symbol="GOLD",
        tick=Tick(time=datetime.now(timezone.utc), bid=2000.0, ask=2000.5),
        candles_m5=[],
        candles_m15=[],
        candles_h1=[],
        candles_h4=[],
        candles_d1=[],
        macro=__import__("xauusd_system.models", fromlist=["MacroState"]).MacroState(),
        political=__import__("xauusd_system.models", fromlist=["PoliticalState"]).PoliticalState(),
    )

    class FakeAgent:
        name = "ai_fake"

    decision = _neutral_ai_decision(FakeAgent(), snapshot, "technical")
    assert decision.bias == Bias.NEUTRAL
    assert decision.confidence == 0
    assert decision.metadata.get("provider") == "error"
    assert decision.metadata.get("fallback") == "engine_threadpool"
