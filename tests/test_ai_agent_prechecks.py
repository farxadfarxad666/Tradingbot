"""Deterministic abstention gates for the AI agents (operator request).

Each AI agent now abstains BEFORE spending an LLM call when its domain has no
exploitable signal (chop / MTF conflict for technical, flat macro for
fundamental, no political tension for macro-political). The gate is
deterministic and testable; the prompt reframe (confirm-clean-setup, abstain
on noise) can only be validated forward in shadow mode.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from xauusd_system.agents.ai_fundamental import AIFundamentalAgent
from xauusd_system.agents.ai_macro_political import AIMacroPoliticalAgent
from xauusd_system.agents.ai_technical import AITechnicalAgent
from xauusd_system.models import (
    Candle,
    MacroState,
    MarketSnapshot,
    PoliticalRegime,
    PoliticalState,
    Tick,
)


class _RaisingProvider:
    """complete_json must NOT be reached when the agent abstains."""

    provider = "openai"
    model = "test"

    def complete_json(self, instructions: str, input_text: str):
        raise AssertionError("LLM should not be called when the agent abstains")


def _h1(n: int, *, trend: bool) -> list[Candle]:
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    out = []
    price = 2000.0
    for i in range(n):
        price += (1.5 if trend else 0.0) + (0.0 if trend else 2.0 * math.sin(i / 2.0))
        o = price
        c = price + (1.0 if trend else 0.0)
        out.append(Candle(time=t0 + timedelta(hours=i), open=o, high=max(o, c) + 0.5, low=min(o, c) - 0.5, close=c, tick_volume=100))
    return out


def _snapshot(h1: list[Candle], *, macro: MacroState | None = None, political: PoliticalState | None = None) -> MarketSnapshot:
    now = datetime(2024, 2, 1, tzinfo=timezone.utc)
    return MarketSnapshot(
        symbol="GOLD",
        tick=Tick(time=now, bid=2000.0, ask=2000.0),
        candles_m5=[],
        candles_m15=h1[-80:],
        candles_h1=h1,
        candles_h4=[],
        candles_d1=[],
        macro=macro or MacroState(),
        political=political or PoliticalState(),
    )


# --- ai_technical ----------------------------------------------------------

def test_technical_abstains_on_insufficient_history() -> None:
    agent = AITechnicalAgent(provider=_RaisingProvider(), enabled=True)
    d = agent.analyze(_snapshot(_h1(50, trend=True)))
    assert d.metadata["provider"] == "deterministic_abstain"
    assert "insufficient_h1_history" in d.metadata["abstain_reason"]


def test_technical_abstains_on_chop() -> None:
    agent = AITechnicalAgent(provider=_RaisingProvider(), enabled=True)
    d = agent.analyze(_snapshot(_h1(250, trend=False)))
    assert d.metadata["provider"] == "deterministic_abstain"
    assert "no_trend_adx" in d.metadata["abstain_reason"]


def test_technical_proceeds_on_clean_trend() -> None:
    # MockLLMProvider (default) is used; precheck must pass so the LLM path runs.
    agent = AITechnicalAgent(enabled=True)
    d = agent.analyze(_snapshot(_h1(250, trend=True)))
    assert d.metadata["provider"] != "deterministic_abstain"


# --- ai_fundamental --------------------------------------------------------

def test_fundamental_abstains_on_flat_macro() -> None:
    agent = AIFundamentalAgent(provider=_RaisingProvider(), enabled=True)
    d = agent.analyze(_snapshot(_h1(10, trend=True), macro=MacroState()))
    assert d.metadata["provider"] == "deterministic_abstain"
    assert "no_macro_signal_flat" in d.metadata["abstain_reason"]


def test_fundamental_proceeds_on_macro_signal() -> None:
    agent = AIFundamentalAgent(enabled=True)
    d = agent.analyze(_snapshot(_h1(10, trend=True), macro=MacroState(dxy_trend=0.4)))
    assert d.metadata["provider"] != "deterministic_abstain"


# --- ai_macro_political ----------------------------------------------------

def test_macro_political_abstains_when_quiet() -> None:
    agent = AIMacroPoliticalAgent(provider=_RaisingProvider(), enabled=True)
    d = agent.analyze(_snapshot(_h1(10, trend=True), political=PoliticalState()))
    assert d.metadata["provider"] == "deterministic_abstain"
    assert "no_political_tension" in d.metadata["abstain_reason"]


def test_macro_political_proceeds_on_tension() -> None:
    agent = AIMacroPoliticalAgent(enabled=True)
    pol = PoliticalState(regime=PoliticalRegime.HIGH, safe_haven_pressure=0.6)
    d = agent.analyze(_snapshot(_h1(10, trend=True), political=pol))
    assert d.metadata["provider"] != "deterministic_abstain"
