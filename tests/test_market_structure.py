from __future__ import annotations

from xauusd_system.agents.structure_fibonacci import StructureFibonacciAgent
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.market_structure import discover_indicator_edges, elliott_wave_context, fibonacci_context
from xauusd_system.models import Bias


def test_fibonacci_context_marks_nearest_retracement_ratio() -> None:
    candles = MockMarketData().snapshot().candles_m15

    context = fibonacci_context(candles, lookback=96)

    assert context["range_high"] > context["range_low"]
    assert context["nearest_ratio"] in {0.236, 0.382, 0.5, 0.618, 0.786}
    assert "in_retracement_zone" in context


def test_elliott_context_returns_pattern_and_pivots() -> None:
    candles = MockMarketData().snapshot().candles_m15

    context = elliott_wave_context(candles, lookback=120)

    assert "pattern" in context
    assert "pivot_count" in context
    assert "pivots" in context


def test_structure_fibonacci_agent_is_advisory_decision() -> None:
    snapshot = MockMarketData().snapshot()

    decision = StructureFibonacciAgent().analyze(snapshot)

    assert decision.agent == "structure_fibonacci"
    assert decision.bias in {Bias.BUY, Bias.SELL, Bias.NEUTRAL}
    assert decision.metadata.get("advisory_only") is True
    assert "fibonacci" in decision.metadata
    assert "elliott" in decision.metadata


def test_indicator_discovery_ranks_candidate_rules() -> None:
    candles = MockMarketData().snapshot().candles_m15 * 4

    rows = discover_indicator_edges(candles, horizon_bars=8)

    assert rows
    assert {row.indicator for row in rows} & {"Fibonacci", "Elliott", "EMA", "Breakout"}
    assert rows[0].score >= rows[-1].score
