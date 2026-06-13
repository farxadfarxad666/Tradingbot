"""Consensus aggregation mode (operator request).

Every non-neutral agent votes its own direction weighted by confidence; a
trade fires only on strong majority agreement (min_agents + min_fraction).
No hit-rate gating, no inversion — all agents play forward.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from xauusd_system.config import AppConfig
from xauusd_system.core.aggregator import SignalAggregator
from xauusd_system.models import AgentDecision, Bias, RiskLevel, TradeAction, TradingHorizon


def _d(agent: str, bias: Bias, conf: int, now: datetime) -> AgentDecision:
    return AgentDecision(
        agent=agent,
        symbol="GOLD",
        bias=bias,
        confidence=conf,
        risk_level=RiskLevel.MEDIUM,
        reason="t",
        valid_until=now + timedelta(minutes=15),
        metadata={},
    )


def _agg(min_agents=5, min_fraction=0.6) -> SignalAggregator:
    return SignalAggregator(
        AppConfig().weights,
        consensus_mode=True,
        consensus_min_agents=min_agents,
        consensus_min_fraction=min_fraction,
    )


def test_strong_majority_fires_trade() -> None:
    now = datetime.now(timezone.utc)
    decisions = [_d(f"a{i}", Bias.BUY, 70, now) for i in range(7)] + [_d("z", Bias.SELL, 70, now)]
    signal = _agg(min_agents=5, min_fraction=0.6).combine("GOLD", decisions, now, TradingHorizon.SHORT)
    assert signal.action == TradeAction.BUY
    m = signal.forecast["math_breakdown"]
    assert m["consensus_agreement_count"] == 7
    assert m["passes_consensus"] is True
    # Confirmed consensus -> directional score on the +70..+100 scale.
    assert signal.score >= 70.0
    assert m["score_floor"] == 70.0


def test_confirmed_sell_scores_at_or_below_minus_70() -> None:
    now = datetime.now(timezone.utc)
    decisions = [_d(f"s{i}", Bias.SELL, 80, now) for i in range(7)]
    signal = _agg(min_agents=5, min_fraction=0.6).combine("GOLD", decisions, now, TradingHorizon.SHORT)
    assert signal.action == TradeAction.SELL
    assert signal.score <= -70.0


def test_unanimous_consensus_scores_100() -> None:
    now = datetime.now(timezone.utc)
    decisions = [_d(f"a{i}", Bias.BUY, 90, now) for i in range(8)]  # unanimous -> strength 1.0
    signal = _agg(min_agents=5, min_fraction=0.6).combine("GOLD", decisions, now, TradingHorizon.SHORT)
    assert signal.action == TradeAction.BUY
    assert signal.score == 100.0


def test_split_vote_stands_down() -> None:
    now = datetime.now(timezone.utc)
    decisions = [_d(f"b{i}", Bias.BUY, 70, now) for i in range(4)] + [
        _d(f"s{i}", Bias.SELL, 70, now) for i in range(4)
    ]
    signal = _agg(min_agents=5, min_fraction=0.6).combine("GOLD", decisions, now, TradingHorizon.SHORT)
    assert signal.action == TradeAction.NO_TRADE


def test_too_few_agents_stands_down_even_if_unanimous() -> None:
    now = datetime.now(timezone.utc)
    decisions = [_d(f"a{i}", Bias.BUY, 90, now) for i in range(3)]  # unanimous but only 3
    signal = _agg(min_agents=5, min_fraction=0.6).combine("GOLD", decisions, now, TradingHorizon.SHORT)
    assert signal.action == TradeAction.NO_TRADE
    assert signal.forecast["math_breakdown"]["consensus_strength"] == 1.0


def test_all_agents_recorded_in_contributions() -> None:
    now = datetime.now(timezone.utc)
    decisions = [_d(f"a{i}", Bias.BUY, 60, now) for i in range(6)] + [_d("n", Bias.NEUTRAL, 0, now)]
    signal = _agg().combine("GOLD", decisions, now, TradingHorizon.SHORT)
    contribs = signal.forecast["math_breakdown"]["contributions"]
    # NEUTRAL agent does not vote; the 6 BUY agents all contribute weight.
    assert len(contribs) == 6
    assert all(c["weight"] > 0 for c in contribs)
