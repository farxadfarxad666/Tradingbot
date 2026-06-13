"""Dynamic agent weighting in SignalAggregator (Claude audit 0.1).

The aggregator scales each agent's static weight — and each peer's
agreement/conflict bonus — by a multiplier derived from that agent's
historical hit rate at the trade horizon:

  hit_rate 50.0%   -> multiplier 0.0   (coin flip contributes nothing)
  hit_rate 52.5%   -> multiplier 1.0   (neutral: full static weight)
  hit_rate >=53.75%-> multiplier 1.5   (capped upside)

Agents with fewer than `dynamic_weight_min_samples` matured outcomes keep
their static weight (neutral 1.0). The whole mechanism is gated by
`dynamic_weighting` so it can be disabled without a code change.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from xauusd_system.config import AppConfig
from xauusd_system.core.aggregator import (
    SignalAggregator,
    _hit_rate_weight_multiplier,
)
from xauusd_system.models import AgentDecision, Bias, RiskLevel, TradeAction, TradingHorizon


def _make_decision(
    agent: str, bias: Bias, confidence: int, *, snapshot_time: datetime
) -> AgentDecision:
    return AgentDecision(
        agent=agent,
        symbol="GOLD",
        bias=bias,
        confidence=confidence,
        risk_level=RiskLevel.MEDIUM,
        reason="test",
        valid_until=snapshot_time + timedelta(minutes=15),
        metadata={"adx_h1": 30.0, "rsi_m15": 50.0, "atr_m15": 5.0},
    )


def _write_perf_artifact(
    artifacts_dir: Path, horizon_minutes: int, agents: dict[str, tuple[float, int]]
) -> None:
    """agents: {name: (hit_rate_pct, samples)}."""
    payload = {
        "status": "agent-performance-ready",
        "horizon_minutes": horizon_minutes,
        "agents": {
            name: {"hit_rate_pct": hit_rate_pct, "samples": samples}
            for name, (hit_rate_pct, samples) in agents.items()
        },
    }
    (artifacts_dir / f"agent_performance_{horizon_minutes}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


# --- multiplier math --------------------------------------------------------

def test_multiplier_zero_at_coin_flip() -> None:
    assert _hit_rate_weight_multiplier(0.50) == 0.0


def test_multiplier_zeroes_below_fifty() -> None:
    assert _hit_rate_weight_multiplier(0.44) == 0.0
    assert _hit_rate_weight_multiplier(0.486) == 0.0


def test_multiplier_neutral_at_52_5_pct() -> None:
    # (0.525 - 0.5) * 40 = 1.0 — agent keeps its full static weight.
    assert _hit_rate_weight_multiplier(0.525) == pytest.approx(1.0)


def test_multiplier_caps_at_1_5() -> None:
    assert _hit_rate_weight_multiplier(0.60) == 1.5
    assert _hit_rate_weight_multiplier(0.99) == 1.5


# --- behaviour --------------------------------------------------------------

def test_disabled_flag_records_static_weights(tmp_path: Path) -> None:
    config = AppConfig()
    _write_perf_artifact(tmp_path, 60, {"technical": (44.0, 5000)})
    aggregator = SignalAggregator(
        config.weights, dynamic_weighting=False, artifacts_dir=tmp_path
    )
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 70, snapshot_time=now)

    signal = aggregator.combine("GOLD", [technical], now, TradingHorizon.SHORT)

    dyn = signal.forecast["math_breakdown"]["dynamic_weighting"]
    assert dyn["enabled"] is False
    assert dyn["agents"] == {}


def test_low_sample_agent_keeps_static_weight(tmp_path: Path) -> None:
    """An agent below the min-sample threshold must not be down-weighted —
    we lack the evidence to adjust it."""
    config = AppConfig()
    # 44% but only 300 samples (< default 500) -> left neutral.
    _write_perf_artifact(tmp_path, 60, {"technical": (44.0, 300)})
    aggregator = SignalAggregator(config.weights, dynamic_weighting=True, artifacts_dir=tmp_path)
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 70, snapshot_time=now)

    signal = aggregator.combine("GOLD", [technical], now, TradingHorizon.SHORT)

    # Not in the audit -> multiplier stayed 1.0 (no adjustment applied).
    assert "technical" not in signal.forecast["math_breakdown"]["dynamic_weighting"]["agents"]


def test_sub_fifty_agent_recorded_with_zero_multiplier(tmp_path: Path) -> None:
    config = AppConfig()
    _write_perf_artifact(tmp_path, 60, {"technical": (44.0, 11000)})
    aggregator = SignalAggregator(config.weights, dynamic_weighting=True, artifacts_dir=tmp_path)
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 70, snapshot_time=now)

    signal = aggregator.combine("GOLD", [technical], now, TradingHorizon.SHORT)

    audit = signal.forecast["math_breakdown"]["dynamic_weighting"]["agents"]
    assert audit["technical"]["multiplier"] == 0.0
    assert audit["technical"]["effective_weight"] == 0.0
    assert audit["technical"]["samples"] == 11000


def test_sub_fifty_peer_agreement_bonus_suppressed(tmp_path: Path) -> None:
    """The real impact path: in a technical-led SHORT forecast, a peer that
    agrees but has a sub-50% hit rate must not add an agreement bonus."""
    config = AppConfig()
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 70, snapshot_time=now)
    gold_regime = _make_decision("gold_regime", Bias.BUY, 80, snapshot_time=now)

    # Baseline: dynamic weighting OFF -> gold_regime agreement counts.
    baseline = SignalAggregator(
        config.weights, dynamic_weighting=False, artifacts_dir=tmp_path
    ).combine("GOLD", [technical, gold_regime], now, TradingHorizon.SHORT)
    baseline_agreement = baseline.forecast["math_breakdown"]["agreement_bonus_total"]
    assert baseline_agreement > 0.0

    # Dynamic ON with gold_regime at 44% (coin-flip peer) -> agreement suppressed.
    _write_perf_artifact(tmp_path, 60, {"gold_regime": (44.0, 18000)})
    suppressed = SignalAggregator(
        config.weights, dynamic_weighting=True, artifacts_dir=tmp_path
    ).combine("GOLD", [technical, gold_regime], now, TradingHorizon.SHORT)
    assert suppressed.forecast["math_breakdown"]["agreement_bonus_total"] == 0.0


def test_proven_peer_above_threshold_keeps_agreement(tmp_path: Path) -> None:
    config = AppConfig()
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 70, snapshot_time=now)
    gold_regime = _make_decision("gold_regime", Bias.BUY, 80, snapshot_time=now)

    # 56% hit rate -> multiplier (0.56-0.5)*40 = 2.4 capped to 1.5 -> bonus kept.
    _write_perf_artifact(tmp_path, 60, {"gold_regime": (56.0, 18000)})
    signal = SignalAggregator(config.weights, dynamic_weighting=True, artifacts_dir=tmp_path).combine(
        "GOLD", [technical, gold_regime], now, TradingHorizon.SHORT
    )
    assert signal.forecast["math_breakdown"]["agreement_bonus_total"] > 0.0


# --- lead-agent scaling (audit 0.1, decision: scale lead conviction) --------

def test_coin_flip_lead_collapses_to_no_trade(tmp_path: Path) -> None:
    """A technical-led SHORT forecast must NOT fire when the lead agent is a
    coin flip — its conviction is scaled to ~0 and falls below threshold."""
    config = AppConfig()
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 80, snapshot_time=now)

    # Baseline OFF -> the 48-50%-era technical lead still trades.
    baseline = SignalAggregator(
        config.weights, dynamic_weighting=False, artifacts_dir=tmp_path
    ).combine("GOLD", [technical], now, TradingHorizon.SHORT)
    assert baseline.action == TradeAction.BUY

    # Dynamic ON, technical at 44% (12k samples) -> lead mult 0 -> NO_TRADE.
    _write_perf_artifact(tmp_path, 60, {"technical": (44.0, 12000)})
    dynamic = SignalAggregator(
        config.weights, dynamic_weighting=True, artifacts_dir=tmp_path
    ).combine("GOLD", [technical], now, TradingHorizon.SHORT)
    assert dynamic.action == TradeAction.NO_TRADE
    assert dynamic.forecast["math_breakdown"]["lead_multiplier"] == 0.0


def test_proven_lead_still_trades(tmp_path: Path) -> None:
    config = AppConfig()
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 80, snapshot_time=now)

    # 56% -> mult capped 1.5 -> conviction amplified, still well above threshold.
    _write_perf_artifact(tmp_path, 60, {"technical": (56.0, 12000)})
    signal = SignalAggregator(
        config.weights, dynamic_weighting=True, artifacts_dir=tmp_path
    ).combine("GOLD", [technical], now, TradingHorizon.SHORT)
    assert signal.action == TradeAction.BUY
    assert signal.forecast["math_breakdown"]["lead_multiplier"] == 1.5
