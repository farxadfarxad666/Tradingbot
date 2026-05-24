"""H5 — Block pyramiding when portfolio open_risk crosses a fraction of cap.

The audit (`audit H5`) flagged that the existing pyramid_veto only checks
`floating_pnl < 0`. With `position_risk_budget_pcts=[3.0]*8` an operator can
stack 8 positions at 3% each, totaling 24% of equity in slot-risk alone —
but the hard cap `max_total_open_risk_pct=10%` would already be blown by
then. The new gate stops add-ons earlier: when open_risk crosses
``pyramid_open_risk_threshold_pct`` of the hard cap (default 60%).
"""
from __future__ import annotations

import pytest

from xauusd_system.config import AppConfig, RiskConfig
from xauusd_system.core.risk import RiskEngine
from xauusd_system.models import (
    AccountState,
    AgentDecision,
    Bias,
    CompositeSignal,
    MacroState,
    MarketSnapshot,
    PoliticalState,
    RiskLevel,
    Tick,
    TradeAction,
)
from datetime import datetime, timezone


def _snapshot(price: float = 4500.0) -> MarketSnapshot:
    return MarketSnapshot(
        symbol="GOLD",
        tick=Tick(
            time=datetime.now(timezone.utc),
            bid=price - 0.3,
            ask=price + 0.3,
        ),
        candles_m5=[],
        candles_m15=[],
        candles_h1=[],
        candles_h4=[],
        candles_d1=[],
        macro=MacroState(),
        political=PoliticalState(),
    )


def _signal_sell() -> CompositeSignal:
    return CompositeSignal(
        symbol="GOLD",
        action=TradeAction.SELL,
        score=-80.0,
        confidence=85,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[
            AgentDecision(
                agent="technical",
                symbol="GOLD",
                bias=Bias.SELL,
                confidence=75,
                risk_level=RiskLevel.LOW,
                reason="trend bearish",
                valid_until=datetime.now(timezone.utc),
                metadata={
                    "atr_m15": 5.0,
                    "rsi_m15": 50.0,
                    "support_m15": 4400.0,
                    "resistance_m15": 4550.0,
                },
            ),
        ],
        forecast={"setup_identity": {"setup_id": "test"}},
    )


def _engine(threshold: float = 0.6, max_total: float = 10.0) -> RiskEngine:
    config = AppConfig()
    risk = RiskConfig(
        max_total_open_risk_pct=max_total,
        pyramid_open_risk_threshold_pct=threshold,
        # Keep other gates permissive so we isolate the open-risk check
        risk_per_trade_pct=2.0,
        max_open_positions=8,
        max_total_open_lot_size=99.0,
        session_blocked_sell_hours_utc=(),
        session_blocked_hours_utc=(),
        block_high_impact_news=False,
        block_high_political_risk=False,
        require_protected_positions=False,
        min_signal_score=10.0,  # let our score=80 pass
        live_min_signal_score=10.0,
        min_direction_agreement=0,
    )
    return RiskEngine(config.symbol, risk)


def test_pyramid_gate_blocks_when_open_risk_above_threshold() -> None:
    """equity=10k, cap=10% → 1000$ portfolio budget. 60% threshold = 600$.
    With open_risk=$700 (70% of cap), add-on must be blocked."""
    engine = _engine(threshold=0.6, max_total=10.0)
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        open_positions=2,
        open_risk_amount=700.0,
        floating_pnl=50.0,  # positive: bypass martingale check
    )
    decision = engine.evaluate(
        snapshot=_snapshot(),
        signal=_signal_sell(),
        account=account,
    )
    assert decision.allowed is False
    assert "portfolio open_risk" in decision.reason
    assert "60%" in decision.reason


def test_pyramid_gate_allows_when_below_threshold() -> None:
    """open_risk=$400 (40% of $1000 cap, below 60% threshold) → add-on allowed."""
    engine = _engine(threshold=0.6, max_total=10.0)
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        open_positions=1,
        open_risk_amount=400.0,
        floating_pnl=50.0,
    )
    decision = engine.evaluate(
        snapshot=_snapshot(),
        signal=_signal_sell(),
        account=account,
    )
    assert decision.allowed is True or "portfolio open_risk" not in (decision.reason or "")


def test_pyramid_gate_disabled_when_threshold_is_1_0() -> None:
    """pyramid_open_risk_threshold_pct=1.0 means "use the hard cap only" — no early gate."""
    engine = _engine(threshold=1.0, max_total=10.0)
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        open_positions=2,
        open_risk_amount=800.0,
        floating_pnl=50.0,
    )
    decision = engine.evaluate(
        snapshot=_snapshot(),
        signal=_signal_sell(),
        account=account,
    )
    # The H5 gate is disabled; either trade passes or fails for a non-H5 reason.
    assert "portfolio open_risk" not in (decision.reason or "")


def test_pyramid_gate_skipped_when_no_open_positions() -> None:
    """First entry (open_positions=0) is not "pyramiding" — gate must not apply."""
    engine = _engine(threshold=0.6, max_total=10.0)
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        open_positions=0,
        open_risk_amount=0.0,
        floating_pnl=0.0,
    )
    decision = engine.evaluate(
        snapshot=_snapshot(),
        signal=_signal_sell(),
        account=account,
    )
    assert "portfolio open_risk" not in (decision.reason or "")


def test_pyramid_gate_floating_loss_takes_priority() -> None:
    """When basket is in floating loss, the martingale check (Check 1) fires before
    the open-risk check (Check 1b) — order matters for clearer operator messages."""
    engine = _engine(threshold=0.6, max_total=10.0)
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        open_positions=2,
        open_risk_amount=700.0,  # above 60% threshold
        floating_pnl=-200.0,  # negative basket
    )
    decision = engine.evaluate(
        snapshot=_snapshot(),
        signal=_signal_sell(),
        account=account,
    )
    assert decision.allowed is False
    # Martingale message wins over portfolio message
    assert "martingale" in decision.reason
