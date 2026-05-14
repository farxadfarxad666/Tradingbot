from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from xauusd_system.config import AppConfig, apply_risk_mode, infer_risk_mode
from xauusd_system.core.aggregator import SignalAggregator
from xauusd_system.core.engine import TradingEngine
from xauusd_system.core.risk import RiskEngine
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.agents.gold_regime import GoldRegimeAgent
from xauusd_system.agents.model_ranked_indicators import ModelRankedIndicatorAgent
from xauusd_system.agents.rectangle_breakout import RectangleBreakoutAgent
from xauusd_system.agents.structure_fibonacci import StructureFibonacciAgent
from xauusd_system.models import (
    AccountState,
    AgentDecision,
    Bias,
    Candle,
    CompositeSignal,
    MacroState,
    MarketSnapshot,
    PoliticalRegime,
    PoliticalState,
    RiskLevel,
    Tick,
    TradeAction,
    TradingHorizon,
)


def test_engine_runs_one_mock_cycle() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)

    result = TradingEngine(config).evaluate_once(snapshot, account)

    assert result.signal.symbol == snapshot.symbol
    assert result.signal.agent_decisions
    assert any(item.agent == "gold_regime" for item in result.signal.agent_decisions)
    assert any(item.agent == "model_ranked_indicator" for item in result.signal.agent_decisions)
    assert any(item.agent == "structure_fibonacci" for item in result.signal.agent_decisions)
    assert any(item.agent == "rectangle_breakout" for item in result.signal.agent_decisions)
    assert result.horizon.horizon == TradingHorizon.LONG
    assert result.risk.reason
    assert result.knowledge.notes
    assert result.execution.message


def test_horizon_risk_uses_dashboard_runtime_controls() -> None:
    config = AppConfig(
        risk=replace(
            AppConfig().risk,
            risk_per_trade_pct=10.0,
            position_risk_budget_pcts=(10.0,) * 5,
            max_open_positions=5,
            max_trades_per_day=0,
            min_signal_score=55.0,
            atr_stop_multiplier=1.7,
            take_profit_r_multiple=2.1,
        )
    )

    short_risk, _ = config.risk.for_horizon("SHORT", config.symbol)
    long_risk, _ = config.risk.for_horizon("LONG", config.symbol)

    for risk in (short_risk, long_risk):
        assert risk.risk_per_trade_pct == 10.0
        assert risk.position_risk_budget_pcts == (10.0,) * 5
        assert risk.max_open_positions == 5
        assert risk.max_trades_per_day == 0
        assert risk.min_signal_score == 55.0
        assert risk.atr_stop_multiplier == 1.7
        assert risk.take_profit_r_multiple == 2.1


def test_risk_modes_apply_capped_profiles() -> None:
    safe = apply_risk_mode(AppConfig(), "safe")
    normal = apply_risk_mode(AppConfig(), "normal")
    aggressive = apply_risk_mode(AppConfig(), "aggressive")

    assert infer_risk_mode(safe.risk) == "safe"
    assert safe.risk.max_daily_loss_pct == 3.0
    assert safe.risk.min_signal_score == 95.0
    assert safe.risk.require_demo_account is False

    assert infer_risk_mode(normal.risk) == "normal"
    assert normal.risk.risk_per_trade_pct == 1.0
    assert normal.risk.max_total_open_risk_pct == 5.0

    assert infer_risk_mode(aggressive.risk) == "aggressive"
    assert aggressive.risk.risk_per_trade_pct == 2.0
    assert aggressive.risk.max_daily_loss_pct == 8.0
    assert aggressive.risk.require_demo_account is False


def test_gold_regime_agent_classifies_clean_bull_trend() -> None:
    snapshot = MockMarketData().snapshot()

    decision = GoldRegimeAgent().analyze(snapshot)

    assert decision.agent == "gold_regime"
    assert decision.bias == Bias.BUY
    assert decision.confidence >= 60
    assert decision.metadata["regime"].startswith("gold_bull_trend")


def test_structure_fibonacci_agent_adds_advisory_context() -> None:
    snapshot = MockMarketData().snapshot()

    decision = StructureFibonacciAgent().analyze(snapshot)

    assert decision.agent == "structure_fibonacci"
    assert decision.metadata["advisory_only"] is True
    assert "fibonacci" in decision.metadata
    assert "elliott" in decision.metadata


def test_model_ranked_indicator_confirms_buy_breakout_only() -> None:
    snapshot = MockMarketData().snapshot()
    previous_high = max(item.high for item in snapshot.candles_m15[-25:-1])
    breakout_snapshot = replace(snapshot, tick=replace(snapshot.tick, bid=previous_high + 0.10, ask=previous_high + 0.20))

    decision = ModelRankedIndicatorAgent().analyze(breakout_snapshot)

    assert decision.agent == "model_ranked_indicator"
    assert decision.bias == Bias.BUY
    assert decision.confidence == 53
    assert decision.metadata["candidate_rule"] == "m15_24_bar_breakout"
    assert decision.metadata["candidate_recommendation"] == "candidate"
    assert decision.metadata["breakout_up"] is True


def test_model_ranked_indicator_does_not_approve_sell_breakdown() -> None:
    snapshot = MockMarketData().snapshot()
    previous_low = min(item.low for item in snapshot.candles_m15[-25:-1])
    breakdown_snapshot = replace(snapshot, tick=replace(snapshot.tick, bid=previous_low - 0.20, ask=previous_low - 0.10))

    decision = ModelRankedIndicatorAgent().analyze(breakdown_snapshot)

    assert decision.bias == Bias.NEUTRAL
    assert decision.metadata["breakdown_down"] is True
    assert "not an approved" in decision.reason


def test_rectangle_breakout_agent_confirms_critical_buy_breakout() -> None:
    now = datetime.now(timezone.utc)
    base = 4700.0
    rectangle = [
        Candle(
            time=now - timedelta(minutes=15 * (45 - index)),
            open=base,
            high=base + 1.0,
            low=base - 1.0,
            close=base,
        )
        for index in range(45)
    ]
    snapshot = MarketSnapshot(
        symbol="GOLD",
        tick=Tick(time=now, bid=base + 1.45, ask=base + 1.55),
        candles_m5=[],
        candles_m15=rectangle,
        candles_h1=rectangle,
        macro=MacroState(high_impact_event_now=True),
    )

    decision = RectangleBreakoutAgent().analyze(snapshot)

    assert decision.bias == Bias.BUY
    assert decision.confidence >= 75
    assert decision.metadata["news_exception_candidate"] is True


def test_model_ranked_indicator_is_only_confirmation() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    model_breakout = AgentDecision(
        agent="model_ranked_indicator",
        symbol=snapshot.symbol,
        bias=Bias.BUY,
        confidence=53,
        risk_level=RiskLevel.MEDIUM,
        reason="model-ranked M15 24-bar breakout BUY candidate confirmed",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
    )
    technical_buy = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.BUY,
        confidence=65,
        risk_level=RiskLevel.MEDIUM,
        reason="H1 uptrend",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
        metadata={"adx_h1": 30.0, "rsi_m15": 50.0},
    )

    alone = SignalAggregator(config.weights).combine(snapshot.symbol, [model_breakout], snapshot.tick.time, TradingHorizon.SHORT)
    confirmed = SignalAggregator(config.weights).combine(
        snapshot.symbol,
        [technical_buy, model_breakout],
        snapshot.tick.time,
        TradingHorizon.SHORT,
    )

    assert alone.action == TradeAction.NO_TRADE
    assert confirmed.action == TradeAction.BUY
    assert any("model_ranked_indicator_agreement_bonus" in item for item in confirmed.forecast["components"])


def test_gold_regime_can_confirm_short_forecast() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    technical_sell = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.SELL,
        confidence=65,
        risk_level=RiskLevel.MEDIUM,
        reason="H1 downtrend with ADX confirmation",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
        metadata={"adx_h1": 46.0, "rsi_m15": 56.0, "atr_m15": 8.0},
    )
    gold_sell = AgentDecision(
        agent="gold_regime",
        symbol=snapshot.symbol,
        bias=Bias.SELL,
        confidence=70,
        risk_level=RiskLevel.MEDIUM,
        reason="clean gold bear structure",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
        metadata={"regime": "gold_bear_trend_strong"},
    )

    signal = SignalAggregator(config.weights).combine(
        snapshot.symbol,
        [technical_sell, gold_sell],
        snapshot.tick.time,
        TradingHorizon.SHORT,
    )

    assert signal.action == TradeAction.SELL
    assert signal.score <= -78
    assert any("gold_regime_agreement_bonus" in item for item in signal.forecast["components"])


def test_short_horizon_uses_forecast_not_weighted_vote_only() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    technical_sell = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.SELL,
        confidence=65,
        risk_level=RiskLevel.MEDIUM,
        reason="H1 downtrend with ADX confirmation",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
        metadata={"adx_h1": 46.0, "rsi_m15": 56.0, "atr_m15": 8.0},
    )
    fundamental_neutral = AgentDecision(
        agent="fundamental",
        symbol=snapshot.symbol,
        bias=Bias.NEUTRAL,
        confidence=15,
        risk_level=RiskLevel.MEDIUM,
        reason="mixed macro",
        valid_until=snapshot.tick.time + timedelta(hours=1),
    )

    signal = SignalAggregator(config.weights).combine(
        snapshot.symbol,
        [technical_sell, fundamental_neutral],
        snapshot.tick.time,
        TradingHorizon.SHORT,
    )

    assert signal.action == TradeAction.SELL
    assert signal.score <= -70
    assert signal.forecast["basis"] == "short-technical-forecast"


def test_mixed_gold_regime_breakout_can_trade_short_but_not_long() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    technical_neutral = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.NEUTRAL,
        confidence=25,
        risk_level=RiskLevel.MEDIUM,
        reason="mixed H1 structure",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
        metadata={"adx_h1": 42.0, "rsi_m15": 60.0, "atr_m15": 6.0},
    )
    gold_breakout = AgentDecision(
        agent="gold_regime",
        symbol=snapshot.symbol,
        bias=Bias.BUY,
        confidence=72,
        risk_level=RiskLevel.MEDIUM,
        reason="SHORT-horizon BUY after confirmed M15 resistance breakout",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
        metadata={"regime": "gold_mixed_reclaim_strong"},
    )

    short_signal = SignalAggregator(config.weights).combine(
        snapshot.symbol,
        [technical_neutral, gold_breakout],
        snapshot.tick.time,
        TradingHorizon.SHORT,
    )
    long_signal = SignalAggregator(config.weights).combine(
        snapshot.symbol,
        [technical_neutral, gold_breakout],
        snapshot.tick.time,
        TradingHorizon.LONG,
    )

    assert short_signal.action == TradeAction.BUY
    assert short_signal.forecast["basis"] == "gold-regime-forecast"
    assert long_signal.action == TradeAction.NO_TRADE


def test_risk_engine_controls_extreme_political_risk_without_vetoing_forecast() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    snapshot = replace(
        snapshot,
        political=PoliticalState(
            regime=PoliticalRegime.EXTREME,
            safe_haven_pressure=0.9,
            manual_note="test extreme event",
        ),
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.EXTREME,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert risk.action == TradeAction.BUY
    assert any("extreme political risk" in control for control in risk.controls)
    assert risk.lot_size <= config.risk.max_lot_size


def test_risk_engine_session_gate_blocks_configured_utc_hours() -> None:
    """When session_gate_enabled=True, entries at blocked UTC hours return NO_TRADE.

    Motivated by hour-18/21 UTC overnight-SL drain found in matched-trade analysis
    (see session_gate_simulator.py and 14:05 bridge entry).
    """
    from datetime import datetime, timezone
    config = AppConfig()
    risk_config = replace(
        config.risk,
        session_gate_enabled=True,
        session_blocked_hours_utc=(21,),
    )
    snapshot = MockMarketData().snapshot()
    # Force tick time into the blocked hour
    blocked_tick = Tick(time=datetime(2026, 5, 14, 21, 30, tzinfo=timezone.utc), bid=4500.0, ask=4500.5)
    snapshot_blocked = replace(snapshot, tick=blocked_tick)
    account = AccountState(balance=10_000.0, equity=10_000.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.MEDIUM,
        reasons=["test"],
        agent_decisions=[],
    )

    blocked = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot_blocked, account)
    assert not blocked.allowed
    assert "session gate" in (blocked.reason or "").lower()
    assert any("session_blocked" in control for control in blocked.controls)

    # Same configuration, but tick time at hour 14 — should NOT trigger session gate.
    allowed_tick = Tick(time=datetime(2026, 5, 14, 14, 30, tzinfo=timezone.utc), bid=4500.0, ask=4500.5)
    snapshot_allowed = replace(snapshot, tick=allowed_tick)
    allowed = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot_allowed, account)
    assert "session gate" not in (allowed.reason or "").lower()

    # Gate disabled — even at hour 21, session gate must not fire.
    rc_disabled = replace(risk_config, session_gate_enabled=False)
    not_gated = RiskEngine(config.symbol, rc_disabled).evaluate(signal, snapshot_blocked, account)
    assert "session gate" not in (not_gated.reason or "").lower()


def test_risk_engine_session_gate_blocks_sell_only_when_configured() -> None:
    """Direction-aware session gate: SELL at hour 18 UTC blocked, BUY at same hour allowed.

    Motivated by asymmetry of bear killer pattern (gold gap-up overnight traps shorts;
    longs may benefit). See bridge.md 15:35 — direction-aware Variant B.
    """
    from datetime import datetime, timezone
    config = AppConfig()
    risk_config = replace(
        config.risk,
        session_gate_enabled=True,
        session_blocked_hours_utc=(),
        session_blocked_sell_hours_utc=(18, 21),
        session_blocked_buy_hours_utc=(),
    )
    snapshot = MockMarketData().snapshot()
    blocked_tick = Tick(time=datetime(2026, 5, 14, 18, 30, tzinfo=timezone.utc), bid=4500.0, ask=4500.5)
    snapshot_at_18 = replace(snapshot, tick=blocked_tick)
    account = AccountState(balance=10_000.0, equity=10_000.0)

    sell_signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-80.0, confidence=80,
        risk_level=RiskLevel.MEDIUM, reasons=["test"], agent_decisions=[],
    )
    buy_signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.BUY, score=80.0, confidence=80,
        risk_level=RiskLevel.MEDIUM, reasons=["test"], agent_decisions=[],
    )

    # SELL at hour 18 — blocked
    sell_result = RiskEngine(config.symbol, risk_config).evaluate(sell_signal, snapshot_at_18, account)
    assert not sell_result.allowed
    assert "sell" in (sell_result.reason or "").lower()
    assert any("session_blocked: sell_hour_18" in c for c in sell_result.controls)

    # BUY at hour 18 — should pass session gate (may fail other checks but NOT session)
    buy_result = RiskEngine(config.symbol, risk_config).evaluate(buy_signal, snapshot_at_18, account)
    assert "session gate" not in (buy_result.reason or "").lower()
    assert not any("session_blocked" in c for c in (buy_result.controls or []))

    # SELL at hour 21 — also blocked (in the sell list)
    snapshot_at_21 = replace(snapshot, tick=Tick(
        time=datetime(2026, 5, 14, 21, 30, tzinfo=timezone.utc), bid=4500.0, ask=4500.5,
    ))
    sell_at_21 = RiskEngine(config.symbol, risk_config).evaluate(sell_signal, snapshot_at_21, account)
    assert not sell_at_21.allowed
    assert "sell" in (sell_at_21.reason or "").lower()

    # BUY at hour 21 — should pass
    buy_at_21 = RiskEngine(config.symbol, risk_config).evaluate(buy_signal, snapshot_at_21, account)
    assert "session gate" not in (buy_at_21.reason or "").lower()


def test_risk_engine_ignores_high_spread_as_trade_gate() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    snapshot = replace(snapshot, tick=Tick(time=snapshot.tick.time, bid=2300.0, ask=2301.0))
    account = AccountState(balance=10_000.0, equity=10_000.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert "spread/session gate" not in risk.controls


def test_risk_engine_allows_strong_signal_with_wide_spread_in_active_session() -> None:
    config = AppConfig()
    risk_config, symbol_config = config.risk.for_horizon("SHORT", config.symbol)
    snapshot = MockMarketData().snapshot()
    snapshot = replace(
        snapshot,
        tick=Tick(time=datetime(2026, 4, 29, 13, 0, tzinfo=timezone.utc), bid=2300.0, ask=2300.37),
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-92.0,
        confidence=92,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(symbol_config, risk_config).evaluate(signal, snapshot, account)

    assert risk.allowed


def test_risk_engine_allows_moderate_signal_above_short_spread_profile() -> None:
    config = AppConfig()
    risk_config, symbol_config = config.risk.for_horizon("SHORT", config.symbol)
    snapshot = MockMarketData().snapshot()
    snapshot = replace(
        snapshot,
        tick=Tick(time=datetime(2026, 4, 29, 13, 0, tzinfo=timezone.utc), bid=2300.0, ask=2300.37),
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-75.0,
        confidence=75,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(symbol_config, risk_config).evaluate(signal, snapshot, account)

    assert risk.allowed


def test_risk_engine_allows_forty_nine_point_spread_for_super_signal() -> None:
    config = AppConfig()
    risk_config, symbol_config = config.risk.for_horizon("SHORT", config.symbol)
    snapshot = MockMarketData().snapshot()
    snapshot = replace(
        snapshot,
        tick=Tick(time=datetime(2026, 4, 29, 13, 0, tzinfo=timezone.utc), bid=2300.0, ask=2300.49),
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(symbol_config, risk_config).evaluate(signal, snapshot, account)

    assert risk.allowed


def test_risk_engine_allows_rollover_spread_as_trade_gate() -> None:
    config = AppConfig()
    risk_config, symbol_config = config.risk.for_horizon("SHORT", config.symbol)
    snapshot = MockMarketData().snapshot()
    snapshot = replace(
        snapshot,
        tick=Tick(time=datetime(2026, 4, 29, 22, 0, tzinfo=timezone.utc), bid=2300.0, ask=2300.25),
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(symbol_config, risk_config).evaluate(signal, snapshot, account)

    assert risk.allowed


def test_risk_engine_uses_technical_resistance_stop_for_sell() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    technical_sell = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.SELL,
        confidence=80,
        risk_level=RiskLevel.MEDIUM,
        reason="sell from structure",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
        metadata={
            "atr_m15": 1.0,
            "resistance_m15": snapshot.tick.bid + 10.0,
            "support_m15": snapshot.tick.bid - 20.0,
        },
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-80.0,
        confidence=80,
        risk_level=RiskLevel.MEDIUM,
        reasons=["test"],
        agent_decisions=[technical_sell],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert risk.stop_loss is not None
    assert risk.stop_loss > snapshot.tick.bid + 10.0
    assert risk.take_profit is not None
    assert risk.take_profit < snapshot.tick.bid
    assert any("technical SL from structure" in control for control in risk.controls)
    assert any("technical TP from structure" in control for control in risk.controls)


def test_risk_engine_uses_technical_support_stop_for_buy() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    technical_buy = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.BUY,
        confidence=80,
        risk_level=RiskLevel.MEDIUM,
        reason="buy from structure",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
        metadata={
            "atr_m15": 1.0,
            "support_m15": snapshot.tick.ask - 10.0,
            "resistance_m15": snapshot.tick.ask + 20.0,
        },
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.MEDIUM,
        reasons=["test"],
        agent_decisions=[technical_buy],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert risk.stop_loss is not None
    assert risk.stop_loss < snapshot.tick.ask - 10.0
    assert risk.take_profit is not None
    assert risk.take_profit > snapshot.tick.ask
    assert any("technical SL from structure" in control for control in risk.controls)
    assert any("technical TP from structure" in control for control in risk.controls)


def test_risk_engine_blocks_high_impact_news() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    snapshot = replace(snapshot, macro=replace(snapshot.macro, high_impact_event_soon=True))
    account = AccountState(balance=10_000.0, equity=10_000.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert risk.reason == "high-impact news soon: entry blocked"
    assert "news gate" in risk.controls[0]


def test_risk_engine_monthly_trade_cap_is_disabled_by_default() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        trades_this_month=999,
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed


def test_risk_engine_daily_trade_cap_is_disabled_by_default() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        trades_today=999,
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed


def test_risk_engine_blocks_daily_trade_cap_when_enabled() -> None:
    config = AppConfig()
    risk_config = replace(config.risk, max_trades_per_day=20)
    snapshot = MockMarketData().snapshot()
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        trades_today=20,
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "max trades per day" in risk.reason


def test_risk_engine_blocks_monthly_trade_cap_when_enabled() -> None:
    config = AppConfig()
    risk_config = replace(config.risk, max_trades_per_month=20)
    snapshot = MockMarketData().snapshot()
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        trades_this_month=20,
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "max trades per month" in risk.reason


def test_risk_engine_blocks_when_portfolio_risk_budget_is_full() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        open_risk_amount=10_000.0 * (config.risk.max_total_open_risk_pct / 100.0),
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "portfolio risk budget reached" in risk.reason


def test_risk_engine_micro_balance_keeps_technical_structure_stop() -> None:
    config = AppConfig()
    risk_config = replace(
        config.risk,
        micro_balance_mode=True,
        micro_balance_stop_distance=3.0,
        risk_per_trade_pct=10.0,
        position_risk_budget_pcts=(10.0,),
        max_total_open_risk_pct=20.0,
        max_open_positions=1,
        max_total_open_lot_size=0.03,
        max_lot_size=0.03,
        require_demo_account=False,
    )
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=200.0, equity=245.0, is_demo=False)
    resistance = snapshot.tick.bid + 7.5
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-96.0,
        confidence=96,
        risk_level=RiskLevel.MEDIUM,
        reasons=["test"],
        agent_decisions=[
            AgentDecision(
                agent="technical",
                symbol=snapshot.symbol,
                bias=Bias.SELL,
                confidence=90,
                risk_level=RiskLevel.MEDIUM,
                reason="wide structure",
                valid_until=snapshot.tick.time + timedelta(minutes=15),
                metadata={"atr_m15": 8.0, "resistance_m15": resistance},
            )
        ],
    )

    risk = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert risk.stop_loss is not None
    assert risk.stop_loss > resistance
    assert not any("micro balance stop cap" in control for control in risk.controls)


def test_risk_engine_micro_balance_caps_atr_fallback_stop() -> None:
    config = AppConfig()
    risk_config = replace(
        config.risk,
        micro_balance_mode=True,
        micro_balance_stop_distance=3.0,
        risk_per_trade_pct=10.0,
        position_risk_budget_pcts=(10.0,),
        max_total_open_risk_pct=20.0,
        max_open_positions=1,
        max_total_open_lot_size=0.01,
        require_demo_account=False,
    )
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=30.0, equity=45.0, is_demo=False)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-96.0,
        confidence=96,
        risk_level=RiskLevel.MEDIUM,
        reasons=["test"],
        agent_decisions=[
            AgentDecision(
                agent="technical",
                symbol=snapshot.symbol,
                bias=Bias.SELL,
                confidence=90,
                risk_level=RiskLevel.MEDIUM,
                reason="wide atr without structure",
                valid_until=snapshot.tick.time + timedelta(minutes=15),
                metadata={"atr_m15": 8.0, "resistance_m15": 0.0},
            )
        ],
    )

    risk = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert risk.lot_size == 0.01
    assert risk.risk_amount <= 3.01
    assert any("micro balance stop cap" in control for control in risk.controls)


def test_risk_engine_caps_each_position_risk_to_four_percent() -> None:
    config = AppConfig()
    risk_config = replace(config.risk, max_lot_size=100.0)
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0, open_positions=0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert risk.risk_amount <= 400.0
    assert any("position risk slot #1: 4.00% cap" in control for control in risk.controls)


def test_risk_engine_uses_four_percent_for_second_third_and_tenth_position() -> None:
    config = AppConfig()
    risk_config = replace(config.risk, max_lot_size=100.0)
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    second = RiskEngine(config.symbol, risk_config).evaluate(
        signal,
        snapshot,
        AccountState(balance=10_000.0, equity=10_000.0, open_positions=1),
    )
    third = RiskEngine(config.symbol, risk_config).evaluate(
        signal,
        snapshot,
        AccountState(balance=10_000.0, equity=10_000.0, open_positions=2),
    )
    tenth = RiskEngine(config.symbol, risk_config).evaluate(
        signal,
        snapshot,
        AccountState(balance=10_000.0, equity=10_000.0, open_positions=9, open_lot_size=0.45),
    )

    assert second.allowed
    assert third.allowed
    assert tenth.allowed
    assert second.risk_amount <= 400.0
    assert third.risk_amount <= 400.0
    assert tenth.risk_amount <= 400.0
    assert any("position risk slot #2: 4.00% cap" in control for control in second.controls)
    assert any("position risk slot #3: 4.00% cap" in control for control in third.controls)
    assert any("position risk slot #10: 4.00% cap" in control for control in tenth.controls)


def test_risk_engine_blocks_when_total_open_lot_is_full() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0, open_positions=9, open_lot_size=0.5)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "max total open lot reached" in risk.reason


def test_high_signal_risk_does_not_reduce_five_percent_slot_budget() -> None:
    config = AppConfig()
    risk_config = replace(config.risk, max_lot_size=100.0)
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-80.0,
        confidence=80,
        risk_level=RiskLevel.HIGH,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, risk_config).evaluate(
        signal,
        snapshot,
        AccountState(balance=1_000.0, equity=1_000.0, open_positions=2),
    )

    assert risk.allowed
    assert risk.risk_amount > 15.0
    assert any("signal risk HIGH: risk x1.00" in control for control in risk.controls)


def test_risk_engine_blocks_unprotected_position() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    account = AccountState(
        balance=10_000.0,
        equity=10_000.0,
        positions_without_sl_tp=1,
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "without SL/TP" in risk.reason


def test_risk_engine_allows_pyramiding_when_only_existing_basket_is_not_profitable() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0, open_positions=1, floating_pnl=-1.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed


def test_risk_engine_blocks_short_pyramid_into_oversold_support() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    technical_sell = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.SELL,
        confidence=80,
        risk_level=RiskLevel.MEDIUM,
        reason="sell near support",
        valid_until=snapshot.tick.time + timedelta(minutes=15),
        metadata={
            "atr_m15": 5.0,
            "rsi_m15": 28.0,
            "support_m15": snapshot.tick.bid - 0.25,
            "resistance_m15": snapshot.tick.bid + 20.0,
        },
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-80.0,
        confidence=80,
        risk_level=RiskLevel.MEDIUM,
        reasons=["test"],
        agent_decisions=[technical_sell],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0, open_positions=1, floating_pnl=10.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "RSI oversold" in risk.reason


def test_risk_engine_caps_lot_size() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=100_000.0, equity=100_000.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    if risk.allowed:
        assert risk.lot_size <= config.risk.max_lot_size
        actual_risk = risk.lot_size * abs(snapshot.tick.ask - risk.stop_loss) * config.symbol.contract_size
        assert abs(risk.risk_amount - round(actual_risk, 2)) <= 0.01


def test_risk_engine_does_not_let_min_lot_override_reduced_risk() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=20.0, equity=20.0)
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=80.0,
        confidence=80,
        risk_level=RiskLevel.EXTREME,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "risk budget too small for 0.01 lot" in risk.reason
