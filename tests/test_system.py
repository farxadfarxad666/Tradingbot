from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from xauusd_system.config import AppConfig, apply_balance_risk_policy, apply_risk_mode, balance_risk_policy_catalog, infer_risk_mode
from xauusd_system.core.aggregator import SignalAggregator
from xauusd_system.core.engine import TradingEngine
from xauusd_system.core.risk import RiskEngine
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.agents.gold_regime import GoldRegimeAgent
from xauusd_system.agents.model_ranked_indicators import ModelRankedIndicatorAgent
from xauusd_system.agents.rectangle_breakout import RectangleBreakoutAgent
from xauusd_system.agents.structure_fibonacci import StructureFibonacciAgent
from xauusd_system.agents.correlation_veto import CorrelationVetoAgent
from xauusd_system.agents.volatility_regime import VolatilityRegimeAgent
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
    # Advisory agents wired in: previously tested but disconnected from live engine.
    assert any(item.agent == "correlation_veto" for item in result.signal.agent_decisions)
    assert any(item.agent == "volatility_regime" for item in result.signal.agent_decisions)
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


def test_risk_modes_apply_three_profiles_with_berserk_default() -> None:
    """Risk modes are safe/normal/berserk; only berserk matches code defaults."""
    safe = apply_risk_mode(AppConfig(), "safe")
    normal = apply_risk_mode(AppConfig(), "normal")
    berserk = apply_risk_mode(AppConfig(), "berserk")

    assert infer_risk_mode(AppConfig().risk) == "berserk"
    assert infer_risk_mode(safe.risk) == "safe"
    assert safe.risk.risk_per_trade_pct == 0.5
    assert safe.risk.max_open_positions == 1
    assert safe.risk.min_signal_score == 95.0
    assert infer_risk_mode(normal.risk) == "normal"
    assert normal.risk.risk_per_trade_pct == 1.0
    assert normal.risk.max_open_positions == 3
    assert normal.risk.min_signal_score == 90.0
    assert infer_risk_mode(berserk.risk) == "berserk"
    assert berserk.risk.risk_per_trade_pct == 2.0
    assert berserk.risk.position_risk_budget_pcts == (2.0, 2.0, 1.5, 1.0, 1.0)
    assert berserk.risk.max_total_open_risk_pct == 10.0
    assert berserk.risk.max_total_open_lot_size == 0.05
    assert berserk.risk.max_daily_loss_pct == 8.0
    assert berserk.risk.max_trades_per_day == 0
    assert berserk.risk.max_trades_per_month == 0
    assert berserk.risk.min_signal_score == 90.0
    assert berserk.risk.block_high_impact_news is True
    assert berserk.risk.session_gate_enabled is True
    assert berserk.risk.session_blocked_sell_hours_utc == (18, 21)

    import pytest as _pytest
    with _pytest.raises(ValueError):
        apply_risk_mode(AppConfig(), "aggressive")  # renamed to berserk


def test_balance_risk_policies_scale_lot_capacity_by_account_size() -> None:
    catalog = balance_risk_policy_catalog()

    assert {item["balance"] for item in catalog} == {200, 1000, 100000, 200000}

    micro = apply_balance_risk_policy(AppConfig(), 200, "safe").risk
    funded = apply_balance_risk_policy(AppConfig(), 200000, "berserk").risk

    assert micro.micro_balance_mode is True
    assert micro.max_lot_size == 0.01
    assert micro.max_total_open_lot_size == 0.01
    assert micro.max_open_positions == 1
    assert micro.max_trades_per_day == 0
    assert micro.max_trades_per_month == 0

    assert funded.micro_balance_mode is False
    assert funded.max_lot_size == 1.0
    assert funded.max_total_open_lot_size == 3.0
    assert funded.max_open_positions == 8
    assert funded.risk_per_trade_pct == 2.0
    assert funded.max_daily_loss_pct == 8.0
    assert funded.max_trades_per_day == 0
    assert funded.max_trades_per_month == 0


def test_gold_regime_agent_classifies_clean_bull_trend() -> None:
    snapshot = MockMarketData().snapshot()

    decision = GoldRegimeAgent().analyze(snapshot)

    assert decision.agent == "gold_regime"
    assert decision.bias == Bias.BUY
    assert decision.confidence >= 60
    assert decision.metadata["regime"].startswith("gold_bull_trend")
    assert decision.metadata["regime_strength_score"] >= 70
    # First call: no previous regime → degradation cannot be true.
    assert decision.metadata["regime_degraded_from_previous"] is False
    assert decision.metadata["previous_regime"] is None


def test_gold_regime_agent_flags_degradation_when_strength_drops(monkeypatch) -> None:
    """Previous regime strength 100, current 70 → 30-point drop ≥ threshold."""
    import xauusd_system.agents.gold_regime as gr_module
    agent = GoldRegimeAgent()
    agent._previous_regime = "gold_bull_trend_strong"
    agent._previous_strength = 100

    # Force the regime classifier to return a softer trend this tick.
    monkeypatch.setattr(gr_module, "_gold_regime", lambda **kw: "gold_bull_trend_soft")
    decision = agent.analyze(MockMarketData().snapshot())

    assert decision.metadata["regime_degraded_from_previous"] is True
    assert decision.metadata["previous_regime"] == "gold_bull_trend_strong"
    assert decision.metadata["previous_regime_strength"] == 100
    assert decision.metadata["regime_strength_score"] == 70


def test_gold_regime_agent_does_not_flag_minor_strength_changes(monkeypatch) -> None:
    """Drop within the 20-point threshold must not trigger degradation."""
    import xauusd_system.agents.gold_regime as gr_module
    agent = GoldRegimeAgent()
    # Previous bull_trend_soft (70). Force current to bull_mixed_reclaim_strong (55).
    # 70 -> 55 = 15-point drop, below the 20 threshold.
    agent._previous_regime = "gold_bull_trend_soft"
    agent._previous_strength = 70

    monkeypatch.setattr(gr_module, "_gold_regime", lambda **kw: "gold_mixed_reclaim_strong")
    decision = agent.analyze(MockMarketData().snapshot())

    assert decision.metadata["regime_degraded_from_previous"] is False
    assert decision.metadata["regime_strength_score"] == 55


def test_volatility_regime_agent_is_advisory_only() -> None:
    snapshot = MockMarketData().snapshot()

    decision = VolatilityRegimeAgent().analyze(snapshot)

    assert decision.agent == "volatility_regime"
    assert decision.bias == Bias.NEUTRAL
    assert decision.confidence == 0
    assert decision.metadata["advisory_only"] is True
    assert decision.metadata["regime"] in {"low_vol", "normal_vol", "elevated_vol", "extreme_vol"}


def test_correlation_veto_agent_reads_usd_pressure() -> None:
    snapshot = MockMarketData().snapshot()
    strong_usd = replace(
        snapshot,
        macro=replace(snapshot.macro, dxy_trend=0.8, real_yield_trend=0.2),
    )
    weak_usd = replace(
        snapshot,
        macro=replace(snapshot.macro, dxy_trend=-0.8, real_yield_trend=-0.2),
    )

    sell_bias = CorrelationVetoAgent().analyze(strong_usd)
    buy_bias = CorrelationVetoAgent().analyze(weak_usd)

    assert sell_bias.agent == "correlation_veto"
    assert sell_bias.bias == Bias.SELL
    assert sell_bias.metadata["advisory_only"] is True
    assert buy_bias.bias == Bias.BUY


def test_structure_fibonacci_agent_adds_advisory_context() -> None:
    snapshot = MockMarketData().snapshot()

    decision = StructureFibonacciAgent().analyze(snapshot)

    assert decision.agent == "structure_fibonacci"
    assert decision.metadata["advisory_only"] is True
    assert "fibonacci" in decision.metadata
    assert "elliott" in decision.metadata


def test_model_ranked_indicator_confirms_buy_with_three_or_more() -> None:
    """Multi-confirmation v2: BUY emitted only with 3+ of 4 indicator-discovery conditions."""
    snapshot = MockMarketData().snapshot()
    # Force breakout: rewrite last M15 candle so close > previous 24-bar high
    # and previous bar's close did not breach (so it's a fresh transition).
    prev_24_high = max(c.high for c in snapshot.candles_m15[-26:-2])
    breakout_close = prev_24_high + 0.50
    last_candle = snapshot.candles_m15[-1]
    new_last = replace(last_candle, close=breakout_close, high=breakout_close + 0.10)
    new_m15 = snapshot.candles_m15[:-1] + [new_last]
    breakout_snapshot = replace(snapshot, candles_m15=new_m15)

    decision = ModelRankedIndicatorAgent().analyze(breakout_snapshot)

    assert decision.agent == "model_ranked_indicator"
    assert decision.bias == Bias.BUY
    assert decision.confidence in {50, 70}
    assert decision.metadata["variant"] == "multi_confirmation_v2"
    assert decision.metadata["cond_breakout_now"] is True
    assert decision.metadata["confirmations"] >= 3


def test_model_ranked_indicator_never_emits_sell() -> None:
    """SELL is permanently disabled (indicator_discovery: all SELL variants score=0).

    Agent only emits BUY (3+ confirmations) or NEUTRAL — never SELL, regardless
    of breakdown setups or bearish conditions.
    """
    snapshot = MockMarketData().snapshot()
    prev_24_low = min(c.low for c in snapshot.candles_m15[-26:-2])
    breakdown_close = prev_24_low - 0.50
    last_candle = snapshot.candles_m15[-1]
    new_last = replace(last_candle, close=breakdown_close, low=breakdown_close - 0.10)
    new_m15 = snapshot.candles_m15[:-1] + [new_last]
    breakdown_snapshot = replace(snapshot, candles_m15=new_m15)

    decision = ModelRankedIndicatorAgent().analyze(breakdown_snapshot)

    assert decision.bias != Bias.SELL
    assert decision.metadata["variant"] == "multi_confirmation_v2"
    assert "indicator_discovery" in decision.metadata["sell_disabled_reason"]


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
        score=95.0,
        confidence=95,
        risk_level=RiskLevel.EXTREME,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert risk.action == TradeAction.BUY
    assert any("extreme political risk" in control for control in risk.controls)
    assert risk.lot_size <= config.risk.max_lot_size


def test_risk_engine_max_single_loss_usd_shrinks_lot_to_fit() -> None:
    """Hard $ cap caps single-position loss even when % caps would allow more.

    With $200k equity and 3% slot risk on default settings, the engine
    would otherwise size the position up to `max_lot_size` (≥0.5 here).
    A small cap forces the shrink path.
    """
    config = AppConfig()
    config = replace(
        config,
        risk=replace(
            config.risk,
            risk_per_trade_pct=3.0,
            position_risk_budget_pcts=(3.0, 3.0, 3.0, 3.0, 3.0),
            max_total_open_risk_pct=10.0,
            max_total_open_lot_size=3.0,
            max_lot_size=1.0,
            max_single_loss_usd=50.0,
        ),
    )
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )
    account = AccountState(balance=200_000.0, equity=200_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed, f"trade should be allowed after cap shrinks lot: {risk.reason}"
    stop_distance = abs((risk.stop_loss or 0) - snapshot.tick.bid) if risk.stop_loss else 0.0
    planned_loss = risk.lot_size * stop_distance * config.symbol.contract_size
    assert planned_loss <= 50.0 + 0.5, f"planned loss {planned_loss} exceeds cap 50"
    assert any("max single loss cap" in control for control in risk.controls), \
        f"cap should appear in controls: {risk.controls}"


def test_risk_engine_max_single_loss_usd_rejects_when_floor_lot_exceeds_cap() -> None:
    """If even 0.01 lot at the planned stop exceeds the $ cap, reject the trade."""
    config = AppConfig()
    config = replace(
        config,
        risk=replace(
            config.risk,
            risk_per_trade_pct=3.0,
            max_single_loss_usd=0.5,  # cap so tight even 0.01 lot can't fit
        ),
    )
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )
    account = AccountState(balance=200_000.0, equity=200_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed, "trade should be rejected when 0.01 lot exceeds cap"
    assert "max single loss cap rejects 0.01 lot" in (risk.reason or "")


def test_risk_engine_direction_ensemble_blocks_when_only_technical_agrees() -> None:
    """SPOF protection: technical alone shouldn't drive a trade.

    Signal action is SELL with score -95. Only `technical` agent emits SELL.
    gold_regime, structure_fibonacci, ai_technical all NEUTRAL or disagree.
    With min_direction_agreement=2, this must be rejected.
    """
    config = AppConfig()
    config = replace(config, risk=replace(config.risk, min_direction_agreement=2))
    snapshot = MockMarketData().snapshot()
    valid_until = snapshot.tick.time + timedelta(minutes=15)
    decisions = [
        AgentDecision(agent="technical", symbol=snapshot.symbol, bias=Bias.SELL, confidence=85,
                      risk_level=RiskLevel.LOW, reason="bearish technical", valid_until=valid_until),
        AgentDecision(agent="gold_regime", symbol=snapshot.symbol, bias=Bias.NEUTRAL, confidence=0,
                      risk_level=RiskLevel.LOW, reason="mixed", valid_until=valid_until),
        AgentDecision(agent="structure_fibonacci", symbol=snapshot.symbol, bias=Bias.NEUTRAL, confidence=0,
                      risk_level=RiskLevel.LOW, reason="no level", valid_until=valid_until),
        AgentDecision(agent="ai_technical", symbol=snapshot.symbol, bias=Bias.NEUTRAL, confidence=20,
                      risk_level=RiskLevel.LOW, reason="weak", valid_until=valid_until,
                      metadata={"provider": "openai"}),
    ]
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["technical solo"],
        agent_decisions=decisions,
    )
    account = AccountState(balance=200_000.0, equity=200_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "direction ensemble veto" in (risk.reason or "")
    assert "1/2" in (risk.reason or "")


def test_risk_engine_direction_ensemble_allows_when_quorum_agrees() -> None:
    """Two direction-emitters agreeing = trade allowed by ensemble gate."""
    config = AppConfig()
    config = replace(config, risk=replace(config.risk, min_direction_agreement=2))
    snapshot = MockMarketData().snapshot()
    valid_until = snapshot.tick.time + timedelta(minutes=15)
    decisions = [
        AgentDecision(agent="technical", symbol=snapshot.symbol, bias=Bias.SELL, confidence=85,
                      risk_level=RiskLevel.LOW, reason="bearish tech", valid_until=valid_until),
        AgentDecision(agent="gold_regime", symbol=snapshot.symbol, bias=Bias.SELL, confidence=70,
                      risk_level=RiskLevel.LOW, reason="bear regime", valid_until=valid_until),
        AgentDecision(agent="structure_fibonacci", symbol=snapshot.symbol, bias=Bias.NEUTRAL, confidence=0,
                      risk_level=RiskLevel.LOW, reason="no level", valid_until=valid_until),
    ]
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-92.0,
        confidence=92,
        risk_level=RiskLevel.LOW,
        reasons=["confluence"],
        agent_decisions=decisions,
    )
    account = AccountState(balance=200_000.0, equity=200_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    # Direction ensemble gate must NOT reject; downstream gates may or may not allow.
    assert "direction ensemble veto" not in (risk.reason or "")


def test_risk_engine_consecutive_loss_breaker_blocks_at_threshold() -> None:
    """3 consecutive losers today + threshold=3 → block new entries."""
    config = AppConfig()
    config = replace(config, risk=replace(config.risk, max_consecutive_losses_per_day=3))
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=200_000, equity=200_000, consecutive_losses_today=3)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert not risk.allowed
    assert "consecutive-loss circuit breaker" in (risk.reason or "")


def test_risk_engine_consecutive_loss_breaker_reduces_lot_at_threshold_minus_one() -> None:
    """At streak = N-1 the trade goes through but with reduced lot."""
    config = AppConfig()
    config = replace(
        config,
        risk=replace(
            config.risk,
            max_consecutive_losses_per_day=3,
            consecutive_loss_lot_reduction=0.25,
            block_high_impact_news=False,
        ),
    )
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=200_000, equity=200_000, consecutive_losses_today=2)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    if risk.allowed:
        assert any("consecutive-loss lot reduction" in c for c in risk.controls)


def test_risk_engine_consecutive_loss_breaker_disabled_by_default() -> None:
    """max_consecutive_losses_per_day=0 disables the gate entirely."""
    config = AppConfig()
    assert config.risk.max_consecutive_losses_per_day == 0
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000, consecutive_losses_today=10)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert "consecutive-loss circuit breaker" not in (risk.reason or "")


def test_mean_reversion_agent_neutral_in_trend_regime() -> None:
    """Outside range regime (ADX too high) → NEUTRAL."""
    from xauusd_system.agents.mean_reversion import MeanReversionAgent
    snapshot = MockMarketData().snapshot()  # mock has strong trend / high ADX
    agent = MeanReversionAgent(adx_max=10.0)  # force regime mismatch
    decision = agent.analyze(snapshot)
    assert decision.bias == Bias.NEUTRAL
    assert decision.confidence == 0
    assert "regime not range" in (decision.reason or "")
    assert decision.metadata.get("in_range_regime") is False


def test_mean_reversion_agent_emits_metadata_in_range_regime() -> None:
    """Range regime (adx_max=99) → agent activates and surfaces metadata."""
    from xauusd_system.agents.mean_reversion import MeanReversionAgent
    snapshot = MockMarketData().snapshot()
    # Force range-regime gate to pass by setting adx_max very high.
    agent = MeanReversionAgent(adx_max=999.0, atr_ratio_min=0.0, atr_ratio_max=999.0)
    decision = agent.analyze(snapshot)
    assert decision.metadata.get("in_range_regime") is True
    assert "vwap" in decision.metadata
    assert "z_score" in decision.metadata


def test_mean_reversion_agent_in_engine_base_agents() -> None:
    """Engine has MeanReversionAgent registered + zero weight by default."""
    from xauusd_system.agents.mean_reversion import MeanReversionAgent
    config = AppConfig()
    engine = TradingEngine(config)
    assert any(isinstance(a, MeanReversionAgent) for a in engine.base_agents)
    assert config.weights.mean_reversion == 0.0


def test_mtf_d1_filter_blocks_buy_below_d1_ema() -> None:
    """BUY rejected when D1 close < D1 EMA(period)."""
    from xauusd_system.models import Candle
    config = AppConfig()
    config = replace(config, risk=replace(config.risk, enable_mtf_d1_trend_filter=True, mtf_d1_ema_period=20))
    snapshot = MockMarketData().snapshot()
    # Build D1 candles where the last close is far below EMA(20).
    base_ts = snapshot.tick.time
    d1 = [
        Candle(time=base_ts + timedelta(days=-i), open=4000+i*5, high=4000+i*5,
               low=4000+i*5, close=4000+i*5, tick_volume=1000)
        for i in range(25, 0, -1)
    ]
    # Final D1 close is 3500 — clearly below the ~4100 EMA.
    d1.append(Candle(time=base_ts, open=3500, high=3500, low=3500, close=3500, tick_volume=1000))
    snapshot = replace(snapshot, candles_d1=d1)
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.BUY, score=95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert not risk.allowed
    assert "MTF D1 filter: BUY blocked" in (risk.reason or "")


def test_mtf_d1_filter_disabled_by_default() -> None:
    """enable_mtf_d1_trend_filter=False (default) — no D1 block."""
    config = AppConfig()
    assert config.risk.enable_mtf_d1_trend_filter is False
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.BUY, score=95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert "MTF D1 filter" not in (risk.reason or "")


def test_mtf_d1_filter_rejects_when_data_missing_by_default() -> None:
    """When the gate is enabled but D1 data is unavailable, the new default
    (require_d1_candles_for_mtf_filter=True) rejects the trade with an
    explicit reason — so a degraded data source cannot invisibly disable a
    configured safety filter."""
    config = AppConfig()
    config = replace(config, risk=replace(config.risk, enable_mtf_d1_trend_filter=True, mtf_d1_ema_period=200))
    assert config.risk.require_d1_candles_for_mtf_filter is True
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.BUY, score=95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert not risk.allowed
    assert "MTF D1 filter required" in (risk.reason or "")
    assert "data source likely degraded" in (risk.reason or "")
    assert "mtf_d1_filter_insufficient_data" in (risk.controls or [])


def test_mtf_d1_filter_silent_skip_when_require_d1_disabled() -> None:
    """Setting require_d1_candles_for_mtf_filter=False reproduces the
    legacy silent-skip behaviour for operators who explicitly want best-effort
    filtering."""
    config = AppConfig()
    config = replace(
        config,
        risk=replace(
            config.risk,
            enable_mtf_d1_trend_filter=True,
            mtf_d1_ema_period=200,
            require_d1_candles_for_mtf_filter=False,
        ),
    )
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.BUY, score=95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert "MTF D1 filter" not in (risk.reason or "")


def test_mtf_d1_filter_passes_buy_when_d1_close_above_ema() -> None:
    """Positive-path test for the BUY branch."""
    from xauusd_system.models import Candle
    config = AppConfig()
    config = replace(config, risk=replace(config.risk, enable_mtf_d1_trend_filter=True, mtf_d1_ema_period=20))
    snapshot = MockMarketData().snapshot()
    base_ts = snapshot.tick.time
    # Build a flat baseline at 4000, then push the final close clearly above.
    d1 = [
        Candle(time=base_ts + timedelta(days=-i), open=4000.0, high=4000.0,
               low=4000.0, close=4000.0, tick_volume=1000)
        for i in range(25, 0, -1)
    ]
    d1.append(Candle(time=base_ts, open=4500.0, high=4500.0, low=4500.0, close=4500.0, tick_volume=1000))
    snapshot = replace(snapshot, candles_d1=d1)
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.BUY, score=95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    # BUY must NOT be blocked by the D1 filter here. It may be rejected for
    # other reasons (missing technical stop etc.), but never for the D1 reason.
    assert "MTF D1 filter" not in (risk.reason or "")


def test_mtf_d1_filter_blocks_sell_above_d1_ema() -> None:
    """Symmetric to the existing BUY-block test: SELL is rejected when the
    D1 close is above D1 EMA."""
    from xauusd_system.models import Candle
    config = AppConfig()
    config = replace(config, risk=replace(config.risk, enable_mtf_d1_trend_filter=True, mtf_d1_ema_period=20))
    snapshot = MockMarketData().snapshot()
    base_ts = snapshot.tick.time
    d1 = [
        Candle(time=base_ts + timedelta(days=-i), open=4000.0, high=4000.0,
               low=4000.0, close=4000.0, tick_volume=1000)
        for i in range(25, 0, -1)
    ]
    d1.append(Candle(time=base_ts, open=4500.0, high=4500.0, low=4500.0, close=4500.0, tick_volume=1000))
    snapshot = replace(snapshot, candles_d1=d1)
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert not risk.allowed
    assert "MTF D1 filter: SELL blocked" in (risk.reason or "")
    assert "mtf_d1_filter_block_sell" in (risk.controls or [])


def test_mtf_d1_filter_passes_sell_when_d1_close_below_ema() -> None:
    """Positive-path test for the SELL branch."""
    from xauusd_system.models import Candle
    config = AppConfig()
    config = replace(config, risk=replace(config.risk, enable_mtf_d1_trend_filter=True, mtf_d1_ema_period=20))
    snapshot = MockMarketData().snapshot()
    base_ts = snapshot.tick.time
    d1 = [
        Candle(time=base_ts + timedelta(days=-i), open=4000.0, high=4000.0,
               low=4000.0, close=4000.0, tick_volume=1000)
        for i in range(25, 0, -1)
    ]
    d1.append(Candle(time=base_ts, open=3500.0, high=3500.0, low=3500.0, close=3500.0, tick_volume=1000))
    snapshot = replace(snapshot, candles_d1=d1)
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert "MTF D1 filter" not in (risk.reason or "")


def test_execution_guard_baseline_uses_median(monkeypatch, tmp_path) -> None:
    """Rolling baseline = median of recent decision spreads in journal."""
    import sqlite3
    from xauusd_system.core import execution_guard

    db = tmp_path / "trades.sqlite3"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE decisions (id INTEGER PRIMARY KEY, spread REAL)")
    spreads = [0.4, 0.5, 0.5, 0.6, 0.5, 2.5]  # 2.5 is the shock; median = 0.5
    conn.executemany("INSERT INTO decisions(spread) VALUES (?)", [(s,) for s in spreads])
    conn.commit()
    conn.close()

    baseline = execution_guard.rolling_spread_baseline(lookback=10, journal_path=db)
    assert baseline == 0.5


def test_execution_guard_records_and_reads_shock(tmp_path) -> None:
    from datetime import datetime, timezone
    from xauusd_system.core.execution_guard import ShockRecord, load_recent_shock, record_shock

    p = tmp_path / "shock.json"
    rec = ShockRecord(
        occurred_at=datetime(2026, 5, 20, 10, 0, tzinfo=timezone.utc),
        baseline_spread=0.5, observed_spread=1.5, multiplier=3.0,
    )
    record_shock(rec, p)
    loaded = load_recent_shock(p)
    assert loaded is not None
    assert loaded.observed_spread == 1.5
    assert loaded.multiplier == 3.0


def test_execution_guard_cooldown_window() -> None:
    from datetime import datetime, timezone, timedelta
    from xauusd_system.core.execution_guard import ShockRecord, is_in_cooldown

    now = datetime(2026, 5, 20, 12, 0, tzinfo=timezone.utc)
    fresh = ShockRecord(occurred_at=now - timedelta(seconds=60),
                        baseline_spread=0.5, observed_spread=1.5, multiplier=3.0)
    old = ShockRecord(occurred_at=now - timedelta(seconds=1000),
                      baseline_spread=0.5, observed_spread=1.5, multiplier=3.0)
    in_cd, remaining = is_in_cooldown(fresh, cooldown_seconds=900, now=now)
    assert in_cd is True
    assert remaining > 0
    in_cd2, _ = is_in_cooldown(old, cooldown_seconds=900, now=now)
    assert in_cd2 is False
    in_cd3, _ = is_in_cooldown(None, cooldown_seconds=900)
    assert in_cd3 is False


def test_risk_engine_news_blackout_window_blocks_entry_around_release() -> None:
    """Hard ±N-minute blackout around USD HIGH-impact release blocks entries.

    Independent of the boolean MacroState flags (which can lag).
    """
    from datetime import datetime, timezone
    from xauusd_system.core.news_window import NewsWindow, NewsEvent

    snapshot = MockMarketData().snapshot()
    tick_time = snapshot.tick.time
    if tick_time.tzinfo is None:
        tick_time = tick_time.replace(tzinfo=timezone.utc)
    nfp_time = tick_time + timedelta(minutes=10)  # release in 10 min
    fake_window = NewsWindow(events=[
        NewsEvent(time=nfp_time, currency="USD", impact="HIGH", event="NFP / Employment Situation")
    ])

    config = AppConfig()
    config = replace(
        config,
        risk=replace(
            config.risk,
            news_blackout_minutes=30,
            block_high_impact_news=True,
        ),
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["test"], agent_decisions=[],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)
    engine = RiskEngine(config.symbol, config.risk, news_window=fake_window)
    risk = engine.evaluate(signal, snapshot, account)

    assert not risk.allowed, f"news blackout must reject: {risk.reason}"
    assert "news blackout" in (risk.reason or "")
    assert "NFP" in (risk.reason or "")


def test_risk_engine_news_blackout_disabled_when_zero_minutes() -> None:
    """news_blackout_minutes=0 disables the gate entirely."""
    from datetime import timezone
    from xauusd_system.core.news_window import NewsWindow, NewsEvent

    snapshot = MockMarketData().snapshot()
    nfp_time = snapshot.tick.time + timedelta(minutes=1)
    if nfp_time.tzinfo is None:
        nfp_time = nfp_time.replace(tzinfo=timezone.utc)
    fake_window = NewsWindow(events=[
        NewsEvent(time=nfp_time, currency="USD", impact="HIGH", event="CPI")
    ])

    config = AppConfig()
    config = replace(config, risk=replace(config.risk, news_blackout_minutes=0))
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["test"], agent_decisions=[],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)
    engine = RiskEngine(config.symbol, config.risk, news_window=fake_window)
    risk = engine.evaluate(signal, snapshot, account)

    assert "news blackout" not in (risk.reason or "")


def test_risk_engine_outside_preferred_session_demands_higher_score() -> None:
    """Score 80 ok inside preferred hours; outside requires base+penalty."""
    from datetime import datetime, timezone

    config = AppConfig()
    # Snapshot tick is at hour ~09 UTC → inside preferred window 8-10.
    # Force a fixed hour outside the window via metadata.tick.time replacement.
    config = replace(
        config,
        risk=replace(
            config.risk,
            min_signal_score=70.0,
            preferred_session_hours_utc=(8, 9, 10, 14, 15, 16),
            outside_preferred_score_penalty=20.0,
            block_high_impact_news=False,
            news_blackout_minutes=0,
        ),
    )
    snapshot = MockMarketData().snapshot()
    # Mutate tick to hour 03 UTC (Asia chop, outside preferred).
    from xauusd_system.models import Tick
    new_tick = Tick(
        time=datetime(2026, 5, 20, 3, 30, tzinfo=timezone.utc),
        bid=snapshot.tick.bid,
        ask=snapshot.tick.ask,
    )
    snapshot = replace(snapshot, tick=new_tick)
    # Score 80 clears base 70 but NOT base+penalty (90)
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-80.0, confidence=80,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert not risk.allowed
    assert "outside-preferred-session" in (risk.reason or "")


def test_risk_engine_inside_preferred_session_uses_base_threshold() -> None:
    """Inside preferred window the base min_signal_score applies."""
    from datetime import datetime, timezone

    config = AppConfig()
    config = replace(
        config,
        risk=replace(
            config.risk,
            min_signal_score=70.0,
            preferred_session_hours_utc=(8, 9, 10, 14, 15, 16),
            outside_preferred_score_penalty=20.0,
            block_high_impact_news=False,
            news_blackout_minutes=0,
        ),
    )
    snapshot = MockMarketData().snapshot()
    from xauusd_system.models import Tick
    new_tick = Tick(
        time=datetime(2026, 5, 20, 9, 30, tzinfo=timezone.utc),  # inside 8-10
        bid=snapshot.tick.bid,
        ask=snapshot.tick.ask,
    )
    snapshot = replace(snapshot, tick=new_tick)
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-80.0, confidence=80,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    # No outside-preferred-session block. Trade may be rejected by other
    # gates but the reason must not mention preferred-session.
    assert "outside-preferred-session" not in (risk.reason or "")


def test_risk_engine_preferred_session_disabled_when_empty_tuple() -> None:
    """preferred_session_hours_utc=() disables the gate entirely."""
    from datetime import datetime, timezone

    config = AppConfig()
    config = replace(
        config,
        risk=replace(
            config.risk,
            preferred_session_hours_utc=(),
            block_high_impact_news=False,
        ),
    )
    snapshot = MockMarketData().snapshot()
    from xauusd_system.models import Tick
    snapshot = replace(snapshot, tick=Tick(
        time=datetime(2026, 5, 20, 3, 30, tzinfo=timezone.utc),  # would be outside any preferred set
        bid=snapshot.tick.bid, ask=snapshot.tick.ask,
    ))
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["t"], agent_decisions=[],
    )
    account = AccountState(balance=10_000, equity=10_000)
    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    assert "outside-preferred-session" not in (risk.reason or "")


def test_risk_engine_news_blackout_allows_when_far_from_event() -> None:
    """Outside ±N minutes the gate is silent."""
    from datetime import timezone
    from xauusd_system.core.news_window import NewsWindow, NewsEvent

    snapshot = MockMarketData().snapshot()
    far_event = snapshot.tick.time + timedelta(hours=6)
    if far_event.tzinfo is None:
        far_event = far_event.replace(tzinfo=timezone.utc)
    fake_window = NewsWindow(events=[
        NewsEvent(time=far_event, currency="USD", impact="HIGH", event="FOMC")
    ])

    config = AppConfig()
    config = replace(config, risk=replace(config.risk, news_blackout_minutes=30))
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["test"], agent_decisions=[],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)
    engine = RiskEngine(config.symbol, config.risk, news_window=fake_window)
    risk = engine.evaluate(signal, snapshot, account)

    assert "news blackout" not in (risk.reason or "")


def test_risk_engine_regime_adaptive_tp_scales_down_in_mixed_regime() -> None:
    """gold_regime NEUTRAL or low-confidence → TP multiplier × mixed_factor."""
    config = AppConfig()
    config = replace(
        config,
        risk=replace(
            config.risk,
            tp_multiplier_mixed_regime_factor=0.5,  # large scale-down so it's visible
            take_profit_r_multiple=2.0,
        ),
    )
    snapshot = MockMarketData().snapshot()
    valid_until = snapshot.tick.time + timedelta(minutes=15)
    decisions = [
        # gold_regime NEUTRAL → mixed regime
        AgentDecision(agent="gold_regime", symbol=snapshot.symbol, bias=Bias.NEUTRAL,
                      confidence=0, risk_level=RiskLevel.LOW, reason="mixed", valid_until=valid_until),
        AgentDecision(agent="technical", symbol=snapshot.symbol, bias=Bias.SELL, confidence=80,
                      risk_level=RiskLevel.LOW, reason="bearish", valid_until=valid_until),
    ]
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["x"], agent_decisions=decisions,
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    if risk.allowed:
        assert any("regime-adaptive TP" in c for c in risk.controls), \
            f"mixed regime should add scaling note: {risk.controls}"


def test_risk_engine_regime_adaptive_tp_keeps_full_multiplier_in_clean_trend() -> None:
    """gold_regime BUY/SELL with confidence>=55 → no scaling."""
    config = AppConfig()
    config = replace(
        config,
        risk=replace(
            config.risk,
            tp_multiplier_mixed_regime_factor=0.5,
            take_profit_r_multiple=2.0,
        ),
    )
    snapshot = MockMarketData().snapshot()
    valid_until = snapshot.tick.time + timedelta(minutes=15)
    decisions = [
        # gold_regime SELL with high confidence → clean bear trend
        AgentDecision(agent="gold_regime", symbol=snapshot.symbol, bias=Bias.SELL,
                      confidence=70, risk_level=RiskLevel.LOW, reason="bear trend",
                      valid_until=valid_until),
    ]
    signal = CompositeSignal(
        symbol=snapshot.symbol, action=TradeAction.SELL, score=-95.0, confidence=95,
        risk_level=RiskLevel.LOW, reasons=["x"], agent_decisions=decisions,
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)
    if risk.allowed:
        assert not any("regime-adaptive TP" in c for c in risk.controls), \
            f"clean trend should NOT scale TP: {risk.controls}"


def test_risk_engine_direction_ensemble_disabled_by_default() -> None:
    """min_direction_agreement=0 must not gate anything (back-compat)."""
    config = AppConfig()
    assert config.risk.min_direction_agreement == 0
    snapshot = MockMarketData().snapshot()
    valid_until = snapshot.tick.time + timedelta(minutes=15)
    decisions = [
        AgentDecision(agent="technical", symbol=snapshot.symbol, bias=Bias.SELL, confidence=85,
                      risk_level=RiskLevel.LOW, reason="solo", valid_until=valid_until),
    ]
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["solo"],
        agent_decisions=decisions,
    )
    account = AccountState(balance=200_000.0, equity=200_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert "direction ensemble veto" not in (risk.reason or "")


def test_risk_engine_blocks_when_daily_losing_positions_limit_reached() -> None:
    """Circuit breaker: once N losing positions close today, reject new trades."""
    config = AppConfig()
    config = replace(
        config,
        risk=replace(config.risk, max_losing_positions_per_day=3),
    )
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )
    account = AccountState(
        balance=200_000.0,
        equity=200_000.0,
        losing_positions_today=3,
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "daily losing positions limit reached" in (risk.reason or "")
    assert "3/3" in (risk.reason or "")


def test_risk_engine_allows_when_below_daily_losing_positions_limit() -> None:
    """Two losers today, cap is 3 — trade should still be allowed."""
    config = AppConfig()
    config = replace(
        config,
        risk=replace(config.risk, max_losing_positions_per_day=3),
    )
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )
    account = AccountState(
        balance=200_000.0,
        equity=200_000.0,
        losing_positions_today=2,
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    # Should not be blocked by the daily-loser gate (other gates may still allow).
    assert "daily losing positions limit reached" not in (risk.reason or "")


def test_risk_engine_daily_losing_positions_disabled_by_default() -> None:
    """When max_losing_positions_per_day=0, the gate is off even with many losers."""
    config = AppConfig()
    assert config.risk.max_losing_positions_per_day == 0
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )
    account = AccountState(
        balance=200_000.0,
        equity=200_000.0,
        losing_positions_today=10,
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert "daily losing positions limit reached" not in (risk.reason or "")


def test_risk_engine_max_single_loss_usd_disabled_by_default() -> None:
    """When max_single_loss_usd=0, no cap is applied (back-compat)."""
    config = AppConfig()
    assert config.risk.max_single_loss_usd == 0.0
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    # If the trade gets allowed, no max-single-loss control should appear.
    if risk.allowed:
        assert not any("max single loss cap" in c for c in risk.controls)


def test_risk_engine_tp_sanity_cap_prevents_negative_take_profit() -> None:
    """Defense против bogus technical structure metadata producing negative TP.

    Reproduces journal id 14210 bug: SELL signal где bogus resistance_m15 в technical
    metadata дала stop_distance = 7146, fallback TP = price - 7146*1.8 = negative price.

    После sanity cap (technical_stop clamped на max(5×ATR, 3% of price)) negative TP
    не должен появиться; если slip downstream — second cap forces safe R-multiple TP.
    """
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    tick = Tick(time=snapshot.tick.time, bid=4540.00, ask=4540.55)
    snapshot_with_tick = replace(snapshot, tick=tick)

    bogus_technical = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.SELL,
        confidence=80,
        risk_level=RiskLevel.MEDIUM,
        reason="bear setup with bogus resistance",
        valid_until=tick.time + timedelta(minutes=15),
        metadata={
            "adx_h1": 40.0,
            "rsi_m15": 50.0,
            "atr_m15": 10.0,
            # absurd resistance value — way above any sane gold price → creates huge stop
            "resistance_m15": 11500.0,
            "support_m15": 4400.0,
        },
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-90.0,
        confidence=90,
        risk_level=RiskLevel.MEDIUM,
        reasons=["test bogus resistance"],
        agent_decisions=[bogus_technical],
    )
    account = AccountState(balance=200_000.0, equity=200_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot_with_tick, account)

    # Если allowed — TP должен быть positive sane number, никаких -8324
    if risk.allowed and risk.take_profit is not None:
        assert risk.take_profit > 0, f"TP must be positive, got {risk.take_profit}"
        assert abs(risk.take_profit - tick.bid) < tick.bid * 0.5, \
            f"TP should be within 50% of entry, got {risk.take_profit}"


def test_risk_engine_technical_sl_clamped_when_structure_too_far() -> None:
    """SL sanity clamp: when technical structure metadata claims a stop
    distance > max(5×ATR, 3%×price), the engine discards the technical
    stop and falls back to ATR. Without this, the journal id 14210 bug
    repeats: bogus support_m15 / resistance_m15 produces ridiculous lots
    or negative TPs downstream."""
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    tick = Tick(time=snapshot.tick.time, bid=4500.00, ask=4500.55)
    snapshot_with_tick = replace(snapshot, tick=tick)

    # ATR=10 → 5×ATR=50, 3%×4500=135. cap = max(50, 135) = 135.
    # Set support 4000 below entry → stop distance ~500, > cap.
    bogus_technical = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.BUY,
        confidence=75,
        risk_level=RiskLevel.MEDIUM,
        reason="BUY with bogus far support",
        valid_until=tick.time + timedelta(minutes=15),
        metadata={
            "adx_h1": 32.0,
            "rsi_m15": 50.0,
            "atr_m15": 10.0,
            "support_m15": 4000.0,
            "resistance_m15": 4700.0,
        },
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.MEDIUM,
        reasons=["bogus support test"],
        agent_decisions=[bogus_technical],
    )
    account = AccountState(balance=200_000.0, equity=200_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot_with_tick, account)

    assert any(
        "technical SL clamped" in control for control in (risk.controls or [])
    ), f"expected technical SL clamp control, got {risk.controls}"
    assert any(
        "falling back to ATR-based" in control for control in (risk.controls or [])
    )


def test_risk_engine_technical_sl_used_when_structure_within_cap() -> None:
    """Positive path: when technical structure is within sanity bounds the
    engine uses it as the stop instead of falling back to ATR."""
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    tick = Tick(time=snapshot.tick.time, bid=4500.00, ask=4500.55)
    snapshot_with_tick = replace(snapshot, tick=tick)

    # ATR=10 → cap = max(50, 135) = 135. Support 4400 (100 below entry) is within cap.
    technical = AgentDecision(
        agent="technical",
        symbol=snapshot.symbol,
        bias=Bias.BUY,
        confidence=75,
        risk_level=RiskLevel.MEDIUM,
        reason="BUY with valid support",
        valid_until=tick.time + timedelta(minutes=15),
        metadata={
            "adx_h1": 32.0,
            "rsi_m15": 50.0,
            "atr_m15": 10.0,
            "support_m15": 4400.0,
            "resistance_m15": 4700.0,
        },
    )
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.MEDIUM,
        reasons=["valid support test"],
        agent_decisions=[technical],
    )
    account = AccountState(balance=200_000.0, equity=200_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot_with_tick, account)

    assert any(
        "technical SL from structure" in control for control in (risk.controls or [])
    ), f"expected technical SL used control, got {risk.controls}"
    # No clamp should fire on this path.
    assert not any("technical SL clamped" in control for control in (risk.controls or []))


def test_risk_engine_tp_sanity_clamp_emits_control_when_fallback_explodes() -> None:
    """Strengthens the existing TP sanity-cap test by asserting the
    `TP sanity-clamped` control message fires when fallback TP would
    exceed ±50% of entry price."""
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    tick = Tick(time=snapshot.tick.time, bid=4500.00, ask=4500.55)
    snapshot_with_tick = replace(snapshot, tick=tick)

    # No technical agent → technical_stop is None → fallback uses
    # atr_stop_distance × R-multiple. Force a huge ATR so the fallback
    # TP overshoots 50% of entry price.
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.MEDIUM,
        reasons=["huge atr test"],
        agent_decisions=[
            AgentDecision(
                agent="technical",
                symbol=snapshot.symbol,
                bias=Bias.BUY,
                confidence=75,
                risk_level=RiskLevel.MEDIUM,
                reason="huge atr, no structure",
                valid_until=tick.time + timedelta(minutes=15),
                # ATR 5000 → atr_stop = 5000 × 1.5 = 7500. Fallback TP = price + 7500×R.
                # That's > 50% of 4500.
                metadata={"atr_m15": 5000.0, "rsi_m15": 50.0, "adx_h1": 30.0},
            )
        ],
    )
    account = AccountState(balance=200_000.0, equity=200_000.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot_with_tick, account)

    # Either the TP got clamped OR the trade was rejected earlier (e.g. lot=0).
    # If allowed, TP must be sane.
    if risk.allowed:
        assert any(
            "TP sanity-clamped" in control for control in (risk.controls or [])
        ), f"expected TP sanity-clamp control, got {risk.controls}"
        assert risk.take_profit is not None and risk.take_profit > 0
        assert abs(risk.take_profit - tick.ask) <= tick.ask * 0.5


def test_risk_engine_micro_balance_caps_stop_distance() -> None:
    """micro_balance_mode + no technical_stop → stop_distance is capped to
    micro_balance_stop_distance so a $200 account can't accidentally take
    a $50 stop from a huge ATR."""
    config = AppConfig()
    risk_config = replace(
        config.risk,
        micro_balance_mode=True,
        micro_balance_stop_distance=3.0,  # $3 cap on gold
        atr_stop_multiplier=1.5,
    )
    snapshot = MockMarketData().snapshot()
    tick = Tick(time=snapshot.tick.time, bid=4500.00, ask=4500.55)
    snapshot_with_tick = replace(snapshot, tick=tick)

    # No technical_stop → falls back to ATR. ATR=50 → atr_stop_distance = 75
    # which exceeds the $3 micro cap.
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.MEDIUM,
        reasons=["micro account test"],
        agent_decisions=[
            AgentDecision(
                agent="technical",
                symbol=snapshot.symbol,
                bias=Bias.BUY,
                confidence=75,
                risk_level=RiskLevel.MEDIUM,
                reason="big atr, no structure",
                valid_until=tick.time + timedelta(minutes=15),
                metadata={"atr_m15": 50.0, "rsi_m15": 50.0, "adx_h1": 30.0},
            )
        ],
    )
    account = AccountState(balance=200.0, equity=200.0)

    risk = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot_with_tick, account)

    assert any(
        "micro balance stop cap" in control for control in (risk.controls or [])
    ), f"expected micro balance stop cap control, got {risk.controls}"


def test_risk_engine_micro_balance_skipped_when_technical_stop_present() -> None:
    """When technical_stop is present (structure-based), micro_balance does
    NOT cap it — the operator-set structure stop wins."""
    config = AppConfig()
    risk_config = replace(
        config.risk,
        micro_balance_mode=True,
        micro_balance_stop_distance=3.0,
    )
    snapshot = MockMarketData().snapshot()
    tick = Tick(time=snapshot.tick.time, bid=4500.00, ask=4500.55)
    snapshot_with_tick = replace(snapshot, tick=tick)

    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.MEDIUM,
        reasons=["structure stop test"],
        agent_decisions=[
            AgentDecision(
                agent="technical",
                symbol=snapshot.symbol,
                bias=Bias.BUY,
                confidence=75,
                risk_level=RiskLevel.MEDIUM,
                reason="valid structure",
                valid_until=tick.time + timedelta(minutes=15),
                metadata={
                    "atr_m15": 10.0,
                    "rsi_m15": 50.0,
                    "adx_h1": 30.0,
                    "support_m15": 4480.0,
                    "resistance_m15": 4600.0,
                },
            )
        ],
    )
    account = AccountState(balance=200.0, equity=200.0)

    risk = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot_with_tick, account)

    # Technical SL is used; micro cap branch only runs when technical_stop is None.
    assert not any(
        "micro balance stop cap" in control for control in (risk.controls or [])
    )


def test_risk_engine_position_slot_budget_overrun_surfaces_control() -> None:
    """When position_risk_budget_pcts has fewer slots than the current
    open_positions count, the engine reuses the last budget. Without an
    explicit control note, that misconfig is invisible — the operator
    wrote 3 budgets, allowed 8 concurrent positions, and slots 4-8
    silently inherit slot 3's risk."""
    config = AppConfig()
    risk_config = replace(
        config.risk,
        position_risk_budget_pcts=(2.0, 1.5, 1.0),  # only 3 slots
        max_open_positions=8,
    )
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.MEDIUM,
        reasons=["slot 5 trade"],
        agent_decisions=[
            AgentDecision(
                agent="technical",
                symbol=snapshot.symbol,
                bias=Bias.BUY,
                confidence=75,
                risk_level=RiskLevel.MEDIUM,
                reason="slot test",
                valid_until=snapshot.tick.time + timedelta(minutes=15),
                metadata={"atr_m15": 10.0, "rsi_m15": 50.0, "adx_h1": 30.0},
            )
        ],
    )
    # account has 4 open positions → asking for slot 5 (index 4), array has 3
    account = AccountState(balance=200_000.0, equity=200_000.0, open_positions=4)

    risk = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot, account)

    assert any(
        "position_slot_risk_budget_overrun" in control for control in (risk.controls or [])
    ), f"expected slot overrun control, got {risk.controls}"
    assert any("slot #5" in control for control in (risk.controls or []))


def test_risk_engine_position_slot_budget_no_overrun_when_within_array() -> None:
    """No overrun control when current slot is within the configured array."""
    config = AppConfig()
    risk_config = replace(
        config.risk,
        position_risk_budget_pcts=(2.0, 1.5, 1.0, 0.75, 0.5),  # 5 slots
        max_open_positions=8,
    )
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.BUY,
        score=90.0,
        confidence=90,
        risk_level=RiskLevel.MEDIUM,
        reasons=["slot 2 trade"],
        agent_decisions=[
            AgentDecision(
                agent="technical",
                symbol=snapshot.symbol,
                bias=Bias.BUY,
                confidence=75,
                risk_level=RiskLevel.MEDIUM,
                reason="slot test",
                valid_until=snapshot.tick.time + timedelta(minutes=15),
                metadata={"atr_m15": 10.0, "rsi_m15": 50.0, "adx_h1": 30.0},
            )
        ],
    )
    account = AccountState(balance=200_000.0, equity=200_000.0, open_positions=1)

    risk = RiskEngine(config.symbol, risk_config).evaluate(signal, snapshot, account)

    assert not any(
        "position_slot_risk_budget_overrun" in control for control in (risk.controls or [])
    )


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
        score=95.0,
        confidence=95,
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


def test_aggregator_emits_math_breakdown_for_post_mortem() -> None:
    """forecast.math_breakdown содержит structured numeric поля для journal post-mortem.

    Позволяет восстановить: raw confidence source, trend bonuses, agreement vs conflict
    totals, fundamental penalty, final cap/threshold check.
    """
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    base_kwargs = dict(
        symbol=snapshot.symbol,
        risk_level=RiskLevel.MEDIUM,
        valid_until=snapshot.tick.time + timedelta(minutes=15),
    )

    technical = AgentDecision(
        agent="technical", bias=Bias.SELL, confidence=75,
        reason="bear trend", metadata={"adx_h1": 40.0, "rsi_m15": 60.0}, **base_kwargs,
    )
    gold_regime = AgentDecision(
        agent="gold_regime", bias=Bias.SELL, confidence=70,
        reason="bear regime", metadata={"regime": "bear_trend_strong"}, **base_kwargs,
    )
    fundamental = AgentDecision(
        agent="fundamental", bias=Bias.SELL, confidence=35,
        reason="bearish macro", metadata={}, **base_kwargs,
    )

    agg = SignalAggregator(config.weights)
    signal = agg.combine(
        snapshot.symbol, [technical, gold_regime, fundamental], snapshot.tick.time, TradingHorizon.SHORT,
    )

    math = signal.forecast["math_breakdown"]
    assert math["raw_confidence_source"] == "technical"
    assert math["raw_confidence"] == 75.0
    assert math["trend_bonus_total"] >= 10.0  # ADX>=25 gives +10, RSI>=55 on SELL gives +5
    assert math["agreement_bonus_total"] > 0
    assert math["conflict_penalty_total"] == 0  # all agents agree
    assert math["rectangle_bonus"] == 0.0  # no rectangle
    assert math["long_fundamental_penalty"] == 0.0  # SHORT horizon
    assert math["direction"] == "SELL"
    assert "passes_threshold" in math
    assert "final_confidence" in math
    assert "final_score" in math


def test_aggregator_caps_correlated_agreement_by_signal_cluster() -> None:
    """Correlated peers must not stack as independent confirmations."""
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    base_kwargs = dict(
        symbol=snapshot.symbol,
        risk_level=RiskLevel.MEDIUM,
        valid_until=snapshot.tick.time + timedelta(minutes=15),
    )
    technical = AgentDecision(
        agent="technical", bias=Bias.SELL, confidence=70,
        reason="bear technical", metadata={"adx_h1": 35.0, "rsi_m15": 55.0}, **base_kwargs,
    )
    gold_regime = AgentDecision(
        agent="gold_regime", bias=Bias.SELL, confidence=80,
        reason="same price-trend cluster", metadata={"regime": "bear_trend"}, **base_kwargs,
    )
    model_ranked = AgentDecision(
        agent="model_ranked_indicator", bias=Bias.SELL, confidence=80,
        reason="same price-trend cluster again", metadata={}, **base_kwargs,
    )
    fundamental = AgentDecision(
        agent="fundamental", bias=Bias.SELL, confidence=90,
        reason="macro sell", metadata={"dxy_trend": 1.0}, **base_kwargs,
    )
    correlation = AgentDecision(
        agent="correlation_veto", bias=Bias.SELL, confidence=75,
        reason="same DXY macro factor", metadata={"dxy_trend": 1.0}, **base_kwargs,
    )

    signal = SignalAggregator(config.weights).combine(
        snapshot.symbol,
        [technical, gold_regime, model_ranked, fundamental, correlation],
        snapshot.tick.time,
        TradingHorizon.SHORT,
    )

    components = signal.forecast["components"]
    math = signal.forecast["math_breakdown"]
    assert math["agreement_cluster_cap_active"] is True
    assert math["agreement_bonus_total"] == 11.0  # price_trend same-cluster cap 3 + macro cap 8
    assert any("same_cluster_cap" in item for item in components)
    assert any("correlation_veto_agreement_suppressed=macro_duplicate" in item for item in components)
    assert not any("correlation_veto_agreement_bonus" in item for item in components)


def test_aggregator_excludes_non_openai_ai_from_score() -> None:
    """AI agents contribute to score ONLY when metadata.provider == 'openai'.

    mock / error / disabled / missing → weight 0 (advisory only).
    Real OpenAI response → full configured weight.
    """
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    base_kwargs = dict(
        symbol=snapshot.symbol,
        risk_level=RiskLevel.MEDIUM,
        valid_until=snapshot.tick.time + timedelta(minutes=15),
    )

    technical_neutral = AgentDecision(
        agent="technical", bias=Bias.NEUTRAL, confidence=0,
        reason="neutral", metadata={}, **base_kwargs,
    )
    ai_mock = AgentDecision(
        agent="ai_technical", bias=Bias.BUY, confidence=80,
        reason="mock keyword match", metadata={"provider": "mock"}, **base_kwargs,
    )
    ai_real = AgentDecision(
        agent="ai_technical", bias=Bias.BUY, confidence=80,
        reason="real LLM analysis", metadata={"provider": "openai", "model": "gpt-5.4-mini"}, **base_kwargs,
    )
    ai_disabled = AgentDecision(
        agent="ai_macro_political", bias=Bias.BUY, confidence=80,
        reason="disabled", metadata={"provider": "disabled"}, **base_kwargs,
    )
    ai_error = AgentDecision(
        agent="ai_fundamental", bias=Bias.BUY, confidence=80,
        reason="api error", metadata={"provider": "error", "error_type": "APIConnectionError"}, **base_kwargs,
    )

    agg = SignalAggregator(config.weights)

    with_mock = agg.combine(snapshot.symbol, [technical_neutral, ai_mock], snapshot.tick.time, TradingHorizon.SHORT)
    with_real = agg.combine(snapshot.symbol, [technical_neutral, ai_real], snapshot.tick.time, TradingHorizon.SHORT)
    with_disabled = agg.combine(snapshot.symbol, [technical_neutral, ai_disabled], snapshot.tick.time, TradingHorizon.SHORT)
    with_error = agg.combine(snapshot.symbol, [technical_neutral, ai_error], snapshot.tick.time, TradingHorizon.SHORT)

    # forecast weighted_score component reflects raw weight × confidence
    # mock / disabled / error should give weighted_score = 0 (no AI contribution)
    assert with_mock.forecast["weighted_score"] == 0.0
    assert with_disabled.forecast["weighted_score"] == 0.0
    assert with_error.forecast["weighted_score"] == 0.0
    # real AI: ai_technical weight=15, conf=80 → 15 * 0.8 = 12.0
    assert with_real.forecast["weighted_score"] == 12.0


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
        score=95.0,
        confidence=95,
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
        score=-92.0,
        confidence=92,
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
        score=-95.0,
        confidence=95,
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
        score=95.0,
        confidence=95,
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
        score=95.0,
        confidence=95,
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
        score=95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert "max trades per month" not in risk.reason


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
        score=95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert risk.allowed
    assert "max trades per day" not in risk.reason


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
        score=95.0,
        confidence=95,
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
        score=95.0,
        confidence=95,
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
        score=95.0,
        confidence=95,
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


def test_risk_engine_caps_each_position_risk_to_safe_default_slot() -> None:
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
    assert risk.risk_amount <= 200.0
    assert any("position risk slot #1: 2.00% cap" in control for control in risk.controls)


def test_risk_engine_uses_tapered_default_slot_budget() -> None:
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
    fifth = RiskEngine(config.symbol, risk_config).evaluate(
        signal,
        snapshot,
        AccountState(balance=10_000.0, equity=10_000.0, open_positions=4, open_lot_size=0.04),
    )

    assert second.allowed
    assert third.allowed
    assert fifth.allowed
    assert second.risk_amount <= 200.0
    assert third.risk_amount <= 150.0
    assert fifth.risk_amount <= 100.0
    assert any("position risk slot #2: 2.00% cap" in control for control in second.controls)
    assert any("position risk slot #3: 1.50% cap" in control for control in third.controls)
    assert any("position risk slot #5: 1.00% cap" in control for control in fifth.controls)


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
    account = AccountState(balance=10_000.0, equity=10_000.0, open_positions=4, open_lot_size=0.05)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "max total open lot reached" in risk.reason


def test_high_signal_risk_reduces_slot_budget_by_configured_factor() -> None:
    config = AppConfig()
    risk_config = replace(config.risk, max_lot_size=100.0)
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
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
    assert risk.risk_amount <= 11.25
    assert any("signal risk HIGH: risk x0.75" in control for control in risk.controls)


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
        score=95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "without SL/TP" in risk.reason


def test_risk_engine_blocks_pyramiding_when_existing_basket_is_negative() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    signal = CompositeSignal(
        symbol=snapshot.symbol,
        action=TradeAction.SELL,
        score=-95.0,
        confidence=95,
        risk_level=RiskLevel.LOW,
        reasons=["test"],
        agent_decisions=[],
    )
    account = AccountState(balance=10_000.0, equity=10_000.0, open_positions=1, floating_pnl=-1.0)

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "basket floating PnL is negative" in risk.reason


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
        score=-95.0,
        confidence=95,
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
        score=95.0,
        confidence=95,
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
        score=95.0,
        confidence=95,
        risk_level=RiskLevel.EXTREME,
        reasons=["test"],
        agent_decisions=[],
    )

    risk = RiskEngine(config.symbol, config.risk).evaluate(signal, snapshot, account)

    assert not risk.allowed
    assert "risk budget too small for 0.01 lot" in risk.reason
