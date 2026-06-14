from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HorizonConfig:
    min_signal_score: float
    risk_per_trade_pct: float
    atr_stop_multiplier: float
    take_profit_r_multiple: float
    max_spread_points: float
    max_open_positions: int
    max_trades_per_day: int
    description: str


@dataclass(frozen=True)
class SymbolConfig:
    symbol_candidates: tuple[str, ...] = ("GOLD", "XAUUSD", "XAUUSD.", "GOLD#")
    point: float = 0.01
    contract_size: float = 100.0
    max_spread_points: float = 50.0
    min_stop_points: float = 150.0


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade_pct: float = 2.0
    position_risk_budget_pcts: tuple[float, ...] = (2.0, 2.0, 1.5, 1.0, 1.0)
    max_total_open_risk_pct: float = 10.0
    max_total_open_lot_size: float = 0.05
    # H5 audit: block pyramiding when combined open_risk_amount exceeds this
    # fraction (0..1) of `max_total_open_risk_pct`. Default 0.6 leaves the last
    # 40% of the portfolio budget as headroom for live volatility on existing
    # positions, instead of spending the whole budget on add-ons that then
    # have no room to breathe. Set to 1.0 to disable (allow add-ons up to the
    # full hard cap).
    pyramid_open_risk_threshold_pct: float = 0.6
    max_daily_loss_pct: float = 8.0
    max_floating_loss_pct: float = 8.0
    max_open_positions: int = 5
    max_trades_per_day: int = 0
    max_trades_per_month: int = 0
    min_signal_score: float = 90.0
    atr_stop_multiplier: float = 1.5
    take_profit_r_multiple: float = 1.8
    micro_balance_mode: bool = False
    micro_balance_stop_distance: float = 3.0
    reduce_lot_on_high_political_risk: float = 0.75
    max_lot_size: float = 0.02
    block_high_impact_news: bool = True
    block_high_political_risk: bool = True
    require_protected_positions: bool = True
    # Deprecated compatibility field. Account type is no longer a trade gate;
    # live safeguards are risk-based and apply to every account.
    require_demo_account: bool = False
    live_trading_enabled: bool = False
    session_gate_enabled: bool = True
    session_blocked_hours_utc: tuple[int, ...] = ()         # blocks BOTH directions at these UTC hours
    session_blocked_sell_hours_utc: tuple[int, ...] = (18, 21)  # blocks SELL only: bear overnight risk
    session_blocked_buy_hours_utc: tuple[int, ...] = ()     # blocks BUY only: future use for bull risk
    # Live execution safety gate: minimum |signal score| required at the
    # broker-send step. Defended separately from `min_signal_score` (which
    # the risk engine uses) so the dashboard can keep a stricter live floor.
    # Edited via the dashboard at runtime; trader_loop reads the live value
    # on every iteration through load_runtime_app_config.
    live_min_signal_score: float = 70.0
    # Hard $ cap on theoretical single-position loss (lot * stop_distance *
    # contract_size). 0 = disabled. Percentage-based caps scale with equity
    # but do not bound absolute dollars; on a $200k account 3% slot risk
    # admits up to $6k single-trade loss. 2026-05-18 produced a -$2952
    # single position because of this. Setting e.g. 1500 caps the worst
    # case per position; if the calculated lot would breach the cap, the
    # engine shrinks lot to fit. If even 0.01 lot exceeds the cap (very
    # wide stop), the trade is rejected.
    max_single_loss_usd: float = 0.0
    # Daily losing-positions circuit breaker. 0 = disabled. Once the count
    # of today's closed positions with negative net PnL reaches this value,
    # all new live entries are rejected for the rest of the UTC day. Forces
    # a cool-down after bad days instead of letting losses compound.
    max_losing_positions_per_day: int = 0
    # Hard veto: require Profit Lab to have at least one promoted candidate
    # before live execution is allowed. Default False (legacy behavior).
    # When True, trader_loop reads `artifacts/profit_lab.json` and blocks
    # live entries if `promote_count <= 0`. Use this gate before scaling
    # — it makes the live system honor the same "ready_to_scale" verdict
    # the validation report shows on the dashboard.
    require_profit_lab_promotion: bool = False
    # Profit Lab artifact age cap. 0 = ignore freshness. Otherwise the
    # artifact's `generated_at` must be within N hours or the gate fails
    # closed (treated as "no promotion proof").
    profit_lab_max_age_hours: int = 168
    # Direction ensemble override. 0 = disabled. When > 0, the final signal
    # action must be echoed by at least N direction-emitting agents
    # (technical, gold_regime, structure_fibonacci, ai_technical when
    # openai-provided). Removes the single-point-of-failure where
    # `technical` alone drives the score above min_signal_score while
    # other direction agents disagree. Codex audit P0: SELL bias dominates
    # — this is the architectural fix.
    min_direction_agreement: int = 0
    # Asymmetric TechnicalAgent thresholds. Gold has a structural overnight
    # gap-up bias (documented in pattern_detector.py); identical thresholds
    # for BUY (>=45) and SELL (<=-45) over-emit SELL signals that get caught
    # by gap traps. Stricter SELL threshold compensates for the asymmetric
    # probability. Set both to the same magnitude to restore legacy behavior.
    technical_buy_threshold: float = 45.0
    technical_sell_threshold: float = -55.0
    # Regime-adaptive TP scaling. In mixed/chop regimes the 1.8R fallback
    # hit-rate drops to ~35%; scaling the target down (e.g. 0.8 → 1.44R)
    # trades reward for hit probability. Detected from the gold_regime
    # agent's bias/confidence in the live signal. 1.0 = disabled.
    tp_multiplier_mixed_regime_factor: float = 0.8
    # AI A/B switch. When True, ai_technical / ai_fundamental /
    # ai_macro_political receive zero weight in the aggregator even when
    # their provider tag says "openai". Lets the operator A/B-compare live
    # journal behavior with and without LLM input without changing keys or
    # restarting. Default False = legacy behavior (provider-tag gated).
    disable_ai_agents: bool = False
    # Per-agent AI kill list (Claude audit 0.2). These named AI agents are
    # never invoked — the engine sets agent.enabled=False so no OpenAI call is
    # made (cost saved) and they return NEUTRAL/provider="disabled" (zero
    # weight). Default disables ai_technical and ai_macro_political: over 30
    # days / 11k+ and 3k+ matured outcomes both scored ~44% directional hit
    # rate with NEGATIVE net move — anti-signal we were paying gpt-5.4 for.
    # ai_fundamental (~52.9%) is kept. Set to () to re-enable all.
    disabled_ai_agents: tuple[str, ...] = ("ai_technical", "ai_macro_political")
    # Hard news blackout window in minutes around high-impact USD releases
    # (CPI / NFP / FOMC / PCE / PPI / GDP). 0 = disabled. When > 0,
    # trader_loop rejects entries within ±N minutes of any matching event
    # in the loaded economic calendar regardless of the boolean
    # `high_impact_event_now/_soon` flags, which can lag the actual release
    # time by several minutes. FundingPips-style 10 min minimum is the
    # baseline; 30 min mirrors the spread/slippage spike empirically
    # observed for XAUUSD in published prop-firm case studies.
    news_blackout_minutes: int = 30
    # Preferred session windows (UTC hours, inclusive). XAUUSD published
    # research (MQL5 #770149, QuantVPS, FTMO case studies) shows ~70% of
    # daily range and the highest empirical winrate occur in London open
    # (08-10 UTC) and London/NY overlap (14-17 UTC). Outside these hours,
    # entries face wider spread and choppier price action.
    # When non-empty, signals OUTSIDE these hours must clear
    # min_signal_score + `outside_preferred_score_penalty` to pass.
    # Default empty tuple = disabled (legacy back-compat); operator
    # enables via dashboard. Suggested live values: hours (8,9,10,14,15,16)
    # + penalty 10.0 per audit.
    preferred_session_hours_utc: tuple[int, ...] = ()
    outside_preferred_score_penalty: float = 10.0
    # Consecutive-loss circuit breaker (Kaminski-Lo SSRN 968338, arXiv
    # 2604.27150). After N consecutive losing positions today, all entries
    # are blocked until UTC midnight. At N-1 the next trade's lot is
    # multiplied by `consecutive_loss_lot_reduction` (variance cut). 0
    # disables. Default 0 (off, back-compat); recommend 3 + 0.25 reducer.
    max_consecutive_losses_per_day: int = 0
    consecutive_loss_lot_reduction: float = 0.25
    # Tick-volume breakout filter. When > 0, TechnicalAgent demotes a
    # breakout observation to NEUTRAL unless the M15 entry bar's tick
    # volume is at least `tick_volume_breakout_multiplier × SMA(volume, N)`.
    # Filters 30-50% of false breakouts on quiet bars (Quantum 2025).
    # 0 disables. Round-3 audit #6.
    tick_volume_breakout_multiplier: float = 0.0
    tick_volume_lookback_bars: int = 20
    # MT5 execution circuit breaker (round-3 audit #7).
    # When current tick spread > `spread_shock_multiplier × median(recent
    # spreads, last N decisions)`, a shock event is recorded and the risk
    # engine rejects new entries for `spread_shock_cooldown_seconds`
    # following the event. 0 multiplier disables the gate entirely.
    spread_shock_multiplier: float = 0.0
    spread_shock_lookback: int = 100
    spread_shock_cooldown_seconds: int = 900
    # REQUOTE/RESEND retry behaviour for `mt5_connector.send_order`.
    # 0 retries = legacy fail-fast. Each retry bumps the requested
    # deviation by `mt5_retry_deviation_step_points` to absorb the move.
    mt5_send_max_retries: int = 0
    mt5_retry_deviation_step_points: int = 5
    # MTF D1 trend filter (round-3 #4 + research MQL5 ICT Golden Confluence
    # 2025: COMEX gold WR 54→67% with D1 alignment). When True, BUY entries
    # are rejected when D1 close is below D1 EMA200; SELL entries rejected
    # when D1 close is above D1 EMA200. Requires `candles_d1` in snapshot
    # (LiveDataSource provides). Disabled by default to preserve back-compat.
    enable_mtf_d1_trend_filter: bool = False
    mtf_d1_ema_period: int = 200
    # When MTF D1 filter is enabled but the snapshot has no/insufficient D1
    # candles, the legacy behaviour silently skipped the gate. That made a
    # data-source outage invisibly disable a configured safety filter. With
    # this flag True (default), the engine instead rejects the trade and
    # surfaces the data gap. Operators can set False to opt into the legacy
    # silent-skip if they explicitly want best-effort filtering.
    require_d1_candles_for_mtf_filter: bool = True
    # Dynamic agent weighting (Claude audit 0.1). When True, the aggregator
    # multiplies each agent's static weight by a factor derived from that
    # agent's historical hit rate at the trade horizon
    # (artifacts/agent_performance_{h}.json): hit-rate <50% scales toward 0,
    # >~53% toward a 1.5x cap. Agents with fewer than
    # `dynamic_weight_min_samples` matured outcomes are left at their static
    # weight (neutral 1.0x) — insufficient evidence to adjust. Set False to
    # restore the legacy static-weight behaviour without a code change.
    dynamic_agent_weighting_enabled: bool = True
    dynamic_weight_min_samples: int = 500
    # Use isotonic-calibrated confidence for the threshold/action decision
    # (audit 3.3). Requires artifacts/calibration_mapping.json (generated from
    # the journal by research.score_calibration.write_calibration_mapping).
    # Default False — calibration stays observability-only until a walk-forward
    # confirms the mapping generalises out-of-sample.
    use_calibrated_confidence: bool = False
    # Consensus aggregation mode (post-audit, operator request). Instead of the
    # technical-led forecast, every non-neutral agent votes in its OWN
    # direction weighted by its confidence; a trade fires only when the
    # majority side clears both gates: at least `consensus_min_agents` agents
    # agree AND the net agreement fraction >= `consensus_min_fraction`. No
    # hit-rate gating, no inversion — all agents play forward, selectivity (not
    # agent removal) is what makes it effective. Default off.
    consensus_mode_enabled: bool = False
    consensus_min_agents: int = 5
    consensus_min_fraction: float = 0.6

    def for_horizon(self, horizon: str, symbol: SymbolConfig) -> tuple["RiskConfig", SymbolConfig]:
        profile = HORIZON_PROFILES[horizon]
        # Runtime/dashboard risk is the source of truth. Horizon profiles keep
        # execution context such as descriptive metadata and observed spread
        # bands, but they must not silently override live risk controls.
        risk = RiskConfig(
            risk_per_trade_pct=self.risk_per_trade_pct,
            position_risk_budget_pcts=self.position_risk_budget_pcts,
            max_total_open_risk_pct=self.max_total_open_risk_pct,
            max_total_open_lot_size=self.max_total_open_lot_size,
            pyramid_open_risk_threshold_pct=self.pyramid_open_risk_threshold_pct,
            max_daily_loss_pct=self.max_daily_loss_pct,
            max_floating_loss_pct=self.max_floating_loss_pct,
            max_open_positions=self.max_open_positions,
            max_trades_per_day=self.max_trades_per_day,
            max_trades_per_month=self.max_trades_per_month,
            min_signal_score=self.min_signal_score,
            atr_stop_multiplier=self.atr_stop_multiplier,
            take_profit_r_multiple=self.take_profit_r_multiple,
            micro_balance_mode=self.micro_balance_mode,
            micro_balance_stop_distance=self.micro_balance_stop_distance,
            reduce_lot_on_high_political_risk=self.reduce_lot_on_high_political_risk,
            max_lot_size=self.max_lot_size,
            block_high_impact_news=self.block_high_impact_news,
            block_high_political_risk=self.block_high_political_risk,
            require_protected_positions=self.require_protected_positions,
            require_demo_account=self.require_demo_account,
            live_trading_enabled=self.live_trading_enabled,
            session_gate_enabled=self.session_gate_enabled,
            session_blocked_hours_utc=self.session_blocked_hours_utc,
            session_blocked_sell_hours_utc=self.session_blocked_sell_hours_utc,
            session_blocked_buy_hours_utc=self.session_blocked_buy_hours_utc,
            live_min_signal_score=self.live_min_signal_score,
            max_single_loss_usd=self.max_single_loss_usd,
            max_losing_positions_per_day=self.max_losing_positions_per_day,
            require_profit_lab_promotion=self.require_profit_lab_promotion,
            profit_lab_max_age_hours=self.profit_lab_max_age_hours,
            min_direction_agreement=self.min_direction_agreement,
            technical_buy_threshold=self.technical_buy_threshold,
            technical_sell_threshold=self.technical_sell_threshold,
            tp_multiplier_mixed_regime_factor=self.tp_multiplier_mixed_regime_factor,
            disable_ai_agents=self.disable_ai_agents,
            disabled_ai_agents=self.disabled_ai_agents,
            news_blackout_minutes=self.news_blackout_minutes,
            preferred_session_hours_utc=self.preferred_session_hours_utc,
            outside_preferred_score_penalty=self.outside_preferred_score_penalty,
            max_consecutive_losses_per_day=self.max_consecutive_losses_per_day,
            consecutive_loss_lot_reduction=self.consecutive_loss_lot_reduction,
            tick_volume_breakout_multiplier=self.tick_volume_breakout_multiplier,
            tick_volume_lookback_bars=self.tick_volume_lookback_bars,
            spread_shock_multiplier=self.spread_shock_multiplier,
            spread_shock_lookback=self.spread_shock_lookback,
            spread_shock_cooldown_seconds=self.spread_shock_cooldown_seconds,
            mt5_send_max_retries=self.mt5_send_max_retries,
            mt5_retry_deviation_step_points=self.mt5_retry_deviation_step_points,
            enable_mtf_d1_trend_filter=self.enable_mtf_d1_trend_filter,
            mtf_d1_ema_period=self.mtf_d1_ema_period,
            require_d1_candles_for_mtf_filter=self.require_d1_candles_for_mtf_filter,
            dynamic_agent_weighting_enabled=self.dynamic_agent_weighting_enabled,
            dynamic_weight_min_samples=self.dynamic_weight_min_samples,
            use_calibrated_confidence=self.use_calibrated_confidence,
            consensus_mode_enabled=self.consensus_mode_enabled,
            consensus_min_agents=self.consensus_min_agents,
            consensus_min_fraction=self.consensus_min_fraction,
        )
        symbol_config = SymbolConfig(
            symbol_candidates=symbol.symbol_candidates,
            point=symbol.point,
            contract_size=symbol.contract_size,
            max_spread_points=profile.max_spread_points,
            min_stop_points=symbol.min_stop_points,
        )
        return risk, symbol_config


@dataclass(frozen=True)
class AgentWeights:
    technical: float = 50.0
    # Higher-timeframe (D1+H4) trend authority — analyses the SAME timeframe
    # the swing edge trades, so the council confirms big trend trades the
    # H1-based agents miss. High weight: it is the trend voice on the edge's
    # own horizon. Observation→live gated by walk-forward like any agent.
    trend_context: float = 40.0
    # Candlestick price-action patterns (engulfing/pin/doji) on D1+H4 — an
    # independent read of raw candle anatomy, no indicators. Supplementary
    # weight; observation→live gated by walk-forward like any agent.
    candlestick: float = 20.0
    gold_regime: float = 25.0
    # Demoted to observation-only after meta-filter walk-forward 2026: 41 BUY
    # breakout votes, WR=0%, avg=-100 pts. Historical 5-year discovery showed
    # 52.54% WR but live execution loses 100% — likely persistent re-vote on
    # every tick once price > previous_24_bar_high, or label-leak in research.
    # Operator can re-enable in dashboard after a better implementation passes
    # walk-forward. Agent still emits decisions for journal/research.
    model_ranked_indicator: float = 0.0
    structure_fibonacci: float = 8.0
    # Demoted to observation-only after meta-filter walk-forward 2026: 5 votes,
    # WR=0%, all losses. Sample tiny but consistent with model_ranked failure
    # mode (persistent breakout signal). Critical-time bonus in aggregator
    # still fires only with same-direction primary agreement at news events
    # (safer subset).
    rectangle_breakout: float = 0.0
    fundamental: float = 35.0
    political: float = 15.0
    ai_technical: float = 15.0
    ai_fundamental: float = 15.0
    ai_macro_political: float = 20.0
    correlation_veto: float = 10.0
    # Agent always emits Bias.NEUTRAL (advisory only) — weight had no effect
    # on score, only metadata. Set to 0 to make intent explicit; aggregator
    # math is unchanged.
    volatility_regime: float = 0.0
    # Observation-only until walk-forward proves edge (per engine.py comment).
    # Operator bumps weight in dashboard to bring it live.
    mean_reversion: float = 0.0


@dataclass(frozen=True)
class AppConfig:
    symbol: SymbolConfig = field(default_factory=SymbolConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    weights: AgentWeights = field(default_factory=AgentWeights)
    default_account_balance: float = 10_000.0


RUNTIME_RISK_CONFIG_PATH = Path("data/runtime/risk_config.json")
RUNTIME_RISK_FIELDS = frozenset(RiskConfig.__dataclass_fields__) - {"live_trading_enabled"}
RISK_MODE_FIELDS = RUNTIME_RISK_FIELDS - {"micro_balance_mode", "micro_balance_stop_distance"}


RISK_MODE_PROFILES: dict[str, dict[str, Any]] = {
    "safe": {
        "label": "Safe",
        "description": "Preset: smallest risk profile for proving the system.",
        "risk": {
            "risk_per_trade_pct": 0.5,
            "position_risk_budget_pcts": (0.5,),
            "max_total_open_risk_pct": 2.0,
            "max_daily_loss_pct": 3.0,
            "max_floating_loss_pct": 3.0,
            "max_open_positions": 1,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.01,
            "max_lot_size": 0.01,
            "min_signal_score": 95.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "reduce_lot_on_high_political_risk": 0.5,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
    },
    "normal": {
        "label": "Normal",
        "description": "Preset: controlled live-forward mode after stable evidence.",
        "risk": {
            "risk_per_trade_pct": 1.0,
            "position_risk_budget_pcts": (1.0, 1.0, 0.5),
            "max_total_open_risk_pct": 5.0,
            "max_daily_loss_pct": 5.0,
            "max_floating_loss_pct": 5.0,
            "max_open_positions": 3,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.03,
            "max_lot_size": 0.01,
            "min_signal_score": 90.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
    },
    "berserk": {
        "label": "Berserk",
        "description": "Editable profile: higher frequency/size with hard safety gates.",
        "risk": {
            "risk_per_trade_pct": 2.0,
            "position_risk_budget_pcts": (2.0, 2.0, 1.5, 1.0, 1.0),
            "max_total_open_risk_pct": 10.0,
            "max_daily_loss_pct": 8.0,
            "max_floating_loss_pct": 8.0,
            "max_open_positions": 5,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.05,
            "max_lot_size": 0.02,
            "min_signal_score": 90.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
    },
}

BALANCE_RISK_POLICIES: dict[int, dict[str, dict[str, Any]]] = {
    200: {
        "safe": {
            "risk_per_trade_pct": 0.5,
            "position_risk_budget_pcts": (0.5,),
            "max_total_open_risk_pct": 2.0,
            "max_daily_loss_pct": 3.0,
            "max_floating_loss_pct": 3.0,
            "max_open_positions": 1,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.01,
            "max_lot_size": 0.01,
            "min_signal_score": 95.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": True,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.5,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
        "normal": {
            "risk_per_trade_pct": 1.0,
            "position_risk_budget_pcts": (1.0,),
            "max_total_open_risk_pct": 3.0,
            "max_daily_loss_pct": 4.0,
            "max_floating_loss_pct": 4.0,
            "max_open_positions": 1,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.01,
            "max_lot_size": 0.01,
            "min_signal_score": 92.0,
            "atr_stop_multiplier": 1.3,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": True,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
        "berserk": {
            "risk_per_trade_pct": 2.0,
            "position_risk_budget_pcts": (2.0, 1.0),
            "max_total_open_risk_pct": 5.0,
            "max_daily_loss_pct": 5.0,
            "max_floating_loss_pct": 5.0,
            "max_open_positions": 2,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.02,
            "max_lot_size": 0.01,
            "min_signal_score": 90.0,
            "atr_stop_multiplier": 1.2,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": True,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
    },
    1000: {
        "safe": {
            "risk_per_trade_pct": 0.5,
            "position_risk_budget_pcts": (0.5, 0.5),
            "max_total_open_risk_pct": 2.5,
            "max_daily_loss_pct": 3.0,
            "max_floating_loss_pct": 3.0,
            "max_open_positions": 2,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.02,
            "max_lot_size": 0.01,
            "min_signal_score": 95.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": False,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.5,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
        "normal": {
            "risk_per_trade_pct": 1.0,
            "position_risk_budget_pcts": (1.0, 1.0, 0.5),
            "max_total_open_risk_pct": 5.0,
            "max_daily_loss_pct": 5.0,
            "max_floating_loss_pct": 5.0,
            "max_open_positions": 3,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.03,
            "max_lot_size": 0.01,
            "min_signal_score": 90.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": False,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
        "berserk": {
            "risk_per_trade_pct": 2.0,
            "position_risk_budget_pcts": (2.0, 2.0, 1.5, 1.0, 1.0),
            "max_total_open_risk_pct": 10.0,
            "max_daily_loss_pct": 8.0,
            "max_floating_loss_pct": 8.0,
            "max_open_positions": 5,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.05,
            "max_lot_size": 0.02,
            "min_signal_score": 90.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": False,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
    },
    100000: {
        "safe": {
            "risk_per_trade_pct": 0.5,
            "position_risk_budget_pcts": (0.5, 0.5, 0.5),
            "max_total_open_risk_pct": 3.0,
            "max_daily_loss_pct": 3.0,
            "max_floating_loss_pct": 3.0,
            "max_open_positions": 3,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.30,
            "max_lot_size": 0.10,
            "min_signal_score": 95.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": False,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.5,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
        "normal": {
            "risk_per_trade_pct": 1.0,
            "position_risk_budget_pcts": (1.0, 1.0, 0.75, 0.5, 0.5),
            "max_total_open_risk_pct": 6.0,
            "max_daily_loss_pct": 5.0,
            "max_floating_loss_pct": 5.0,
            "max_open_positions": 5,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.75,
            "max_lot_size": 0.25,
            "min_signal_score": 90.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": False,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
        "berserk": {
            "risk_per_trade_pct": 2.0,
            "position_risk_budget_pcts": (2.0, 2.0, 1.5, 1.0, 1.0, 0.75, 0.75, 0.5),
            "max_total_open_risk_pct": 10.0,
            "max_daily_loss_pct": 8.0,
            "max_floating_loss_pct": 8.0,
            "max_open_positions": 8,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 1.50,
            "max_lot_size": 0.50,
            "min_signal_score": 90.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": False,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
    },
    200000: {
        "safe": {
            "risk_per_trade_pct": 0.5,
            "position_risk_budget_pcts": (0.5, 0.5, 0.5),
            "max_total_open_risk_pct": 3.0,
            "max_daily_loss_pct": 3.0,
            "max_floating_loss_pct": 3.0,
            "max_open_positions": 3,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.60,
            "max_lot_size": 0.20,
            "min_signal_score": 95.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": False,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.5,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
        "normal": {
            "risk_per_trade_pct": 1.0,
            "position_risk_budget_pcts": (1.0, 1.0, 0.75, 0.5, 0.5),
            "max_total_open_risk_pct": 6.0,
            "max_daily_loss_pct": 5.0,
            "max_floating_loss_pct": 5.0,
            "max_open_positions": 5,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 1.50,
            "max_lot_size": 0.50,
            "min_signal_score": 90.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": False,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
        "berserk": {
            "risk_per_trade_pct": 2.0,
            "position_risk_budget_pcts": (2.0, 2.0, 1.5, 1.0, 1.0, 0.75, 0.75, 0.5),
            "max_total_open_risk_pct": 10.0,
            "max_daily_loss_pct": 8.0,
            "max_floating_loss_pct": 8.0,
            "max_open_positions": 8,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 3.00,
            "max_lot_size": 1.00,
            "min_signal_score": 90.0,
            "atr_stop_multiplier": 1.5,
            "take_profit_r_multiple": 1.8,
            "micro_balance_mode": False,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": True,
            "block_high_political_risk": True,
            "require_protected_positions": True,
            "require_demo_account": False,
            "session_gate_enabled": True,
            "session_blocked_hours_utc": (),
            "session_blocked_sell_hours_utc": (18, 21),
            "session_blocked_buy_hours_utc": (),
        },
    },
}


def load_runtime_app_config(base: AppConfig | None = None, path: Path = RUNTIME_RISK_CONFIG_PATH) -> AppConfig:
    config = base or AppConfig()
    if not path.exists():
        return config
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return config
    risk_payload = payload.get("risk", payload)
    if not isinstance(risk_payload, dict):
        return config
    patch = {key: value for key, value in risk_payload.items() if key in RUNTIME_RISK_FIELDS}
    if "position_risk_budget_pcts" in patch:
        patch["position_risk_budget_pcts"] = tuple(float(value) for value in patch["position_risk_budget_pcts"])
    for key in ("session_blocked_hours_utc", "session_blocked_sell_hours_utc", "session_blocked_buy_hours_utc"):
        if key in patch:
            patch[key] = tuple(int(value) for value in patch[key])
    try:
        return replace(config, risk=replace(config.risk, **patch))
    except (TypeError, ValueError):
        return config


def save_runtime_app_config(
    config: AppConfig,
    path: Path = RUNTIME_RISK_CONFIG_PATH,
    *,
    risk_mode: str | None = None,
) -> None:
    """Atomically persist runtime risk config to ``path``.

    trader_loop / position_guard / api each reload this file on every
    iteration. A non-atomic ``write_text`` would let a reader observe
    truncated/partial JSON during a dashboard config edit — at best
    JSONDecodeError silently drops all runtime overrides for that tick,
    at worst a parsed-but-mixed state is used to size a live trade.

    The write goes to a sibling temp file in the same directory and
    is renamed via ``os.replace`` which is atomic on Windows and POSIX
    when source and destination share a filesystem.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    risk_payload = {key: value for key, value in asdict(config.risk).items() if key in RUNTIME_RISK_FIELDS}
    payload: dict[str, Any] = {"risk": risk_payload}
    if risk_mode is not None:
        payload["risk_mode"] = risk_mode
    serialized = json.dumps(payload, indent=2)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_runtime_risk_mode(
    config: AppConfig | None = None,
    path: Path = RUNTIME_RISK_CONFIG_PATH,
) -> str:
    saved_mode: str | None = None
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if isinstance(payload, dict) and isinstance(payload.get("risk_mode"), str):
            saved_mode = str(payload["risk_mode"])
    current = config or load_runtime_app_config(path=path)
    inferred = infer_risk_mode(current.risk)
    if saved_mode in RISK_MODE_PROFILES and inferred == saved_mode:
        return saved_mode
    return inferred


def risk_mode_catalog() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "label": str(profile["label"]),
            "description": str(profile["description"]),
            "risk": _jsonable_risk_patch(profile["risk"]),
        }
        for name, profile in RISK_MODE_PROFILES.items()
    ]


def balance_risk_policy_catalog() -> list[dict[str, Any]]:
    return [
        {
            "balance": balance,
            "modes": [
                {
                    "name": mode,
                    "label": str(RISK_MODE_PROFILES[mode]["label"]),
                    "risk": _jsonable_risk_patch(policy),
                }
                for mode, policy in modes.items()
            ],
        }
        for balance, modes in BALANCE_RISK_POLICIES.items()
    ]


def apply_risk_mode(config: AppConfig, mode: str) -> AppConfig:
    if mode not in RISK_MODE_PROFILES:
        raise ValueError(f"unknown risk mode: {mode}")
    patch = dict(RISK_MODE_PROFILES[mode]["risk"])
    return replace(config, risk=replace(config.risk, **patch))


def apply_balance_risk_policy(config: AppConfig, balance: int, mode: str) -> AppConfig:
    modes = BALANCE_RISK_POLICIES.get(balance)
    if modes is None:
        raise ValueError(f"unknown risk balance: {balance}")
    if mode not in modes:
        raise ValueError(f"unknown risk mode for balance {balance}: {mode}")
    patch = dict(modes[mode])
    return replace(config, risk=replace(config.risk, **patch))


def infer_risk_mode(risk: RiskConfig) -> str:
    for name, profile in RISK_MODE_PROFILES.items():
        patch = profile["risk"]
        if all(_risk_value_equal(getattr(risk, key), value) for key, value in patch.items() if key in RISK_MODE_FIELDS):
            return name
    return "custom"


def _risk_value_equal(left: Any, right: Any) -> bool:
    if isinstance(left, tuple) or isinstance(right, tuple):
        return tuple(left) == tuple(right)
    if isinstance(left, float) or isinstance(right, float):
        return abs(float(left) - float(right)) < 0.000001
    return left == right


def _jsonable_risk_patch(patch: dict[str, Any]) -> dict[str, Any]:
    return {key: list(value) if isinstance(value, tuple) else value for key, value in patch.items()}


HORIZON_PROFILES: dict[str, HorizonConfig] = {
    "SHORT": HorizonConfig(
        min_signal_score=70.0,
        risk_per_trade_pct=4.0,
        atr_stop_multiplier=1.3,
        take_profit_r_multiple=1.5,
        max_spread_points=30.0,
        max_open_positions=10,
        max_trades_per_day=0,
        description="Intraday short-term mode: dashboard risk controls, faster exits, observed spread context.",
    ),
    "DAY": HorizonConfig(
        min_signal_score=60.0,
        risk_per_trade_pct=4.0,
        atr_stop_multiplier=1.5,
        take_profit_r_multiple=1.8,
        max_spread_points=50.0,
        max_open_positions=10,
        max_trades_per_day=0,
        description="Default day-trading mode: H1/M15 trend-following with dashboard-controlled risk.",
    ),
    "LONG": HorizonConfig(
        min_signal_score=75.0,
        risk_per_trade_pct=4.0,
        atr_stop_multiplier=2.6,
        take_profit_r_multiple=3.0,
        max_spread_points=70.0,
        max_open_positions=10,
        max_trades_per_day=0,
        description="Longer-horizon mode: structure-aware signals with dashboard-controlled risk.",
    ),
}
