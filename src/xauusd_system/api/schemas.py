from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MacroOverrideRequest(BaseModel):
    dxy_trend: float | None = None
    us10y_trend: float | None = None
    real_yield_trend: float | None = None
    fed_bias: float | None = None
    inflation_surprise: float | None = None
    jobs_surprise: float | None = None
    high_impact_event_now: bool | None = None
    high_impact_event_soon: bool | None = None


class AnalyzeRequest(BaseModel):
    symbol: str | None = None
    use_live_data: bool = False
    trading_horizon: Literal["SHORT", "DAY", "LONG"] = "LONG"
    balance: float = Field(default=10_000.0, gt=0)
    equity: float = Field(default=10_000.0, gt=0)
    daily_realized_pnl: float = 0.0
    floating_pnl: float = 0.0
    open_risk_amount: float = Field(default=0.0, ge=0)
    open_lot_size: float = Field(default=0.0, ge=0)
    open_positions: int = Field(default=0, ge=0)
    positions_without_sl_tp: int = Field(default=0, ge=0)
    trades_today: int = Field(default=0, ge=0)
    trades_this_month: int = Field(default=0, ge=0)
    is_demo: bool = True
    macro: MacroOverrideRequest | None = None
    enable_ai: bool = False
    enable_ai_technical: bool = False
    enable_ai_fundamental: bool = False
    enable_ai_macro_political: bool = False
    ai_context: str = ""
    ai_technical_context: str = ""
    ai_fundamental_context: str = ""
    ai_macro_political_context: str = ""
    record_journal: bool = True


class PoliticalOverrideRequest(BaseModel):
    regime: Literal["NORMAL", "CAUTION", "HIGH", "EXTREME"] = "NORMAL"
    safe_haven_pressure: float = Field(default=0.0, ge=-1.0, le=1.0)
    note: str = "manual override"


class RiskConfigPatchRequest(BaseModel):
    risk_per_trade_pct: float | None = Field(default=None, gt=0, le=10)
    slot_risk_pct: float | None = Field(default=None, gt=0, le=10)
    max_total_open_risk_pct: float | None = Field(default=None, gt=0, le=50)
    max_daily_loss_pct: float | None = Field(default=None, gt=0, le=50)
    max_floating_loss_pct: float | None = Field(default=None, gt=0, le=50)
    max_open_positions: int | None = Field(default=None, ge=1, le=10)
    max_trades_per_day: int | None = Field(default=None, ge=0, le=200)
    max_trades_per_month: int | None = Field(default=None, ge=0, le=5000)
    max_total_open_lot_size: float | None = Field(default=None, gt=0, le=5)
    max_lot_size: float | None = Field(default=None, gt=0, le=5)
    min_signal_score: float | None = Field(default=None, ge=1, le=100)
    atr_stop_multiplier: float | None = Field(default=None, gt=0, le=10)
    take_profit_r_multiple: float | None = Field(default=None, gt=0, le=10)
    micro_balance_mode: bool | None = None
    micro_balance_stop_distance: float | None = Field(default=None, gt=0, le=20)
    reduce_lot_on_high_political_risk: float | None = Field(default=None, ge=0, le=2)
    block_high_impact_news: bool | None = None
    block_high_political_risk: bool | None = None
    require_protected_positions: bool | None = None
    require_demo_account: bool | None = None
    live_trading_enabled: bool | None = None
    live_min_signal_score: float | None = Field(default=None, ge=1, le=100)
    max_single_loss_usd: float | None = Field(default=None, ge=0, le=100000)
    max_losing_positions_per_day: int | None = Field(default=None, ge=0, le=100)
    require_profit_lab_promotion: bool | None = None
    profit_lab_max_age_hours: int | None = Field(default=None, ge=0, le=8760)
    min_direction_agreement: int | None = Field(default=None, ge=0, le=4)
    technical_buy_threshold: float | None = Field(default=None, ge=10, le=100)
    technical_sell_threshold: float | None = Field(default=None, ge=-100, le=-10)
    tp_multiplier_mixed_regime_factor: float | None = Field(default=None, ge=0.2, le=2.0)
    disable_ai_agents: bool | None = None
    news_blackout_minutes: int | None = Field(default=None, ge=0, le=180)
    preferred_session_hours_utc: list[int] | None = Field(default=None)
    outside_preferred_score_penalty: float | None = Field(default=None, ge=0, le=50)
    max_consecutive_losses_per_day: int | None = Field(default=None, ge=0, le=20)
    consecutive_loss_lot_reduction: float | None = Field(default=None, ge=0.05, le=1.0)
    tick_volume_breakout_multiplier: float | None = Field(default=None, ge=0.0, le=10.0)
    tick_volume_lookback_bars: int | None = Field(default=None, ge=2, le=200)
    spread_shock_multiplier: float | None = Field(default=None, ge=0.0, le=10.0)
    spread_shock_lookback: int | None = Field(default=None, ge=10, le=2000)
    spread_shock_cooldown_seconds: int | None = Field(default=None, ge=0, le=86400)
    mt5_send_max_retries: int | None = Field(default=None, ge=0, le=5)
    mt5_retry_deviation_step_points: int | None = Field(default=None, ge=1, le=200)
    enable_mtf_d1_trend_filter: bool | None = None
    mtf_d1_ema_period: int | None = Field(default=None, ge=20, le=500)


class RiskModeRequest(BaseModel):
    mode: Literal["safe", "normal", "berserk"]


class BalanceRiskPolicyRequest(BaseModel):
    balance: Literal[200, 1000, 100000, 200000]
    mode: Literal["safe", "normal", "berserk"]


class DataRefreshRequest(BaseModel):
    from_date: str = "2021-04-27"
    to_date: str = "2026-04-27"
    refresh_fundamentals: bool = True
    refresh_political: bool = True


class GoldStrategyLabRequest(BaseModel):
    from_date: str = "2021-04-27"
    to_date: str = "2026-04-30"
    refresh_mt5_prices: bool = True
    timeframe: Literal["M1", "M5", "M15", "H1", "H4", "D1"] = "M15"
    prices_output: str = "data/raw/xauusd_prices.csv"
    output_path: str = "artifacts/gold_strategy_blueprint.json"


class CalendarEventRequest(BaseModel):
    time: str
    currency: str = "USD"
    impact: Literal["LOW", "MEDIUM", "HIGH"] = "HIGH"
    event: str
    actual: str = ""
    forecast: str = ""
    previous: str = ""
    source: str = "investing.com frontend"


class CalendarImportRequest(BaseModel):
    events: list[CalendarEventRequest]
