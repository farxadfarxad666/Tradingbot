from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class Bias(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    NEUTRAL = "NEUTRAL"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


class TradeAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    NO_TRADE = "NO_TRADE"


class TradingHorizon(str, Enum):
    SHORT = "SHORT"
    DAY = "DAY"
    LONG = "LONG"


class PoliticalRegime(str, Enum):
    NORMAL = "NORMAL"
    CAUTION = "CAUTION"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


@dataclass(frozen=True)
class Candle:
    time: datetime
    open: float
    high: float
    low: float
    close: float
    tick_volume: int = 0


@dataclass(frozen=True)
class Tick:
    time: datetime
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid


@dataclass(frozen=True)
class MacroState:
    dxy_trend: float = 0.0
    dxy_source: str = "unknown"
    us10y_trend: float = 0.0
    real_yield_trend: float = 0.0
    fed_bias: float = 0.0
    inflation_surprise: float = 0.0
    jobs_surprise: float = 0.0
    high_impact_event_now: bool = False
    high_impact_event_soon: bool = False


@dataclass(frozen=True)
class PoliticalState:
    regime: PoliticalRegime = PoliticalRegime.NORMAL
    safe_haven_pressure: float = 0.0
    manual_note: str = "manual/default"


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    tick: Tick
    candles_m5: list[Candle]
    candles_m15: list[Candle]
    candles_h1: list[Candle]
    # Higher-timeframe candles for MTF confluence filtering (round-3 #4).
    # Optional — empty lists when the data source can't provide them.
    candles_h4: list[Candle] = field(default_factory=list)
    candles_d1: list[Candle] = field(default_factory=list)
    macro: MacroState = field(default_factory=MacroState)
    political: PoliticalState = field(default_factory=PoliticalState)


@dataclass(frozen=True)
class AgentDecision:
    agent: str
    symbol: str
    bias: Bias
    confidence: int
    risk_level: RiskLevel
    reason: str
    valid_until: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompositeSignal:
    symbol: str
    action: TradeAction
    score: float
    confidence: int
    risk_level: RiskLevel
    reasons: list[str]
    agent_decisions: list[AgentDecision]
    forecast: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AccountState:
    balance: float
    equity: float
    daily_realized_pnl: float = 0.0
    floating_pnl: float = 0.0
    open_risk_amount: float = 0.0
    open_lot_size: float = 0.0
    open_positions: int = 0
    positions_without_sl_tp: int = 0
    trades_today: int = 0
    trades_this_month: int = 0
    # Closed positions today with negative net PnL (sum of profit+commission+swap).
    # Used by the daily losing-positions circuit breaker; counts each closed
    # position once even if it had multiple partial-close deals.
    losing_positions_today: int = 0
    # Streak of consecutive losing positions today, walked back from the most
    # recently closed position. Used by the consecutive-loss circuit breaker:
    # at threshold-1 the engine reduces next-trade lot, at threshold it blocks
    # all entries until UTC midnight.
    consecutive_losses_today: int = 0
    is_demo: bool = True
    # MT5 client-side AutoTrading flag. When False, every order_send / position
    # modify in this terminal is rejected with "AutoTrading disabled by client"
    # even though the bot reads market data fine. Captured at each
    # account_state() call so trader_loop / position_guard can alert before
    # they discover it the hard way via order_send rejection.
    terminal_trade_allowed: bool = True
    # Count of positions that carry the bot's magic + comment marker but have
    # sl == 0. The standard _is_bot_managed_position filter excludes sl=0
    # positions on purpose (they're treated as manual), so a bot-opened
    # position whose SL was later removed manually becomes invisible to the
    # risk engine and the emergency-close logic. Surfacing this count keeps
    # the dead-zone observable.
    bot_positions_unprotected: int = 0


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    action: TradeAction
    reason: str
    lot_size: float = 0.0
    stop_loss: float | None = None
    take_profit: float | None = None
    risk_amount: float = 0.0
    controls: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TradeRequest:
    symbol: str
    action: TradeAction
    lot_size: float
    stop_loss: float
    take_profit: float
    comment: str


@dataclass(frozen=True)
class ExecutionResult:
    accepted: bool
    order_id: str | None
    message: str
    requested_price: float | None = None
    filled_price: float | None = None
    slippage: float | None = None
    latency_ms: int | None = None
    spread_at_send: float | None = None
    order_check_retcode: int | None = None
    order_send_retcode: int | None = None
    order_check_comment: str | None = None
    order_send_comment: str | None = None
