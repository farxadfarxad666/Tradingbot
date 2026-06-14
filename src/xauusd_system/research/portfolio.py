"""Multi-instrument trend portfolio — the diversification layer.

Runs the validated swing system (sensitive ensemble + EMA50/200 regime filter +
trail5) on each instrument and combines trades on a shared balance with
R-multiple risk sizing (instrument-agnostic: a trade risks `risk_pct` of equity
regardless of the instrument's contract/point size).

Why: a single-asset trend system has multi-year droughts (gold ranged 2021-23).
Diversifying across UNCORRELATED trend markets smooths them — when gold is idle,
BTC/SP500 trade. Correlations of monthly strategy returns vs gold: BTC −0.11,
SP500 +0.04 (both diversifiers); SILVER +0.51 (a metal, excluded). Backtest 3y:
portfolio +$594k DD 24% vs gold-only +$148k DD 17% — return/DD ~3x better.

Price history + results come from Postgres (`market` schema) via `db`.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from xauusd_system.indicators import ema
from xauusd_system.models import Candle
from xauusd_system.research import db
from xauusd_system.research.daily_swing import DailySwingConfig, resample_daily
from xauusd_system.research.swing_ensemble import Brick, run_ensemble
from xauusd_system.research.unified_swing_trader import SENSITIVE_LIBRARY

# Validated trend markets (have a trend edge AND low correlation with gold).
DEFAULT_SYMBOLS = ["GOLD", "BTCUSD", "SP500"]
# Rough round-trip spread as a fraction of price, per instrument.
DEFAULT_SPREAD_PCT = {"GOLD": 0.00015, "BTCUSD": 0.0005, "SP500": 0.0002, "SILVER": 0.0003}

# Portfolio trades FOUR timeframes: the sensitive D1/H4/H2 set + an H1 breakout
# brick. Adding H1 RAISES net profit (3-instrument backtest +$149k -> +$259k
# @0.5%, DD 12.6% -> 16.5%, still <20%) — more uncorrelated source bars, NOT
# signal filtering, is what grows a trend book. (Filtering by ADX strength cut
# profit ~75%; weak-trend early entries carry the asymmetry.)
PORTFOLIO_LIBRARY = list(SENSITIVE_LIBRARY) + [
    Brick("h1_swing", 1, DailySwingConfig(breakout_lookback=24, trail_atr_mult=5.0, adx_min=25, both_directions=True)),
]


@dataclass
class PortfolioTrade:
    symbol: str
    direction: str
    exit_time: datetime
    r_multiple: float  # P&L in units of risked capital (after spread)


@dataclass
class PortfolioResult:
    net_profit: float
    max_drawdown_pct: float
    final_balance: float
    monthly: dict
    per_symbol: dict
    trades: list = field(default_factory=list)


def _regime_ok_fn(m15: list[Candle]):
    daily = resample_daily(m15)
    closes = [c.close for c in daily]
    times = [c.time for c in daily]
    e50 = ema(closes, 50)
    e200 = ema(closes, 200)

    def ok(entry_time: datetime, direction: str) -> bool:
        i = bisect_right(times, entry_time - timedelta(hours=24)) - 1
        if i < 200:
            return True
        return (e50[i] > e200[i]) == (direction == "BUY")

    return ok


def instrument_trades(symbol: str, *, spread_pct: float | None = None, candles_provider=db.load_ohlc,
                      bricks=None) -> list[PortfolioTrade]:
    """Run the swing system on one instrument; return trades as R-multiples."""
    m15 = candles_provider(symbol, "M15")
    if len(m15) < 5000:
        return []
    spread = DEFAULT_SPREAD_PCT.get(symbol, 0.0003) if spread_pct is None else spread_pct
    regime_ok = _regime_ok_fn(m15)
    pairs = run_ensemble(m15, bricks or PORTFOLIO_LIBRARY, from_date=m15[0].time.date().isoformat(), to_date=m15[-1].time.date().isoformat())
    out: list[PortfolioTrade] = []
    for _, t in pairs:
        if not regime_ok(t.entry_time, t.direction):
            continue
        d = 1 if t.direction == "BUY" else -1
        stop_dist = abs(t.entry_price - t.stop_loss)
        if stop_dist <= 0:
            continue
        r = (t.exit_price - t.entry_price) * d / stop_dist - spread * t.entry_price / stop_dist
        out.append(PortfolioTrade(symbol=symbol, direction=t.direction, exit_time=t.exit_time, r_multiple=r))
    return out


def simulate_portfolio(trades: list[PortfolioTrade], *, risk_pct: float = 0.005, balance: float = 50_000.0) -> PortfolioResult:
    """Combine trades on a shared balance — each risks `risk_pct` of equity."""
    bal = balance
    peak = bal
    mdd = 0.0
    monthly: dict = defaultdict(float)
    per_symbol: dict = defaultdict(lambda: {"pnl": 0.0, "trades": 0})
    for t in sorted(trades, key=lambda x: x.exit_time):
        pnl = bal * risk_pct * t.r_multiple
        bal += pnl
        peak = max(peak, bal)
        mdd = max(mdd, (peak - bal) / peak * 100.0)
        monthly[t.exit_time.strftime("%Y-%m")] += pnl
        per_symbol[t.symbol]["pnl"] += pnl
        per_symbol[t.symbol]["trades"] += 1
    return PortfolioResult(
        net_profit=round(bal - balance, 2), max_drawdown_pct=round(mdd, 2), final_balance=round(bal, 2),
        monthly=dict(monthly), per_symbol={k: v for k, v in per_symbol.items()}, trades=trades,
    )


def run_portfolio(symbols: list[str] | None = None, *, risk_pct: float = 0.005, balance: float = 50_000.0,
                  candles_provider=db.load_ohlc, persist: bool = False) -> PortfolioResult:
    syms = symbols or DEFAULT_SYMBOLS
    all_trades: list[PortfolioTrade] = []
    for s in syms:
        all_trades += instrument_trades(s, candles_provider=candles_provider)
    result = simulate_portfolio(all_trades, risk_pct=risk_pct, balance=balance)
    if persist:
        for sym, agg in result.per_symbol.items():
            wins = sum(1 for t in all_trades if t.symbol == sym and t.r_multiple > 0)
            wr = 100.0 * wins / agg["trades"] if agg["trades"] else 0.0
            db.save_backtest("portfolio_swing", sym, net_profit=agg["pnl"], max_drawdown=result.max_drawdown_pct,
                             num_trades=agg["trades"], win_rate=wr, risk_pct=risk_pct)
    return result
