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

# Six trend markets (owner's choice). NOTE: SP500/NAS100 are the weak legs after
# real swap (long-only in a bull + negative long-swap -> ~0R), but kept for breadth
# of entries / diversification; gold/BTC/NATGAS/JP225 carry the book. Oil/UK100/FX
# screened out (no trend edge after costs). Crypto kept to BTC only (don't over-
# concentrate the book in one correlated cluster).
DEFAULT_SYMBOLS = ["GOLD", "BTCUSD", "SP500", "NAS100", "NATGAS", "JP225"]

# ---------------------------------------------------------------------------
# RISK SIZING — per-trade risk = 0.40%. PROVENANCE (so any audit knows the WHY):
# Chosen 2026-06-15 on the LAST-12-MONTHS real drawdown — the owner's "risk is
# measured per year" rule, NOT the full multi-year history. Over the trailing
# year (2025-06-16..2026-06-16, 378 trades, with real swap) the real
# peak-to-trough drawdown by per-trade size was:
#     0.20% -> 5.4% DD  (+$20k/yr)        0.50% -> 9.9%  DD (+$50k/yr)
#     0.30% -> 7.2% DD  (+$30k/yr)        0.60% -> 10.9% DD (breaches 10%)
#     0.40% -> 8.7% DD  (+$40k/yr)  <-- CHOSEN
# 0.40% uses most of the 10% annual kill-switch budget while leaving headroom for
# slippage / regime drift. A chop year (e.g. 2022) is capped near -10% by the
# annual-reset kill-switch (see portfolio_trader_loop); a trend year sizes to
# ~+$40k. Machine-readable copy in RISK_SIZING_PROVENANCE below — the live trader,
# the /backtest report and the dashboard all source 0.40% from PER_TRADE_RISK_PCT
# so the number and its rationale never drift apart.
PER_TRADE_RISK_PCT = 0.004
DEFAULT_RISK_PCT = PER_TRADE_RISK_PCT  # paper/backtest default == live per-trade size

RISK_SIZING_PROVENANCE = {
    "per_trade_risk_pct": PER_TRADE_RISK_PCT,
    "chosen_date": "2026-06-15",
    "basis": "last-12-months real drawdown (annual-risk rule, not full history)",
    "data_window": "2025-06-16..2026-06-16",
    "expected_real_dd_pct": 8.7,   # trailing-12mo basis (flattered by the rolling peak)
    "annual_dd_limit_pct": 10.0,
    "dd_by_size_pct": {0.20: 5.4, 0.30: 7.2, 0.40: 8.7, 0.50: 9.9, 0.60: 10.9},
    # Honest caveat for audits: measured STANDALONE over the last 6mo (from $50k flat)
    # the real DD at 0.40% is ~12.1% — ABOVE the 10% line. The 8.7% above is the
    # trailing-12mo figure, smaller only because the peak balance had already grown.
    # Owner confirmed 0.40% on 2026-06-15 with this understood: it leans on the
    # annual-reset kill-switch to cap a chop year near -10%.
    "standalone_6mo_dd_pct": 12.1,
    "owner_confirmed": "2026-06-15",
}

# Live exposure caps (operational) — the single source the supervisor and dashboard
# both read, so the running config can't drift from what the UI claims. Per-trade
# 0.40% x 18 concurrent = 7.2% total risk budget (the binding TOTAL-open-risk limit).
# MAX_PER_SYMBOL=4 (all four timeframes per instrument): the cap study 2026-06-16
# found 3/symbol silently dropped the 4th-TF leg, halving the book (11.9%->22.0%/yr
# at the SAME realized DD). MAX_CONCURRENT=18 + the 7.2% budget still cap TOTAL open
# risk (peak stays ~18 positions / 7.2% — unchanged), so 4/symbol only improves the
# COMPOSITION of the book, it does NOT raise total exposure. The floating daily
# kill-switch (portfolio_trader_loop._day_blocked) backstops a correlated red day.
MAX_CONCURRENT = 18
MAX_PER_SYMBOL = 4
TOTAL_RISK_BUDGET = round(PER_TRADE_RISK_PCT * MAX_CONCURRENT, 4)  # 0.072
# Rough round-trip spread as a fraction of price, per instrument.
DEFAULT_SPREAD_PCT = {
    "GOLD": 0.00015, "BTCUSD": 0.0005, "SP500": 0.0002, "SILVER": 0.0003,
    "NAS100": 0.0002, "NATGAS": 0.0006, "JP225": 0.0002,
}

# Portfolio trades FOUR timeframes: the sensitive D1/H4/H2 set + an H1 breakout
# brick. Adding H1 RAISES net profit (3-instrument backtest +$149k -> +$259k
# @0.5%, DD 12.6% -> 16.5%, still <20%) — more uncorrelated source bars, NOT
# signal filtering, is what grows a trend book. (Filtering by ADX strength cut
# profit ~75%; weak-trend early entries carry the asymmetry.)
PORTFOLIO_LIBRARY = list(SENSITIVE_LIBRARY) + [
    Brick("h1_swing", 1, DailySwingConfig(breakout_lookback=24, trail_atr_mult=5.0, adx_min=25, both_directions=True)),
]


_SENIOR = {"daily_swing": "D1", "h4_swing": "H4", "h2_swing": "H2"}


@dataclass
class PortfolioTrade:
    symbol: str
    direction: str
    exit_time: datetime
    r_multiple: float  # P&L in units of risked capital (after spread)
    timeframe: str = ""
    entry_time: datetime | None = None


@dataclass
class PortfolioResult:
    net_profit: float
    max_drawdown_pct: float
    final_balance: float
    monthly: dict
    per_symbol: dict
    trades: list = field(default_factory=list)
    per_timeframe: dict = field(default_factory=dict)
    max_daily_loss_pct: float = 0.0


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
                      bricks=None, hierarchy: bool = True, swap_table=None) -> list[PortfolioTrade]:
    """Run the swing system on one instrument; return trades as R-multiples.

    Timeframe hierarchy (hierarchy=True): D1 > H4 > H2 lead; H1 is taken ONLY
    when a senior brick is already in a position in the SAME direction (H1
    reinforces a multi-timeframe-aligned trend instead of trading the noisy
    gaps). Backtest: this lifts H1 from +$1.7k (free) to +$3.9k and the book to
    +$17.7k/6mo at lower drawdown — vs H1-in-gaps which LOSES (idle = no trend)."""
    m15 = candles_provider(symbol, "M15")
    if len(m15) < 5000:
        return []
    spread = DEFAULT_SPREAD_PCT.get(symbol, 0.0003) if spread_pct is None else spread_pct
    regime_ok = _regime_ok_fn(m15)
    pairs = run_ensemble(m15, bricks or PORTFOLIO_LIBRARY, from_date=m15[0].time.date().isoformat(), to_date=m15[-1].time.date().isoformat())
    senior: list[PortfolioTrade] = []
    h1: list[tuple] = []  # (entry_time, PortfolioTrade)
    for brick_name, t in pairs:
        if not regime_ok(t.entry_time, t.direction):
            continue
        d = 1 if t.direction == "BUY" else -1
        stop_dist = abs(t.entry_price - t.stop_loss)
        if stop_dist <= 0:
            continue
        r = (t.exit_price - t.entry_price) * d / stop_dist - spread * t.entry_price / stop_dist
        if swap_table and symbol in swap_table:
            from xauusd_system.research.portfolio_costs import swap_r as _swap_r
            r += _swap_r(swap_table[symbol], t.direction, t.entry_time, t.exit_time, stop_dist)
        tf = _SENIOR.get(brick_name, "H1")
        pt = PortfolioTrade(symbol=symbol, direction=t.direction, exit_time=t.exit_time,
                            r_multiple=r, timeframe=tf, entry_time=t.entry_time)
        if tf == "H1":
            h1.append((t.entry_time, pt))
        else:
            senior.append(pt)

    if not hierarchy:
        return senior + [pt for _, pt in h1]

    # H1 confirms a senior trend: keep an H1 entry only if a senior trade is
    # active (entry <= H1 entry <= exit) in the same direction at that moment.
    intervals = sorted((s.entry_time, s.exit_time, s.direction) for s in senior if s.entry_time)
    starts = [iv[0] for iv in intervals]

    def senior_active(ts: datetime, direction: str) -> bool:
        idx = bisect_right(starts, ts)
        for s, e, dr in reversed(intervals[:idx]):
            if e >= ts and dr == direction:
                return True
        return False

    kept_h1 = [pt for ts, pt in h1 if senior_active(ts, pt.direction)]
    return senior + kept_h1


def simulate_portfolio(trades: list[PortfolioTrade], *, risk_pct: float = DEFAULT_RISK_PCT,
                       balance: float = 50_000.0, daily_stop_pct: float = 0.05,
                       total_stop_pct: float = 0.10) -> PortfolioResult:
    """Combine trades on a shared balance — each risks `risk_pct` of equity.

    Risk control (prop-style kill-switches):
      - daily_stop_pct: once the day's loss reaches this fraction of equity, no
        further trades open that day.
      - total_stop_pct: trading halts while the drawdown from the peak exceeds
        this fraction (the prop max-drawdown guard), resuming once recovered.
    """
    bal = balance
    peak = bal
    mdd = 0.0
    max_day_loss = 0.0
    monthly: dict = defaultdict(float)
    per_tf: dict = defaultdict(float)
    per_symbol: dict = defaultdict(lambda: {"pnl": 0.0, "trades": 0})
    day_pnl = 0.0
    cur_day = None
    halted = False
    for t in sorted(trades, key=lambda x: x.exit_time):
        day = t.exit_time.date()
        if day != cur_day:
            cur_day = day
            day_pnl = 0.0
        dd = (peak - bal) / peak
        halted = dd >= total_stop_pct  # total-drawdown guard
        if halted or day_pnl <= -daily_stop_pct * bal:
            continue
        pnl = bal * risk_pct * t.r_multiple
        bal += pnl
        day_pnl += pnl
        peak = max(peak, bal)
        mdd = max(mdd, (peak - bal) / peak * 100.0)
        if day_pnl < 0:
            max_day_loss = max(max_day_loss, -day_pnl / bal * 100.0)
        monthly[t.exit_time.strftime("%Y-%m")] += pnl
        per_tf[t.timeframe or "?"] += pnl
        per_symbol[t.symbol]["pnl"] += pnl
        per_symbol[t.symbol]["trades"] += 1
    res = PortfolioResult(
        net_profit=round(bal - balance, 2), max_drawdown_pct=round(mdd, 2), final_balance=round(bal, 2),
        monthly=dict(monthly), per_symbol={k: v for k, v in per_symbol.items()}, trades=trades,
    )
    res.per_timeframe = {k: round(v, 2) for k, v in per_tf.items()}
    res.max_daily_loss_pct = round(max_day_loss, 2)
    return res


def run_portfolio(symbols: list[str] | None = None, *, risk_pct: float = DEFAULT_RISK_PCT, balance: float = 50_000.0,
                  candles_provider=db.load_ohlc, persist: bool = False, hierarchy: bool = True) -> PortfolioResult:
    syms = symbols or DEFAULT_SYMBOLS
    all_trades: list[PortfolioTrade] = []
    for s in syms:
        all_trades += instrument_trades(s, candles_provider=candles_provider, hierarchy=hierarchy)
    result = simulate_portfolio(all_trades, risk_pct=risk_pct, balance=balance)
    if persist:
        for sym, agg in result.per_symbol.items():
            wins = sum(1 for t in all_trades if t.symbol == sym and t.r_multiple > 0)
            wr = 100.0 * wins / agg["trades"] if agg["trades"] else 0.0
            db.save_backtest("portfolio_swing", sym, net_profit=agg["pnl"], max_drawdown=result.max_drawdown_pct,
                             num_trades=agg["trades"], win_rate=wr, risk_pct=risk_pct)
    return result
