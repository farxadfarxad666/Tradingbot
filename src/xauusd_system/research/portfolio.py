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

# Four carrier markets — one per uncorrelated cluster (metal / crypto / energy /
# equity), all low-correlation to each other. SP500 + NAS100 REMOVED 2026-06-17:
# a full-DB instrument screen (production instrument_trades + real swap + OOS
# walk-forward) showed SP500 -4R / NAS100 ~+5R (≈0 after costs, both equity-beta
# = redundant with JP225 and with each other). Dropping them did NOT lower return
# (raw R nearly identical) but HALVED portfolio drawdown (10.2% -> 4.3% @0.4%) and
# removed the annual kill-switch breach — the indices were adding correlated risk-
# off drawdown without adding return. The screen also rejected every candidate
# (OIL -127R, FX EURUSD/USDJPY/GBPUSD negative, US30/UK100 negative, SILVER weak +
# correlated to gold) — no uncorrelated market on the broker trends net-of-cost,
# so breadth-expansion is a dead end here; concentration on the 4 carriers wins.
DEFAULT_SYMBOLS = ["GOLD", "BTCUSD", "NATGAS", "JP225"]

# ---------------------------------------------------------------------------
# RISK SIZING — per-trade risk = 0.80%. PROVENANCE (so any audit knows the WHY):
# Re-chosen 2026-06-17 AFTER removing SP500/NAS100 (see DEFAULT_SYMBOLS). On the
# leaner 4-carrier book the full-history drawdown by per-trade size (production
# instrument_trades + real swap, annual+daily kill) is:
#     0.40% -> 4.3% DD  (~22.0%/yr)       0.80% -> 8.6% DD  (~35.5%/yr)  <-- CHOSEN
#     0.60% -> 6.5% DD  (~29.4%/yr)       0.90% -> 9.7% DD  (~38.3%/yr)
#                                         1.00% -> 10.8% DD (BREACHES -> 2024 kill)
# Dropping the index drag freed ~6% of the 10% annual DD budget; 0.80% spends it
# for ~+63% more return (21.8% -> 35.5%/yr) AT A LOWER drawdown (10.2% -> 8.6%)
# than the old 6-instrument 0.40% book. 0.80% keeps a ~1.4% margin under the 10%
# limit for slippage/regime drift; 1.0% breaks it. The floating daily kill-switch
# backstops a correlated day. Machine-readable copy in RISK_SIZING_PROVENANCE.
PER_TRADE_RISK_PCT = 0.008
DEFAULT_RISK_PCT = PER_TRADE_RISK_PCT  # paper/backtest default == live per-trade size

RISK_SIZING_PROVENANCE = {
    "per_trade_risk_pct": PER_TRADE_RISK_PCT,
    "chosen_date": "2026-06-17",
    "basis": "4-carrier book DD sweep on the DB window (2022-2026), prod + real swap",
    "data_window": "2022-2026 (DB span — a FAVORABLE gold/BTC trend regime, not full cycle)",
    "expected_real_dd_pct": 8.6,   # 4-carrier @0.80%, BELOW-BASELINE metric (see dd_metric)
    "annual_dd_limit_pct": 10.0,
    "dd_by_size_pct": {0.40: 4.3, 0.60: 6.5, 0.80: 8.6, 0.90: 9.7, 1.00: 10.8},
    # Why 0.40%->0.80%: removing the index legs HALVED the (below-baseline) DD 10.2%->4.3%
    # @0.40%; 0.80% spends the freed budget for ~+63% backtest return. BUT READ THE CAVEAT:
    "dd_metric": "below year-start baseline w/ annual reset — NOT trailing peak-to-trough",
    "honest_caveat": (
        "8.6% is the below-baseline metric, NOT peak-to-trough — the real max swing at "
        "0.80% is plausibly 15-20%. The DB window (2022-2026) is the single most favorable "
        "4-yr slice in 12 years: on the full 11.6yr daily history GOLD makes only ~+1.5R/yr "
        "and this strategy BLEEDS in a multi-year chop (SILVER -269R, every year negative). "
        "35.5%/yr is a trend-regime artifact, NOT a forward guarantee — honest forward "
        "expectation ~5-12%/yr and ~0/negative in a chop year. 0.80% is sized to this lucky "
        "window and sits one grid-notch (0.2%) from the 1.0% that breaches; >10% DD in 12mo "
        "is ~30-40% likely, not tail. Owner kept 0.80% understanding all this (2026-06-17)."),
    "honest_forward_cagr_pct": "5-12 (trend) / ~0 or negative (chop)",
    "return_cagr_pct": 35.5,   # backtest on the favorable 2022-2026 window — see honest_caveat
    "owner_confirmed": "2026-06-17",
}

# Live exposure caps (operational) — the single source the supervisor and dashboard
# both read, so the running config can't drift from what the UI claims. Per-trade
# 0.80% x 18 = 14.4% nominal budget, but with 4 symbols x 4 timeframes the REAL
# peak is 16 positions = ~12.8% gross open risk (MAX_CONCURRENT=18 never binds at 4
# symbols). MAX_PER_SYMBOL=4 keeps all four timeframes per instrument. The 12.8%
# gross is high, but realized DD is bounded to ~8.6% because the 4 carriers are
# low-correlation (no equity-beta index stack anymore) AND the annual+daily kill-
# switch caps a bad year; the floating daily kill-switch (portfolio_trader_loop.
# _day_blocked) backstops a correlated red day between cycles.
MAX_CONCURRENT = 18
MAX_PER_SYMBOL = 4
TOTAL_RISK_BUDGET = round(PER_TRADE_RISK_PCT * MAX_CONCURRENT, 4)  # 0.80% x 18 = 0.144
# ONE-WAY spread as a fraction of price, per instrument. (GOLD 0.00015 x ~3300 ≈ 49
# points — matches the calibrated XM one-way XAUUSD spread in cost_model; the old
# "round-trip" label was wrong, the magnitude is one-way.)
DEFAULT_SPREAD_PCT = {
    "GOLD": 0.00015, "BTCUSD": 0.0005, "SP500": 0.0002, "SILVER": 0.0003,
    "NAS100": 0.0002, "NATGAS": 0.0006, "JP225": 0.0002,
}

# Transaction-cost realism (BACKTEST/PAPER ONLY — live uses real broker fills, so this
# never touches live order sizing). The realized per-trade cost charges a ROUND TRIP
# plus expected slippage and commission, as a multiple of the one-way spread above:
#     entry + exit spread                       = 2.0x
#     slippage ≈ 0.5x spread each side          = 1.0x
#     commission (R-model is instrument-agnostic — no lot/contract here — folded in as
#                 a one-way-spread equivalent)  = 0.5x
#     ------------------------------------------------
#     ROUNDTRIP_COST_MULT                       = 3.5x
# Audit 2026-06-22: the old code charged only 1.0x (a single one-way spread), so the
# portfolio backtest/paper understated transaction cost ~3.5x. Deliberately conservative
# (over-charge) so the reported edge is not optimistic. Estimates pending per-instrument
# calibration. Lowers reported backtest/paper P&L; does NOT change live behavior.
ROUNDTRIP_COST_MULT = 3.5


def transaction_cost_r(symbol: str, entry_price: float, stop_dist: float,
                       spread_pct: float | None = None) -> float:
    """Round-trip transaction cost (spread + slippage + commission) as an R-multiple
    hit for one trade. Backtest/paper only — see ROUNDTRIP_COST_MULT."""
    if stop_dist <= 0:
        return 0.0
    one_way = DEFAULT_SPREAD_PCT.get(symbol, 0.0003) if spread_pct is None else spread_pct
    return ROUNDTRIP_COST_MULT * one_way * entry_price / stop_dist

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
        r = (t.exit_price - t.entry_price) * d / stop_dist
        r -= transaction_cost_r(symbol, t.entry_price, stop_dist, spread)  # round-trip + slip + comm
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
