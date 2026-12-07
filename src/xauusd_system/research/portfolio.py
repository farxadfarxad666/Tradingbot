"""Multi-instrument trend portfolio — the diversification layer."""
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

DEFAULT_SYMBOLS = ["GOLD", "BTCUSD", "NATGAS", "JP225"]

PER_TRADE_RISK_PCT = 0.006
DEFAULT_RISK_PCT = PER_TRADE_RISK_PCT

RISK_SIZING_PROVENANCE = {
    "per_trade_risk_pct": 0.0012,
    "chosen_date": "2026-07-11",
    "basis": ("survive-all-history sweep under the prop STATIC −10% floor (causal backtest "
              "after the 2026-07-11 look-ahead fix, ×3.5 realistic cost, conviction cap 4): "
              "0.12% is the largest size whose worst 2022-2026 trough stays clear of the floor"),
    "data_window": "2022-2026 (DB span — a FAVORABLE gold/BTC trend regime, not full cycle)",
    "expected_real_dd_pct": 8.6,
    "annual_dd_limit_pct": 10.0,
    "dd_by_size_pct": {0.08: 5.8, 0.10: 7.2, 0.12: 8.6, 0.15: 10.6},
    "dd_metric": ("worst trough BELOW START over the full 2022-2026 one-account run "
                  "(STATIC prop floor, month-end granularity) — NOT annual-reset"),
    "honest_caveat": (
        "8.6% is the worst trough of the whole 2022-2026 run at 0.12% (static-floor framing); "
        "the live de-risk cut (×0.4 below −5%) is NOT modelled and only adds margin. The DB "
        "window is the single most favorable 4-yr slice in 12 years: on the full 11.6yr daily "
        "history GOLD makes only ~+1.5R/yr and this strategy BLEEDS in a multi-year chop. "
        "~14%/yr backtest at 0.12% is a trend-regime artifact, NOT a forward guarantee — honest "
        "forward expectation ~6-8%/yr and ~0/negative in a chop year. Size + conviction cap 4 "
        "were selected 2026-07-11 on the causal (look-ahead-fixed) pipeline; 0.15% breaches the "
        "static floor in 2022, which is why 0.12% is the ceiling. The forward edge is still "
        "UNPROVEN — zero closed trades on the current account (tracked since 2026-07-09)."),
    "honest_forward_cagr_pct": "6-8 (conservative) / ~0 or negative (chop)",
    "return_cagr_pct": 14.0,
    "owner_confirmed": "2026-07-11",
    "exit_model": "no intrabar look-ahead (H8) + causal hierarchy/conviction (2026-07-11)",
}

MAX_CONCURRENT = 18
MAX_PER_SYMBOL = 4
TOTAL_RISK_BUDGET = round(PER_TRADE_RISK_PCT * MAX_CONCURRENT, 4)
DEFAULT_SPREAD_PCT = {
    "GOLD": 0.00015, "BTCUSD": 0.0005, "SP500": 0.0002, "SILVER": 0.0003,
    "NAS100": 0.0002, "NATGAS": 0.0006, "JP225": 0.0002,
}

ROUNDTRIP_COST_MULT = 1.0


CONVICTION_DIV = {2: 1.82, 3: 2.32, 4: 2.50}


def conviction_mult(conviction: int, cap: int = 3) -> float:
    """Risk multiplier for a trade with `conviction` aligned positions (incl. itself),"""
    cap = int(cap)
    if cap <= 1:
        return 1.0
    div = CONVICTION_DIV.get(cap, max(1.0, cap * 0.77))
    return min(max(1, int(conviction)), cap) / div


def transaction_cost_r(symbol: str, entry_price: float, stop_dist: float,
                       spread_pct: float | None = None) -> float:
    """Round-trip transaction cost (spread + slippage + commission) as an R-multiple"""
    if stop_dist <= 0:
        return 0.0
    one_way = DEFAULT_SPREAD_PCT.get(symbol, 0.0003) if spread_pct is None else spread_pct
    return ROUNDTRIP_COST_MULT * one_way * entry_price / stop_dist

PORTFOLIO_LIBRARY = list(SENSITIVE_LIBRARY) + [
    Brick("h1_swing", 1, DailySwingConfig(breakout_lookback=24, trail_atr_mult=5.0, adx_min=25, both_directions=True)),
]


_SENIOR = {"daily_swing": "D1", "h4_swing": "H4", "h2_swing": "H2"}

_TF_HOURS = {"D1": 24, "H4": 4, "H2": 2, "H1": 1}


def _avail(t: "PortfolioTrade") -> datetime:
    """Moment the trade's entry signal became knowable (its entry bar's close)."""
    return t.entry_time + timedelta(hours=_TF_HOURS.get(t.timeframe, 1))


@dataclass
class PortfolioTrade:
    symbol: str
    direction: str
    exit_time: datetime
    r_multiple: float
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
    """Run the swing system on one instrument; return trades as R-multiples."""
    m15 = candles_provider(symbol, "M15")
    if len(m15) < 5000:
        return []
    spread = DEFAULT_SPREAD_PCT.get(symbol, 0.0003) if spread_pct is None else spread_pct
    regime_ok = _regime_ok_fn(m15)
    pairs = run_ensemble(m15, bricks or PORTFOLIO_LIBRARY, from_date=m15[0].time.date().isoformat(), to_date=m15[-1].time.date().isoformat())
    senior: list[PortfolioTrade] = []
    h1: list[tuple] = []
    for brick_name, t in pairs:
        if not regime_ok(t.entry_time, t.direction):
            continue
        d = 1 if t.direction == "BUY" else -1
        stop_dist = abs(t.entry_price - t.stop_loss)
        if stop_dist <= 0:
            continue
        r = (t.exit_price - t.entry_price) * d / stop_dist
        r -= transaction_cost_r(symbol, t.entry_price, stop_dist, spread)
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

    intervals = sorted((_avail(s), s.exit_time, s.direction) for s in senior if s.entry_time)
    starts = [iv[0] for iv in intervals]

    def senior_active(query: datetime, direction: str) -> bool:
        idx = bisect_right(starts, query)
        for s, e, dr in reversed(intervals[:idx]):
            if e > query and dr == direction:
                return True
        return False

    kept_h1 = [pt for _, pt in h1 if senior_active(_avail(pt), pt.direction)]
    return senior + kept_h1


def _conviction_weights(trades: list[PortfolioTrade], cap: int) -> dict:
    """Per-trade conviction weight (multi-TF alignment) — same causal rule the live"""
    by_sym: dict = defaultdict(list)
    for t in trades:
        if t.entry_time and t.exit_time:
            by_sym[t.symbol].append(t)
    w: dict = {}
    for ts in by_sym.values():
        for t in ts:
            ta = _avail(t)
            conv = sum(1 for u in ts if u.direction == t.direction
                       and _avail(u) <= ta and u.exit_time > ta)
            w[id(t)] = conviction_mult(conv, cap)
    return w


def simulate_portfolio(trades: list[PortfolioTrade], *, risk_pct: float = DEFAULT_RISK_PCT,
                       balance: float = 50_000.0, daily_stop_pct: float = 0.05,
                       total_stop_pct: float = 0.10, conviction_cap: int = 0) -> PortfolioResult:
    """Combine trades on a shared balance — each risks `risk_pct` of equity."""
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
    conv_w = _conviction_weights(trades, conviction_cap) if conviction_cap and conviction_cap > 1 else None
    for t in sorted(trades, key=lambda x: x.exit_time):
        day = t.exit_time.date()
        if day != cur_day:
            cur_day = day
            day_pnl = 0.0
        dd = (peak - bal) / peak
        halted = dd >= total_stop_pct
        if halted or day_pnl <= -daily_stop_pct * bal:
            continue
        w = conv_w[id(t)] if conv_w else 1.0
        pnl = bal * risk_pct * w * t.r_multiple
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
                  candles_provider=db.load_ohlc, persist: bool = False, hierarchy: bool = True,
                  conviction_cap: int = 0) -> PortfolioResult:
    syms = symbols or DEFAULT_SYMBOLS
    all_trades: list[PortfolioTrade] = []
    for s in syms:
        all_trades += instrument_trades(s, candles_provider=candles_provider, hierarchy=hierarchy)
    result = simulate_portfolio(all_trades, risk_pct=risk_pct, balance=balance, conviction_cap=conviction_cap)
    if persist:
        for sym, agg in result.per_symbol.items():
            wins = sum(1 for t in all_trades if t.symbol == sym and t.r_multiple > 0)
            wr = 100.0 * wins / agg["trades"] if agg["trades"] else 0.0
            db.save_backtest("portfolio_swing", sym, net_profit=agg["pnl"], max_drawdown=result.max_drawdown_pct,
                             num_trades=agg["trades"], win_rate=wr, risk_pct=risk_pct)
    return result
