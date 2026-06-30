"""Daily swing trend-follower — the first walk-forward-validated edge.

Discovered after every M15 rule-based family (mean-reversion, consensus,
intraday trend) lost money to the ~48-point spread. On the DAILY timeframe
gold's moves are hundreds-to-thousands of points, so the spread is
negligible, and a trend-follower with a wide ATR trailing stop captures the
big swings: 5/6 positive walk-forward windows after realistic costs.

Strategy: resample M15 -> daily; when the daily close breaks the N-day
extreme in the direction of the EMA-fast/EMA-slow trend (and ADX confirms a
trend), enter; protect with an ATR stop that trails the peak. Low frequency
(~0.5-0.7 trades/month) — the profit lives in rare large swings, so do NOT
force it to trade more.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.indicators import adx, atr, ema
from xauusd_system.models import Candle
from xauusd_system.research.cost_model import CostModelConfig, compute_trade_cost
from xauusd_system.research.dataset import load_price_csv


CONTRACT_SIZE = 100.0  # XAUUSD: 1 lot = 100 oz

# ADX warmup = how many `adx_period` multiples of bars are fed to adx(). At the current
# value 2 (2*period+1 bars) the DX series has exactly `period` points, so adx()'s outer
# Wilder-smoothing loop is EMPTY — ADX collapses to a plain mean of `period` DX values,
# biased ~1pt vs a fully-warmed ADX, which sits right on the `adx_min` entry gate
# (audit H6 2026-06-22). Raising this to ~5 converges ADX, BUT it changes which signals
# clear adx_min and therefore the VALIDATED edge — do NOT raise it without re-running the
# walk-forward and re-tuning adx_min. Pinned at 2 so backtest and live stay byte-identical
# to the validated configuration. Backtest (run_daily_swing) and live (latest_entry_signal)
# both read this, so they can never diverge.
ADX_WARMUP_MULT = 2


@dataclass(frozen=True)
class DailySwingConfig:
    ema_fast: int = 20
    ema_slow: int = 50
    breakout_lookback: int = 20
    adx_min: float = 20.0
    adx_period: int = 14
    atr_period: int = 14
    stop_atr_mult: float = 2.0
    trail_atr_mult: float = 3.0
    both_directions: bool = True  # also short downtrend breakdowns
    # Entry archetype: "breakout" = close breaks the N-bar extreme in the
    # trend direction (few, strong entries); "pullback" = in an established
    # trend, enter when price retraces to EMA-fast and resumes (more entries,
    # same trend-following edge).
    entry_mode: str = "breakout"
    lot_size: float = 0.01
    initial_balance: float = 10_000.0


@dataclass(frozen=True)
class SwingTrade:
    entry_time: datetime
    exit_time: datetime
    direction: str  # "BUY" | "SELL"
    entry_price: float
    exit_price: float
    stop_loss: float
    pnl: float
    r_multiple: float
    exit_reason: str
    cost_usd: float
    bars_held: int


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def resample_timeframe(m15_candles: list[Candle], hours: int) -> list[Candle]:
    """Aggregate an M15 series into ``hours``-hour OHLCV candles, floored to a
    UTC-midnight grid (24 -> daily, 4 -> H4, 1 -> H1)."""
    step = hours * 3600
    by_bucket: dict = {}
    order: list = []
    for c in m15_candles:
        secs = int((c.time - _EPOCH).total_seconds())
        bucket = _EPOCH + timedelta(seconds=(secs // step) * step)
        if bucket not in by_bucket:
            by_bucket[bucket] = [c.open, c.high, c.low, c.close, int(c.tick_volume or 0)]
            order.append(bucket)
        else:
            d = by_bucket[bucket]
            d[1] = max(d[1], c.high)
            d[2] = min(d[2], c.low)
            d[3] = c.close
            d[4] += int(c.tick_volume or 0)
    return [
        Candle(time=b, open=v[0], high=v[1], low=v[2], close=v[3], tick_volume=v[4])
        for b, v in ((b, by_bucket[b]) for b in order)
    ]


def resample_daily(m15_candles: list[Candle]) -> list[Candle]:
    """Aggregate an M15 series into UTC-day OHLCV candles."""
    return resample_timeframe(m15_candles, 24)


def run_daily_swing(
    daily: list[Candle],
    config: DailySwingConfig | None = None,
    *,
    cost_config: CostModelConfig | None = None,
    seed: int = 42,
    from_date: str | None = None,
    to_date: str | None = None,
) -> list[SwingTrade]:
    """Run the strategy over a daily series and return realised trades."""
    cfg = config or DailySwingConfig()
    cost_cfg = cost_config or CostModelConfig()
    rng = random.Random(seed)
    closes = [c.close for c in daily]
    ema_fast = ema(closes, cfg.ema_fast)
    ema_slow = ema(closes, cfg.ema_slow)
    start = datetime.fromisoformat(from_date).replace(tzinfo=timezone.utc) if from_date else None
    end = datetime.fromisoformat(to_date).replace(tzinfo=timezone.utc) if to_date else None

    trades: list[SwingTrade] = []
    n = len(daily)
    warmup = max(cfg.ema_slow, cfg.breakout_lookback, cfg.adx_period + 1)
    i = warmup
    while i < n - 1:
        bar = daily[i]
        if (start and bar.time < start) or (end and bar.time >= end):
            i += 1
            continue
        if ema_slow[i] <= 0:
            i += 1
            continue
        adx_v = adx(daily[max(0, i - ADX_WARMUP_MULT * cfg.adx_period) : i + 1], cfg.adx_period)
        atr_v = atr(daily[max(0, i - 2 * cfg.atr_period) : i + 1], cfg.atr_period)
        if adx_v < cfg.adx_min or atr_v <= 0:
            i += 1
            continue
        window = daily[max(0, i - cfg.breakout_lookback) : i]
        prior_high = max((c.high for c in window), default=bar.high)
        prior_low = min((c.low for c in window), default=bar.low)
        uptrend = ema_fast[i] > ema_slow[i]
        ef = ema_fast[i]
        prev = daily[i - 1]
        direction = 0
        if cfg.entry_mode == "pullback":
            if uptrend and prev.low <= ef and bar.close > ef and bar.close > prev.close:
                direction = 1
            elif cfg.both_directions and (not uptrend) and prev.high >= ef and bar.close < ef and bar.close < prev.close:
                direction = -1
        else:  # breakout
            if uptrend and bar.close > prior_high:
                direction = 1
            elif cfg.both_directions and (not uptrend) and bar.close < prior_low:
                direction = -1
        if direction == 0:
            i += 1
            continue

        entry = bar.close
        stop = entry - direction * atr_v * cfg.stop_atr_mult
        peak = entry
        exit_price: float | None = None
        exit_i = None
        exit_reason = "trailing_stop"
        for j in range(i + 1, n):
            cj = daily[j]
            # NO intrabar look-ahead (audit H8): test the bar against the stop established
            # by PRIOR bars FIRST, then ratchet the stop with THIS bar's extreme for future
            # bars. The old order raised the stop using this bar's high and then tested this
            # bar's low against the just-raised level — booking an exit that only existed
            # because of a high we can't prove came before the low → optimistic R.
            if direction == 1:
                if cj.low <= stop:
                    exit_price, exit_i = stop, j
                    break
                peak = max(peak, cj.high)
                stop = max(stop, peak - atr_v * cfg.trail_atr_mult)
            else:
                if cj.high >= stop:
                    exit_price, exit_i = stop, j
                    break
                peak = min(peak, cj.low)
                stop = min(stop, peak + atr_v * cfg.trail_atr_mult)
        if exit_price is None:
            exit_i = n - 1
            exit_price = daily[exit_i].close
            exit_reason = "series_end"

        cost = compute_trade_cost(
            entry_time=bar.time, exit_time=daily[exit_i].time,
            direction="BUY" if direction == 1 else "SELL",
            lot_size=cfg.lot_size, config=cost_cfg, rng=rng,
        )
        gross = (exit_price - entry) * direction * CONTRACT_SIZE * cfg.lot_size
        pnl = gross - cost.total_cost_usd
        risk = abs(entry - (entry - direction * atr_v * cfg.stop_atr_mult)) * CONTRACT_SIZE * cfg.lot_size
        trades.append(
            SwingTrade(
                entry_time=bar.time, exit_time=daily[exit_i].time,
                direction="BUY" if direction == 1 else "SELL",
                entry_price=round(entry, 2), exit_price=round(exit_price, 2),
                stop_loss=round(entry - direction * atr_v * cfg.stop_atr_mult, 2),
                pnl=round(pnl, 2), r_multiple=round(pnl / risk, 3) if risk else 0.0,
                exit_reason=exit_reason, cost_usd=round(cost.total_cost_usd, 2),
                bars_held=exit_i - i,
            )
        )
        i = exit_i + 1
    return trades


def latest_entry_signal(candles: list[Candle], config: DailySwingConfig | None = None) -> dict | None:
    """Evaluate the entry rule on the most recent CLOSED bar (live use).

    Returns {direction, entry_price, stop_loss, adx, atr} if the latest bar is
    a fresh breakout-in-trend entry, else None. Position state is the caller's
    concern — this only answers 'is now an entry trigger for this brick'.
    """
    cfg = config or DailySwingConfig()
    warmup = max(cfg.ema_slow, cfg.breakout_lookback, cfg.adx_period + 1)
    if len(candles) <= warmup:
        return None
    closes = [c.close for c in candles]
    ema_fast = ema(closes, cfg.ema_fast)[-1]
    ema_slow = ema(closes, cfg.ema_slow)[-1]
    if ema_slow <= 0:
        return None
    adx_v = adx(candles[-(ADX_WARMUP_MULT * cfg.adx_period + 1) :], cfg.adx_period)
    atr_v = atr(candles[-(2 * cfg.atr_period + 1) :], cfg.atr_period)
    if adx_v < cfg.adx_min or atr_v <= 0:
        return None
    bar = candles[-1]
    prev = candles[-2]
    window = candles[-1 - cfg.breakout_lookback : -1]
    prior_high = max((c.high for c in window), default=bar.high)
    prior_low = min((c.low for c in window), default=bar.low)
    uptrend = ema_fast > ema_slow
    direction = 0
    if cfg.entry_mode == "pullback":
        if uptrend and prev.low <= ema_fast and bar.close > ema_fast and bar.close > prev.close:
            direction = 1
        elif cfg.both_directions and (not uptrend) and prev.high >= ema_fast and bar.close < ema_fast and bar.close < prev.close:
            direction = -1
    else:  # breakout
        if uptrend and bar.close > prior_high:
            direction = 1
        elif cfg.both_directions and (not uptrend) and bar.close < prior_low:
            direction = -1
    if direction == 0:
        return None
    return {
        "direction": "BUY" if direction == 1 else "SELL",
        "entry_price": round(bar.close, 2),
        "stop_loss": round(bar.close - direction * atr_v * cfg.stop_atr_mult, 2),
        "adx": round(adx_v, 1),
        "atr": round(atr_v, 2),
        "bar_time": bar.time.isoformat(),
    }


def daily_swing_report(trades: list[SwingTrade], initial_balance: float = 10_000.0) -> dict:
    n = len(trades)
    wins = [t for t in trades if t.pnl > 0]
    gross_win = sum(t.pnl for t in wins)
    gross_loss = -sum(t.pnl for t in trades if t.pnl < 0)
    net = sum(t.pnl for t in trades)
    pf = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    # Max drawdown over the equity curve.
    equity = initial_balance
    peak = initial_balance
    max_dd = 0.0
    for t in trades:
        equity += t.pnl
        peak = max(peak, equity)
        if peak:
            max_dd = max(max_dd, (peak - equity) / peak * 100.0)
    return {
        "trades": n,
        "winrate_pct": round(100.0 * len(wins) / n, 2) if n else 0.0,
        "profit_factor": round(pf, 3) if pf != float("inf") else "inf",
        "net_pnl": round(net, 2),
        "return_pct": round(100.0 * net / initial_balance, 3),
        "max_drawdown_pct": round(max_dd, 3),
        "avg_r_multiple": round(sum(t.r_multiple for t in trades) / n, 3) if n else 0.0,
    }


DEFAULT_WF_WINDOWS: list[tuple[str, str, str]] = [
    ("2023-04", "2023-04-01", "2023-10-01"),
    ("2023-10", "2023-10-01", "2024-04-01"),
    ("2024-04", "2024-04-01", "2024-10-01"),
    ("2024-10", "2024-10-01", "2025-04-01"),
    ("2025-04", "2025-04-01", "2025-10-01"),
    ("2025-10", "2025-10-01", "2026-04-01"),
]


def walk_forward_daily_swing(
    *,
    price_path: str | Path,
    config: DailySwingConfig | None = None,
    windows: list[tuple[str, str, str]] | None = None,
    seed: int = 42,
) -> dict:
    """Rolling out-of-sample walk-forward of the daily swing strategy.

    Daily resampling is parameter-free and the strategy fits nothing on a
    train slice, so every window is pure OOS — the schedule just slices the
    realised trades by entry date. Applies the spec green-light verdict.
    """
    cfg = config or DailySwingConfig()
    win = windows or DEFAULT_WF_WINDOWS
    daily = resample_daily(load_price_csv(price_path))
    rows: list[dict] = []
    positive = 0
    for name, a, b in win:
        trades = run_daily_swing(daily, cfg, seed=seed, from_date=a, to_date=b)
        rep = daily_swing_report(trades, cfg.initial_balance)
        if rep["net_pnl"] > 0:
            positive += 1
            verdict = "pass" if (rep["profit_factor"] == "inf" or float(rep["profit_factor"]) >= 1.1) else "marginal"
        else:
            verdict = "fail"
        rows.append({"window": [a, b], "label": name, "verdict": verdict, **rep})

    total = len(win)
    if positive >= total and total > 0:
        green = "all_positive_ftmo_simulation"
    elif positive >= 5:
        green = "controlled_live_micro_pilot"
    elif positive >= 3:
        green = "green_light_paper_trading"
    else:
        green = "close_experiment_seek_new_approach"
    return {
        "status": "daily-swing-walk-forward-ready",
        "contract_version": "daily-swing.v1",
        "config": {
            "ema_fast": cfg.ema_fast, "ema_slow": cfg.ema_slow,
            "breakout_lookback": cfg.breakout_lookback, "adx_min": cfg.adx_min,
            "stop_atr_mult": cfg.stop_atr_mult, "trail_atr_mult": cfg.trail_atr_mult,
            "both_directions": cfg.both_directions,
        },
        "windows": rows,
        "aggregate": {
            "positive_windows": positive,
            "total_windows": total,
            "total_net_pnl": round(sum(float(r["net_pnl"]) for r in rows), 2),
            "green_light": green,
        },
    }


def save_daily_swing_report(summary: dict, path: str | Path = "artifacts/daily_swing_walkforward.json") -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
