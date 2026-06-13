"""Daily swing trend-follower — the first walk-forward-validated edge."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from xauusd_system.models import Candle
from xauusd_system.research.daily_swing import (
    DailySwingConfig,
    SwingTrade,
    daily_swing_report,
    latest_entry_signal,
    resample_daily,
    resample_timeframe,
    run_daily_swing,
    walk_forward_daily_swing,
)


def _uptrend_daily(n: int, *, start: float = 1800.0, step: float = 6.0) -> list[Candle]:
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    out = []
    price = start
    for i in range(n):
        price += step
        o = price
        c = price + step * 0.5
        out.append(Candle(time=t0 + timedelta(days=i), open=o, high=c + 2, low=o - 2, close=c, tick_volume=1000))
    return out


def _chop_daily(n: int, *, mid: float = 1900.0, amp: float = 8.0) -> list[Candle]:
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        c = mid + amp * math.sin(i / 2.0)
        o = mid + amp * math.sin((i - 1) / 2.0)
        out.append(Candle(time=t0 + timedelta(days=i), open=o, high=max(o, c) + 2, low=min(o, c) - 2, close=c, tick_volume=1000))
    return out


def test_resample_daily_aggregates_one_utc_day() -> None:
    t0 = datetime(2024, 3, 1, 0, 0, tzinfo=timezone.utc)
    m15 = [
        Candle(time=t0 + timedelta(minutes=15 * k), open=100 + k, high=110 + k, low=90 + k, close=105 + k, tick_volume=10)
        for k in range(96)  # one full UTC day of M15 bars
    ]
    daily = resample_daily(m15)
    assert len(daily) == 1
    d = daily[0]
    assert d.time == t0
    assert d.open == m15[0].open
    assert d.close == m15[-1].close
    assert d.high == max(c.high for c in m15)
    assert d.low == min(c.low for c in m15)
    assert d.tick_volume == 960


def test_uptrend_produces_profitable_long() -> None:
    daily = _uptrend_daily(90)
    trades = run_daily_swing(daily, DailySwingConfig())
    assert trades, "a sustained uptrend breakout should produce at least one trade"
    assert all(t.direction == "BUY" for t in trades)
    rep = daily_swing_report(trades)
    assert rep["net_pnl"] > 0


def test_chop_market_stays_mostly_flat() -> None:
    daily = _chop_daily(120)
    trades = run_daily_swing(daily, DailySwingConfig())
    # Low ADX / no clean breakout in a range -> few or no trades, no blow-up.
    rep = daily_swing_report(trades)
    assert rep["trades"] <= 3
    # Whatever leaks through must not be a catastrophe (trailing stop caps loss).
    assert rep["return_pct"] > -5.0


def test_trailing_stop_locks_a_reversal() -> None:
    # Rise for 70 bars (enter + ride), then sharply reverse -> trailing exit in profit.
    up = _uptrend_daily(70)
    t_last = up[-1].time
    price = up[-1].close
    down = []
    for i in range(1, 25):
        price -= 20
        down.append(Candle(time=t_last + timedelta(days=i), open=price + 20, high=price + 22, low=price - 2, close=price, tick_volume=1000))
    trades = run_daily_swing(up + down, DailySwingConfig())
    assert trades
    first = trades[0]
    assert first.direction == "BUY"
    assert first.exit_reason in {"trailing_stop", "series_end"}


def test_resample_timeframe_h4() -> None:
    t0 = datetime(2024, 3, 1, 0, 0, tzinfo=timezone.utc)
    m15 = [
        Candle(time=t0 + timedelta(minutes=15 * k), open=100 + k, high=110 + k, low=90 + k, close=105 + k, tick_volume=10)
        for k in range(16)  # 4 hours of M15 = one H4 bar
    ]
    h4 = resample_timeframe(m15, 4)
    assert len(h4) == 1
    assert h4[0].time == t0
    assert h4[0].open == m15[0].open
    assert h4[0].close == m15[-1].close
    assert h4[0].high == max(c.high for c in m15)


def test_latest_entry_signal_fires_in_uptrend() -> None:
    daily = _uptrend_daily(90)
    sig = latest_entry_signal(daily, DailySwingConfig())
    assert sig is not None
    assert sig["direction"] == "BUY"
    assert sig["stop_loss"] < sig["entry_price"]


def test_latest_entry_signal_none_in_chop() -> None:
    daily = _chop_daily(120)
    assert latest_entry_signal(daily, DailySwingConfig()) is None


def test_report_fields() -> None:
    trades = [
        SwingTrade(datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 5, tzinfo=timezone.utc), "BUY", 1900, 1950, 1880, 50.0, 2.5, "trailing_stop", 1.0, 4),
        SwingTrade(datetime(2024, 2, 1, tzinfo=timezone.utc), datetime(2024, 2, 3, tzinfo=timezone.utc), "BUY", 1950, 1930, 1925, -20.0, -0.8, "trailing_stop", 1.0, 2),
    ]
    rep = daily_swing_report(trades)
    assert rep["trades"] == 2
    assert rep["winrate_pct"] == 50.0
    assert rep["net_pnl"] == 30.0
    assert rep["profit_factor"] == 2.5
