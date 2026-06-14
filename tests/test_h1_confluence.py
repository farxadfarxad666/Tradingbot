"""H1 confluence strategy — signal + trader."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from xauusd_system.models import Candle
from xauusd_system.research.h1_confluence import (
    H1ConfluenceTrader,
    _round_levels,
    latest_h1_confluence_signal,
)

_BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_round_levels() -> None:
    lv = _round_levels(4212.0, 25.0)
    assert lv == [4200.0, 4225.0, 4225.0] or 4200.0 in lv  # nearest-25 neighbourhood
    assert all(abs(x % 25) < 1e-6 for x in lv)


def test_signal_none_on_short_history() -> None:
    bars = [Candle(time=_BASE + timedelta(minutes=15 * i), open=2000, high=2001, low=1999, close=2000)
            for i in range(50)]
    assert latest_h1_confluence_signal(bars) is None


def test_trader_opens_and_targets(tmp_path) -> None:
    tr = H1ConfluenceTrader(risk_pct=0.005, balance=50_000.0, state_path=tmp_path / "h1.json")
    # Inject a BUY signal directly, then feed M15 bars that hit the target.
    sig = {"direction": "BUY", "entry_price": 4200.0, "stop_loss": 4185.0,
           "take_profit": 4230.0, "atr": 10.0, "bar_time": _BASE.isoformat()}
    tr._open(sig, [])
    assert tr.state.open_position is not None
    bars = [Candle(time=_BASE + timedelta(minutes=15), open=4200, high=4235, low=4199, close=4232)]
    tr._manage(bars, [])
    assert tr.state.open_position is None
    assert tr.state.closed[-1]["reason"] == "target"
    assert tr.state.closed[-1]["pnl"] > 0


def test_trader_stop_loss(tmp_path) -> None:
    tr = H1ConfluenceTrader(risk_pct=0.005, balance=50_000.0, state_path=tmp_path / "h1.json")
    sig = {"direction": "BUY", "entry_price": 4200.0, "stop_loss": 4185.0,
           "take_profit": 4230.0, "atr": 10.0, "bar_time": _BASE.isoformat()}
    tr._open(sig, [])
    bars = [Candle(time=_BASE + timedelta(minutes=15), open=4200, high=4201, low=4180, close=4184)]
    tr._manage(bars, [])
    assert tr.state.open_position is None
    assert tr.state.closed[-1]["reason"] == "stop"
    assert tr.state.closed[-1]["pnl"] < 0
