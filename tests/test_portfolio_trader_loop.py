"""Live portfolio trader — risk/hierarchy/kill-switch logic (no DB)."""
from __future__ import annotations
from datetime import datetime, timezone
from xauusd_system.research.portfolio_trader_loop import PortfolioLiveTrader


def _tr(tmp):
    return PortfolioLiveTrader(symbols=["GOLD"], risk_pct=0.01, balance=50_000.0, state_path=tmp / "s.json")


def test_close_r_multiple_sizing(tmp_path) -> None:
    tr = _tr(tmp_path)
    tr.state.positions["GOLD"] = {"daily_swing": {"direction": "BUY", "entry_price": 2000.0,
        "stop0": 1980.0, "stop_loss": 1980.0, "atr": 10.0, "trail": 5.0, "peak": 2040.0,
        "last_bar_time": "2026-01-01T00:00:00+00:00"}}
    # exit at 2040 -> R = (2040-2000)/20 = +2R ; pnl = 50000*1%*2 = +1000
    tr._close("GOLD", "daily_swing", 2040.0, datetime(2026, 1, 2, tzinfo=timezone.utc), [])
    assert abs(tr.state.balance - 51000.0) < 1e-6


def test_hierarchy_blocks_h1_without_senior(tmp_path) -> None:
    tr = _tr(tmp_path)
    tr.state.positions["GOLD"] = {}
    sig = {"direction": "BUY"}
    assert tr._allow("GOLD", "h1_swing", sig, regime=1) is False  # no senior open -> H1 blocked
    tr.state.positions["GOLD"]["h2_swing"] = {"direction": "BUY"}
    assert tr._allow("GOLD", "h1_swing", sig, regime=1) is True  # senior present -> H1 allowed


def test_regime_blocks_countertrend(tmp_path) -> None:
    tr = _tr(tmp_path)
    tr.state.positions["GOLD"] = {}
    assert tr._allow("GOLD", "daily_swing", {"direction": "SELL"}, regime=1) is False  # bull blocks short


def test_total_stop_halts(tmp_path) -> None:
    tr = _tr(tmp_path)
    tr.state.peak = 50_000.0; tr.state.balance = 44_000.0  # 12% DD
    assert tr._halted() is True
