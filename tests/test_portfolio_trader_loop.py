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


def test_max_per_symbol_caps_timeframes(tmp_path) -> None:
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json",
                             executor=object(), max_per_symbol=2)
    sig = {"direction": "BUY"}
    tr.state.positions["GOLD"] = {"daily_swing": {"direction": "BUY"}, "h4_swing": {"direction": "BUY"}}
    # already 2 timeframes on GOLD -> a 3rd is blocked
    assert tr._allow("GOLD", "h2_swing", sig, regime=1) is False


def test_regime_blocks_countertrend(tmp_path) -> None:
    tr = _tr(tmp_path)
    tr.state.positions["GOLD"] = {}
    assert tr._allow("GOLD", "daily_swing", {"direction": "SELL"}, regime=1) is False  # bull blocks short


def test_total_stop_halts(tmp_path) -> None:
    tr = _tr(tmp_path)
    tr.state.peak = 50_000.0; tr.state.balance = 44_000.0  # 12% DD
    assert tr._halted() is True


class _FakeExec:
    """Minimal executor: fixed lot + fixed per-trade risk, dry-run open."""
    def __init__(self, fixed_risk: float) -> None:
        self.fixed_risk = fixed_risk
        self.opened = 0

    def account_balance(self):
        return 50_000.0

    def open_tickets(self):
        return {}

    def lot_for(self, *a):
        return 0.10

    def risk_for(self, *a):
        return self.fixed_risk

    def open(self, *a):
        self.opened += 1
        return {"dry_run": True, "ticket": None, "price": 2000.0, "lot": 0.10}


def test_total_risk_cap_blocks_overbudget(tmp_path) -> None:
    # budget 0.5% of 50k = $250. Each trade risks $120 -> 3rd must be blocked.
    ex = _FakeExec(fixed_risk=120.0)
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json",
                             executor=ex, total_risk_budget=0.005, max_concurrent=10)
    sig = {"direction": "BUY", "entry_price": 2000.0, "stop_loss": 1980.0, "atr": 10.0,
           "bar_time": "2026-01-01T00:00:00+00:00"}
    brick = tr.bricks["daily_swing"]
    tr.state.positions["GOLD"] = {}
    tr._open("GOLD", "daily_swing", brick, sig, [])  # $120 open
    tr.state.positions["GOLD"]["h4_swing"] = {"risk": 120.0, "direction": "BUY"}  # +$120 = $240
    tr._open("GOLD", "h2_swing", brick, sig, [])  # would be $360 > $250 -> blocked
    assert "h2_swing" not in tr.state.positions["GOLD"]
    assert ex.opened == 1  # only the first real open went through
