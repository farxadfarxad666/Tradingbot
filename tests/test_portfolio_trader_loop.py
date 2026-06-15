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
    # exit at 2040 -> +2R, minus GOLD spread (0.00015*2000/20=0.015R) = 1.985R
    # pnl = 50000 * 1% * 1.985 = +992.5
    tr._close("GOLD", "daily_swing", 2040.0, datetime(2026, 1, 2, tzinfo=timezone.utc), [])
    assert abs(tr.state.balance - 50992.5) < 1e-6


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
        return {"dry_run": True, "ticket": 1, "price": 2000.0, "lot": 0.10}

    def close(self, *a):
        return True

    def close_all(self):
        self.closed_all = getattr(self, "closed_all", 0) + 1
        return 1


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


def test_closed_drops_forming_bar() -> None:
    from xauusd_system.research.portfolio_trader_loop import _closed
    assert _closed([1, 2, 3]) == [1, 2]  # forming last bar dropped
    assert _closed([1]) == []
    assert _closed([]) == []


def test_corrupt_state_raises_not_silently_resets(tmp_path) -> None:
    import pytest
    sp = tmp_path / "s.json"
    sp.write_text("{ this is not json", encoding="utf-8")
    with pytest.raises(Exception):  # must NOT silently reset (would erase day drawdown)
        PortfolioLiveTrader(symbols=["GOLD"], state_path=sp)


def test_kill_switch_flattens_and_latches(tmp_path) -> None:
    ex = _FakeExec(fixed_risk=100.0)
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json",
                             executor=ex, total_risk_budget=0.02)
    tr.state.peak = 50_000.0
    tr.state.balance = 44_000.0  # 12% DD > 10% total stop
    tr.state.positions["GOLD"] = {"daily_swing": {"direction": "BUY", "entry_price": 2000.0,
        "stop0": 1980.0, "stop_loss": 1980.0, "risk": 100.0, "ticket": 1, "lot": 0.1}}
    tr._enforce_kill_switch([])
    assert ex.closed_all == 1
    assert tr.state.kill_latched and tr.state.kill_reason == "total"
    assert not tr.state.positions["GOLD"]  # everything flattened
    # latched -> no new entries even if numbers recover
    sig = {"direction": "BUY"}
    assert tr._allow("GOLD", "daily_swing", sig, regime=1) is False


def test_open_records_last_entry_for_reentry_guard(tmp_path) -> None:
    tr = _tr(tmp_path)  # paper
    tr.state.positions["GOLD"] = {}
    sig = {"direction": "BUY", "entry_price": 2000.0, "stop_loss": 1980.0, "atr": 10.0,
           "bar_time": "2026-01-01T00:00:00+00:00"}
    tr._open("GOLD", "daily_swing", tr.bricks["daily_swing"], sig, [])
    assert tr.state.last_entry["GOLD/daily_swing"] == "2026-01-01T00:00:00+00:00"


def test_data_stale_gate(tmp_path) -> None:
    import json
    from datetime import datetime, timezone
    sync = tmp_path / "sync.json"
    tr = PortfolioLiveTrader(symbols=["GOLD"], state_path=tmp_path / "s.json",
                             sync_status_path=str(sync), stale_seconds=900)
    assert tr._data_stale() is True  # no sync file -> stale
    sync.write_text(json.dumps({"updated_at": datetime.now(timezone.utc).isoformat()}))
    assert tr._data_stale() is False
