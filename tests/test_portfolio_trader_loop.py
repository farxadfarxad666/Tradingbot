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
    # exit at 2040 -> +2R, minus GOLD spread (1.0*0.00015*2000/20=0.015R) = 1.985R
    # pnl = 50000 * 1% * 1.985 = +992.5  (ROUNDTRIP_COST_MULT=1.0, original model)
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


def test_symbol_stale_per_symbol(tmp_path) -> None:
    import json
    from datetime import datetime, timedelta, timezone
    sync = tmp_path / "sync.json"
    now = datetime.now(timezone.utc)
    fresh, old = now.isoformat(), (now - timedelta(seconds=2000)).isoformat()
    sync.write_text(json.dumps({"updated_at": fresh, "per_symbol_ok": {"GOLD": fresh, "NATGAS": old}}))
    tr = PortfolioLiveTrader(symbols=["GOLD", "NATGAS"], state_path=tmp_path / "s.json",
                             sync_status_path=str(sync), stale_seconds=900)
    assert tr._symbol_stale("GOLD") is False    # fresh M15 fetch
    assert tr._symbol_stale("NATGAS") is True    # last fetch 2000s ago > 900s
    assert tr._symbol_stale("BTCUSD") is True     # absent from a PRESENT map -> feed failed


class _FailCloseExec:
    """Live executor whose market-close always fails (requote exhausted)."""
    def __init__(self) -> None:
        self.modify_called: list = []
    def account_balance(self): return 50_000.0
    def account_equity(self): return 50_000.0
    def open_tickets(self): return {1: object()}  # leg still open at broker
    def close(self, *a): return False
    def modify_stop(self, sym, ticket, new_stop):
        self.modify_called.append((ticket, round(new_stop, 2))); return True


def test_manage_close_failure_keeps_position_and_tightens_stop(tmp_path) -> None:
    from datetime import datetime, timezone
    from xauusd_system.models import Candle
    ex = _FailCloseExec()
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    pos = {"direction": "BUY", "entry_price": 2000.0, "stop0": 1980.0, "stop_loss": 1980.0, "atr": 10.0,
           "trail": 5.0, "peak": 2000.0, "last_bar_time": "2026-01-01T00:00:00+00:00", "ticket": 1, "lot": 0.1}
    tr.state.positions["GOLD"] = {"daily_swing": pos}
    # NO intrabar look-ahead (H8): bar1 trails the stop UP (no hit, 2050-5*10=2000);
    # bar2 breaches that trailed stop and the close fails.
    bar1 = Candle(time=datetime(2026, 1, 2, tzinfo=timezone.utc), open=2000, high=2050, low=2010, close=2045, tick_volume=1)
    bar2 = Candle(time=datetime(2026, 1, 3, tzinfo=timezone.utc), open=2045, high=2045, low=1995, close=2000, tick_volume=1)
    tr._manage("GOLD", "daily_swing", tr.bricks["daily_swing"], [bar1, bar2], [])
    # close failed -> position kept; the HIT bar (bar2) must NOT be committed (next cycle
    # retries); broker stop tightened to the trailed level (2000).
    assert "daily_swing" in tr.state.positions["GOLD"]
    assert pos["last_bar_time"] == "2026-01-02T00:00:00+00:00"   # bar1 committed, hit bar2 NOT
    assert ex.modify_called and ex.modify_called[-1] == (1, 2000.0)


def test_manage_no_intrabar_lookahead_on_exit(tmp_path) -> None:
    # H8: a single bar whose HIGH would raise the trail above its own LOW must NOT book an
    # exit at the raised level — the stop that can be hit is the one from PRIOR bars.
    from datetime import datetime, timezone
    from xauusd_system.models import Candle
    tr = _tr(tmp_path)  # paper
    pos = {"direction": "BUY", "entry_price": 2000.0, "stop0": 1980.0, "stop_loss": 1980.0, "atr": 10.0,
           "trail": 5.0, "peak": 2000.0, "last_bar_time": "2026-01-01T00:00:00+00:00"}
    tr.state.positions["GOLD"] = {"daily_swing": pos}
    # high 2050 -> a look-ahead model would raise the stop to 2000 then exit on low 1995;
    # the correct model trails up (no exit) because low 1995 > the PRIOR stop 1980.
    bar = Candle(time=datetime(2026, 1, 2, tzinfo=timezone.utc), open=2000, high=2050, low=1995, close=2040, tick_volume=1)
    tr._manage("GOLD", "daily_swing", tr.bricks["daily_swing"], [bar], [])
    assert "daily_swing" in tr.state.positions["GOLD"]   # NOT exited
    assert pos["stop_loss"] == 2000.0                    # trailed up for FUTURE bars


def test_partial_fill_books_filled_risk(tmp_path) -> None:
    class _PartialExec(_FakeExec):
        def open(self, *a):
            self.opened += 1
            return {"dry_run": False, "ticket": 9, "price": 2000.0, "lot": 0.05}  # half of requested 0.10
    ex = _PartialExec(fixed_risk=120.0)  # risk_for(intended 0.10 lot) = $120
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json",
                             executor=ex, total_risk_budget=0.02, max_concurrent=10)
    sig = {"direction": "BUY", "entry_price": 2000.0, "stop_loss": 1980.0, "atr": 10.0,
           "bar_time": "2026-01-01T00:00:00+00:00"}
    tr.state.positions["GOLD"] = {}
    tr._open("GOLD", "daily_swing", tr.bricks["daily_swing"], sig, [])
    pos = tr.state.positions["GOLD"]["daily_swing"]
    assert pos["lot"] == 0.05
    assert abs(pos["risk"] - 60.0) < 1e-6  # $120 * (0.05/0.10) — risk of the FILLED lot


class _BrokerPos:
    """Minimal stand-in for an MT5 position object."""
    def __init__(self, ticket, symbol, type_, volume, price_open, sl):
        self.ticket, self.symbol, self.type = ticket, symbol, type_
        self.volume, self.price_open, self.sl, self.magic = volume, price_open, sl, 770001


class _AdoptExec:
    """Executor stub exposing the orphan-adoption / realized-exit / bot-scoped surface."""
    def __init__(self, broker_positions=(), realized=None):
        self._pos = {p.ticket: p for p in broker_positions}
        self._realized = realized or {}
        self._bot_realized = 0.0
        self._bot_floating = 0.0
        self._first_deal = None
        self._peak_gain = 0.0   # high-water realized gain reconstructed from broker (B-M2)
    def account_balance(self): return 50_000.0
    def account_equity(self): return 50_000.0
    def bot_realized_pnl(self, since): return self._bot_realized   # only the bot's own P&L
    def bot_floating_pnl(self): return self._bot_floating
    def bot_equity_peak(self, since, base): return base + self._peak_gain
    def first_bot_deal_time(self, lookback_days=365): return self._first_deal
    def open_tickets(self): return dict(self._pos)
    def our_symbol(self, ms): return {"JP225Cash": "JP225", "XAUUSD": "GOLD"}.get(ms)
    def risk_for(self, sym, entry, stop, lot, direction): return abs(entry - stop) * lot
    def realized_exit(self, ticket): return self._realized.get(ticket)
    def close(self, *a): return True
    def close_all(self): return len(self._pos)


def test_bot_scoped_equity_ignores_account(tmp_path) -> None:
    from datetime import datetime, timezone
    ex = _AdoptExec()
    ex._bot_realized = 200.0   # bot's OWN realized +$200 (account may be anything)
    ex._bot_floating = -50.0   # bot's OWN open floating -$50
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.bot_start_capital = 50_000.0
    tr.state.kill_latched = True  # a stale account-derived latch
    events: list = []
    tr._bot_transition(datetime(2026, 6, 23, tzinfo=timezone.utc), events)
    assert tr.state.bot_track_since and not tr.state.kill_latched   # latch cleared
    assert tr.state.balance == 50_000.0 and tr.state.day_start_balance == 50_000.0
    tr._refresh_bot_equity(full=True)
    assert tr.state.balance == 50_200.0   # base + bot realized (NOT account_balance 50k)
    assert tr._equity == 50_150.0          # balance + bot floating (-50)


def test_adopt_orphan_brings_broker_leg_into_state(tmp_path) -> None:
    bp = _BrokerPos(999, "JP225Cash", 0, 3.5, 70000.0, 69000.0)  # BUY, broker sl 69000
    ex = _AdoptExec([bp])
    tr = PortfolioLiveTrader(symbols=["JP225"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.state.positions = {"JP225": {}}
    tr._adopt_orphans([])
    a = tr.state.positions["JP225"].get("adopted_999")
    assert a is not None and a["ticket"] == 999 and a["direction"] == "BUY"
    assert a["stop_loss"] == 69000.0 and a["lot"] == 3.5 and a["adopted"] is True
    assert a["risk"] == abs(70000.0 - 69000.0) * 3.5  # risk_for(entry, broker sl, lot)
    tr._adopt_orphans([])  # idempotent — already known, no duplicate
    assert sum(1 for k in tr.state.positions["JP225"] if k.startswith("adopted_")) == 1


def test_reconcile_books_real_exit_price_not_stop(tmp_path) -> None:
    # broker closed ticket 5 BELOW the stored stop (a gap); realized_exit gives the real fill
    ex = _AdoptExec([], realized={5: {"exit_price": 1950.0, "pnl": -250.0}})
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.state.positions = {"GOLD": {"daily_swing": {"direction": "BUY", "entry_price": 2000.0,
        "stop0": 1980.0, "stop_loss": 1980.0, "ticket": 5, "lot": 0.1}}}
    tr._reconcile([])
    assert "daily_swing" not in tr.state.positions["GOLD"]  # booked + popped
    # R from the REAL exit 1950 ((1950-2000)/20 = -2.5R), NOT the stop 1980 (-1.0R)
    assert abs(tr.state.closed[-1]["r"] - (-2.5)) < 1e-6


def test_open_risk_total_backfills_missing_risk(tmp_path) -> None:
    ex = _AdoptExec([])  # risk_for = |entry-stop| * lot
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.state.positions = {"GOLD": {
        "a": {"direction": "BUY", "entry_price": 2000.0, "stop0": 1980.0, "lot": 0.1, "risk": 50.0},
        "b": {"direction": "BUY", "entry_price": 2000.0, "stop0": 1990.0, "lot": 0.2},  # no risk key
    }}
    total = tr._open_risk_total()
    assert abs(total - 52.0) < 1e-6  # 50 stored + recomputed |2000-1990|*0.2 = 2.0
    assert tr.state.positions["GOLD"]["b"]["risk"] == 2.0  # cached back


def test_bot_transition_recovers_history_on_state_loss(tmp_path) -> None:
    # audit C1: a re-transition (lost state file) must recover the bot's real drawdown
    # from the broker, not reset to full notional.
    from datetime import datetime, timezone
    ex = _AdoptExec()
    ex._first_deal = datetime(2026, 6, 14, tzinfo=timezone.utc)  # bot has prior history
    ex._bot_realized = -2000.0                                   # all-time realized loss
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.bot_start_capital = 50_000.0
    events: list = []
    tr._bot_transition(datetime(2026, 6, 24, tzinfo=timezone.utc), events)
    assert tr.state.bot_track_since.startswith("2026-06-14")     # anchored at first deal, not now
    tr._refresh_bot_equity(full=True)
    assert tr.state.balance == 48_000.0                          # 50k + (-2000) recovered drawdown
    assert "recovered" in events[0]


def test_bot_transition_reconstructs_peak_on_recovery(tmp_path) -> None:
    # audit B-M2: on a state-file loss the drawdown PEAK must be reconstructed from the
    # broker (the bot peaked at +1500 before drawing down), not reset to notional — else
    # the total kill-switch baseline is loosened.
    from datetime import datetime, timezone
    ex = _AdoptExec()
    ex._first_deal = datetime(2026, 6, 14, tzinfo=timezone.utc)
    ex._bot_realized = -2000.0     # currently -2000 (drawdown)
    ex._peak_gain = 1500.0         # but it had peaked at +1500 earlier
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.bot_start_capital = 50_000.0
    tr._bot_transition(datetime(2026, 6, 24, tzinfo=timezone.utc), [])
    assert tr.state.peak == 51_500.0      # reconstructed high-water, NOT 50_000 notional
    tr._refresh_bot_equity(full=True)
    assert tr.state.balance == 48_000.0   # 50k - 2000 realized
    # total halt now measured from the REAL peak 51_500 (3.4k DD = 6.8%), not a loose 50k base
    assert tr._halted() is False          # 6.8% < 10% (would be different off a 50k peak)


def test_bot_start_capital_capped_at_account(tmp_path, monkeypatch) -> None:
    # audit F6: a fat-finger ($4M on a $50k account) must be capped to the account
    from xauusd_system.research import portfolio_trader_loop as TL
    from xauusd_system.research.portfolio_config import PortfolioConfig
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=_AdoptExec())
    monkeypatch.setattr(TL, "load_config", lambda *a, **k: PortfolioConfig(bot_start_capital=4_000_000.0))
    tr._reload_config()
    assert tr.bot_start_capital == 50_000.0   # account_balance, not $4M


def test_floating_last_good_on_mt5_error(tmp_path) -> None:
    # audit F5: a transient floating-fetch error must keep last-good floating, not zero it
    ex = _AdoptExec()
    ex._bot_floating = -300.0
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.bot_start_capital = 50_000.0
    tr.state.bot_track_since = "2026-06-23T00:00:00+00:00"
    tr._refresh_bot_equity(full=True)
    assert tr._equity == 49_700.0             # 50k + (-300) floating
    def boom():
        raise RuntimeError("mt5 down")
    ex.bot_floating_pnl = boom
    tr._refresh_bot_equity(full=False)
    assert tr._equity == 49_700.0             # last-good floating kept, NOT reset to 50k


def test_reload_config_applies_risk_caps_and_prop(tmp_path, monkeypatch) -> None:
    from xauusd_system.research import portfolio_trader_loop as TL
    from xauusd_system.research.portfolio_config import PortfolioConfig
    ex = _AdoptExec()  # executor not None -> _reload_config runs (live path)
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    monkeypatch.setattr(TL, "load_config", lambda *a, **k: PortfolioConfig(
        per_trade_risk_pct=0.012, max_concurrent=10, max_per_symbol=2,
        prop_mode=True, prop_daily_dd_pct=4.0, prop_max_dd_pct=8.0, symbols=("GOLD", "BTCUSD")))
    tr._reload_config()
    assert tr.risk_pct == 0.012 and tr.max_concurrent == 10 and tr.max_per_symbol == 2
    assert tr.daily_stop_pct == 0.04 and tr.total_stop_pct == 0.08   # prop limits override
    assert tr.symbols == ["GOLD", "BTCUSD"]


def test_reload_config_is_noop_in_paper(tmp_path) -> None:
    # paper (executor=None) keeps its constructed values — config must not touch it
    tr = PortfolioLiveTrader(symbols=["GOLD"], risk_pct=0.01, balance=50_000.0, state_path=tmp_path / "s.json")
    before = tr.risk_pct
    tr._reload_config()
    assert tr.risk_pct == before


def test_close_records_only_bot_trade_to_db_when_enabled(tmp_path, monkeypatch) -> None:
    from datetime import datetime, timezone
    from xauusd_system.research import portfolio_trader_loop as TL
    calls: list = []
    monkeypatch.setattr(TL.db, "save_trade", lambda *a, **k: calls.append(k))
    pos = {"direction": "BUY", "entry_price": 2000.0, "stop0": 1980.0, "stop_loss": 1980.0,
           "ticket": 5, "lot": 0.1, "entry_ts": "2026-06-23T00:00:00+00:00"}
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json",
                             executor=_AdoptExec(), record_trades_db=True)
    tr.state.positions["GOLD"] = {"daily_swing": dict(pos)}
    tr._close("GOLD", "daily_swing", 2040.0, datetime(2026, 6, 23, 1, tzinfo=timezone.utc), [])
    assert len(calls) == 1 and calls[0]["direction"] == "BUY" and calls[0]["reason"] == "daily_swing"
    # disabled by default -> no DB write
    calls.clear()
    tr2 = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s2.json",
                              executor=_AdoptExec())
    tr2.state.positions["GOLD"] = {"daily_swing": dict(pos)}
    tr2._close("GOLD", "daily_swing", 2040.0, datetime(2026, 6, 23, 1, tzinfo=timezone.utc), [])
    assert calls == []


def test_kill_reason_upgrades_daily_to_total(tmp_path) -> None:
    ex = _FakeExec(fixed_risk=100.0)
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.state.kill_latched = True
    tr.state.kill_reason = "daily"       # latched on the daily limit first
    tr.state.peak = 50_000.0
    tr.state.balance = 44_000.0          # then drawdown deepened to 12% (> 10% total)
    tr._enforce_kill_switch([])
    assert tr.state.kill_reason == "total"  # upgraded so the midnight daily-clear can't unlatch it


class _DownExec(_AdoptExec):
    """Executor whose broker reads fail (MT5 disconnected)."""
    def open_tickets(self):
        raise RuntimeError("MT5 down")


def test_reconcile_skips_when_broker_unreachable(tmp_path) -> None:
    # audit C1/C2: open_tickets() raises on a disconnect (not {}), so _reconcile must
    # SKIP — NOT false-close every leg as 'broker-closed at stop'.
    ex = _DownExec()
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.state.positions = {"GOLD": {"daily_swing": {"direction": "BUY", "entry_price": 2000.0,
        "stop0": 1980.0, "stop_loss": 1980.0, "ticket": 5, "lot": 0.1}}}
    events: list = []
    tr._reconcile(events)
    assert "daily_swing" in tr.state.positions["GOLD"]          # NOT booked closed
    assert any("broker unreachable" in e for e in events)


def test_adopt_skips_when_broker_unreachable(tmp_path) -> None:
    ex = _DownExec()
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.state.positions = {"GOLD": {}}
    tr._adopt_orphans([])  # must not raise / must no-op
    assert tr.state.positions["GOLD"] == {}


def test_daily_guard_baseline_is_start_of_day_equity(tmp_path) -> None:
    # audit H2: the daily-5% baseline must be START-OF-DAY EQUITY (incl. floating), not
    # realized balance — else carried floating PROFIT masks the real intraday loss.
    from datetime import datetime, timezone
    ex = _AdoptExec()
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.bot_start_capital = 50_000.0
    tr.state.balance = 50_000.0
    tr.state.day = "2026-06-29"
    tr._equity = 52_000.0          # carrying +2000 floating into the new day
    tr.daily_stop_pct = 0.05
    tr._rollover(now=datetime(2026, 6, 30, tzinfo=timezone.utc))
    assert tr.state.day_start_equity == 52_000.0   # baseline = start-of-day EQUITY
    tr._equity = 49_000.0          # -3000 from day-start equity (-5.8%); only -1k from balance
    assert tr._day_blocked() is True               # blocked on the REAL intraday equity drop


def test_prop_annual_reset_does_not_clear_total_halt(tmp_path) -> None:
    # audit H4: a prop firm's max-drawdown is ABSOLUTE — the Jan-1 annual reset must NOT
    # clear a prop total halt or rebaseline the peak (that would resume into a blown account).
    from datetime import datetime, timezone
    ex = _FakeExec(fixed_risk=100.0)
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.state.day = "2025-12-31"
    tr.state.peak = 50_000.0
    tr.state.balance = 44_000.0
    tr.state.kill_latched = True
    tr.state.kill_reason = "total"
    tr.prop_mode = True
    tr._rollover(now=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert tr.state.kill_latched and tr.state.kill_reason == "total"  # NOT cleared in prop mode
    assert tr.state.peak == 50_000.0                                  # peak NOT rebaselined
    # non-prop: the annual reset DOES clear it (the bot's own per-year convention)
    tr2 = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s2.json", executor=ex)
    tr2.state.day = "2025-12-31"; tr2.state.peak = 50_000.0; tr2.state.balance = 44_000.0
    tr2.state.kill_latched = True; tr2.state.kill_reason = "total"; tr2.prop_mode = False
    tr2._rollover(now=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert not tr2.state.kill_latched and tr2.state.peak == 44_000.0


def test_prop_static_halt_uses_fixed_start(tmp_path) -> None:
    # audit M1: prop_dd_type 'static' must measure DD from the fixed start (bot notional),
    # not the trailing peak — previously the knob was stored/shown but never consumed.
    ex = _FakeExec(fixed_risk=100.0)
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.bot_start_capital = 50_000.0
    tr.total_stop_pct = 0.10
    tr.state.peak = 44_000.0; tr.state.balance = 44_000.0   # trailing DD == 0 (peak==balance)
    tr.prop_mode = True; tr.prop_dd_type = "trailing"
    assert tr._halted() is False                            # trailing sees no drawdown
    tr.prop_dd_type = "static"
    assert tr._halted() is True                             # static: (50k-44k)/50k = 12% >= 10%


def test_adopt_orphan_no_sl_counts_worstcase_risk(tmp_path) -> None:
    # audit B-M3: an orphan with NO broker stop has unbounded loss — it must count a
    # worst-case (one per-trade slice) toward the cap, not $0.
    bp = _BrokerPos(888, "XAUUSD", 1, 0.5, 2000.0, 0.0)  # SELL, sl=0 -> no broker stop
    ex = _AdoptExec([bp])
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json", executor=ex)
    tr.risk_pct = 0.006
    tr.state.balance = 50_000.0
    tr.state.positions = {"GOLD": {}}
    tr._adopt_orphans([])
    a = tr.state.positions["GOLD"]["adopted_888"]
    assert a["risk"] == 0.006 * 50_000.0   # one per-trade slice, NOT 0


def test_corrupt_state_quarantined(tmp_path) -> None:
    import pytest
    sp = tmp_path / "s.json"
    sp.write_text("{ broken json", encoding="utf-8")
    with pytest.raises(Exception):
        PortfolioLiveTrader(symbols=["GOLD"], state_path=sp)
    assert not sp.exists()                                  # bad file moved aside
    assert (tmp_path / "s.json.corrupt").exists()           # quarantined for inspection


def test_conviction_sizing_scales_risk_by_alignment(tmp_path) -> None:
    from xauusd_system.research.portfolio import conviction_mult
    class _CaptureExec(_FakeExec):
        def __init__(self, fixed_risk):
            super().__init__(fixed_risk); self.risk_moneys = []
        def lot_for(self, sym, entry, stop, risk_money, direction):
            self.risk_moneys.append(risk_money); return 0.10
    ex = _CaptureExec(fixed_risk=50.0)
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=50_000.0, state_path=tmp_path / "s.json",
                             executor=ex, total_risk_budget=0.5, max_concurrent=10)
    tr.conviction_sizing = True; tr.conviction_cap = 3; tr.risk_pct = 0.006
    base = 50_000.0 * 0.006  # $300 per-trade before conviction
    sig = {"direction": "BUY", "entry_price": 2000.0, "stop_loss": 1980.0, "atr": 10.0,
           "bar_time": "2026-01-01T00:00:00+00:00"}
    tr.state.positions["GOLD"] = {}
    tr._open("GOLD", "daily_swing", tr.bricks["daily_swing"], sig, [])           # conviction=1 (alone)
    tr._open("GOLD", "h4_swing", tr.bricks["h4_swing"], dict(sig), [])           # conviction=2 (aligned)
    assert abs(ex.risk_moneys[0] - base * conviction_mult(1, 3)) < 1e-6          # sized DOWN when alone
    assert abs(ex.risk_moneys[1] - base * conviction_mult(2, 3)) < 1e-6          # sized UP when aligned
    assert ex.risk_moneys[1] > ex.risk_moneys[0]                                 # alignment => bigger


def test_derisk_cuts_size_near_floor(tmp_path) -> None:
    class _CaptureExec(_FakeExec):
        def __init__(self, fixed_risk):
            super().__init__(fixed_risk); self.risk_moneys = []
        def lot_for(self, sym, entry, stop, risk_money, direction):
            self.risk_moneys.append(risk_money); return 0.10
    ex = _CaptureExec(fixed_risk=50.0)
    tr = PortfolioLiveTrader(symbols=["GOLD"], balance=100_000.0, state_path=tmp_path / "s.json",
                             executor=ex, total_risk_budget=0.5, max_concurrent=10)
    tr.risk_pct = 0.008; tr.conviction_sizing = False
    tr.derisk_enabled = True; tr.derisk_floor_pct = 0.06; tr.derisk_mult = 0.4
    tr.bot_start_capital = 100_000.0
    sig = {"direction": "BUY", "entry_price": 2000.0, "stop_loss": 1980.0, "atr": 10.0,
           "bar_time": "2026-01-01T00:00:00+00:00"}
    tr.state.balance = 98_000.0; tr.state.positions["GOLD"] = {}     # 2% below start -> full size
    tr._open("GOLD", "daily_swing", tr.bricks["daily_swing"], sig, [])
    tr.state.balance = 93_000.0; tr.state.positions["GOLD"] = {}     # 7% below start (>=6%) -> cut
    tr._open("GOLD", "h4_swing", tr.bricks["h4_swing"], dict(sig), [])
    assert abs(ex.risk_moneys[0] - 98_000.0 * 0.008) < 1e-6              # full
    assert abs(ex.risk_moneys[1] - 93_000.0 * 0.008 * 0.4) < 1e-6       # de-risked 0.4x
    assert ex.risk_moneys[1] < ex.risk_moneys[0]


def test_floating_persistent_failure_blocks_new_entries(tmp_path) -> None:
    # audit D-M3: after several consecutive floating-refresh failures the bot is blind to
    # a fresh floating loss — it must stop adding risk until floating refreshes.
    tr = _tr(tmp_path)
    tr.state.positions["GOLD"] = {}
    sig = {"direction": "BUY"}
    tr._floating_fail = 3
    assert tr._allow("GOLD", "daily_swing", sig, regime=1) is False
    tr._floating_fail = 0
    assert tr._allow("GOLD", "daily_swing", sig, regime=1) is True
