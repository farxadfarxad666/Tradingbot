"""'Alive but not trading' detection (Claude audit 1.1).

The supervisor watchdog restarts a process whose heartbeat goes stale, but a
trader_loop that keeps writing fresh heartbeats while raising every iteration
(the MT5 'Authorization failed' case) is invisible to it — PID-alive,
heartbeat-fresh, zero decisions. The loop must raise a critical runtime alert
after N consecutive failed iterations *while the market is open*, and stay
silent on weekends.
"""
from __future__ import annotations

import pytest

from xauusd_system.trader_loop import AutonomousTraderLoop, TraderLoopConfig


def _make_loop(monkeypatch, alerts, *, market_open: bool, threshold: int = 3):
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    monkeypatch.setattr("xauusd_system.trader_loop.is_forex_open", lambda _t: market_open)
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(not_trading_alert_threshold=threshold, status_path="")
    )
    # Avoid heartbeat file IO; the failure path normally writes one.
    monkeypatch.setattr(loop, "_write_heartbeat", lambda **kwargs: None)
    return loop


def _fail(loop, monkeypatch, msg="RuntimeError: MT5 initialize failed: (-6, 'Authorization failed')"):
    def _impl():
        raise RuntimeError(msg)

    monkeypatch.setattr(loop, "_run_once_impl", _impl)


def test_alert_fires_after_threshold_when_market_open(monkeypatch) -> None:
    alerts: list = []
    loop = _make_loop(monkeypatch, alerts, market_open=True, threshold=3)
    _fail(loop, monkeypatch)

    for _ in range(3):
        with pytest.raises(RuntimeError):
            loop.run_once()

    assert len(alerts) == 1
    args, kwargs = alerts[0]
    assert args[0] == "trader_not_trading"
    assert kwargs["severity"] == "critical"
    assert kwargs["consecutive_failed_runs"] == 3


def test_no_alert_below_threshold(monkeypatch) -> None:
    alerts: list = []
    loop = _make_loop(monkeypatch, alerts, market_open=True, threshold=3)
    _fail(loop, monkeypatch)

    for _ in range(2):
        with pytest.raises(RuntimeError):
            loop.run_once()

    assert alerts == []


def test_no_alert_when_market_closed(monkeypatch) -> None:
    """Weekend failures are expected — never alert."""
    alerts: list = []
    loop = _make_loop(monkeypatch, alerts, market_open=False, threshold=3)
    _fail(loop, monkeypatch)

    for _ in range(5):
        with pytest.raises(RuntimeError):
            loop.run_once()

    assert alerts == []


def test_success_resets_latch_and_counter(monkeypatch) -> None:
    alerts: list = []
    loop = _make_loop(monkeypatch, alerts, market_open=True, threshold=3)
    _fail(loop, monkeypatch)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            loop.run_once()
    assert len(alerts) == 1

    # A clean iteration recovers — counter and latch reset.
    monkeypatch.setattr(loop, "_run_once_impl", lambda: "ok")
    assert loop.run_once() == "ok"
    assert loop._consecutive_failed_runs == 0
    assert loop._last_not_trading_alert_at is None

    # New failure streak must alert again on its own transition.
    _fail(loop, monkeypatch)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            loop.run_once()
    assert len(alerts) == 2
