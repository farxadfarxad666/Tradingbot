"""Directional lock between trader_long and trader_short (Claude audit 1.2).

The two trader processes can pass their gates in the same tick and fire
opposite-direction orders, leaving the account simultaneously long and short
— a hedge that consumes 2x the risk budget. While holding the serialized
order-send lock, the loop re-reads live bot positions and refuses to open a
side opposite to one already held.
"""
from __future__ import annotations

from xauusd_system.models import TradeAction
from xauusd_system.trader_loop import AutonomousTraderLoop, TraderLoopConfig


def _loop(monkeypatch, alerts, directions, *, enabled=True):
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop(loop_config=TraderLoopConfig(enable_directional_lock=enabled))
    monkeypatch.setattr(loop, "_open_bot_position_directions", lambda: set(directions))
    return loop


def test_veto_blocks_opposite_direction(monkeypatch) -> None:
    alerts: list = []
    loop = _loop(monkeypatch, alerts, {"BUY"})

    veto = loop._directional_lock_veto(TradeAction.SELL)

    assert veto is not None
    assert veto.accepted is False
    assert "directional lock" in veto.message
    assert alerts and alerts[0][0][0] == "directional_lock"


def test_allows_same_direction(monkeypatch) -> None:
    """Same-direction stacking is pyramiding (handled elsewhere), not a hedge."""
    alerts: list = []
    loop = _loop(monkeypatch, alerts, {"BUY"})

    assert loop._directional_lock_veto(TradeAction.BUY) is None
    assert alerts == []


def test_allows_when_flat(monkeypatch) -> None:
    alerts: list = []
    loop = _loop(monkeypatch, alerts, set())

    assert loop._directional_lock_veto(TradeAction.SELL) is None
    assert loop._directional_lock_veto(TradeAction.BUY) is None


def test_disabled_flag_allows_hedge(monkeypatch) -> None:
    alerts: list = []
    loop = _loop(monkeypatch, alerts, {"BUY"}, enabled=False)

    assert loop._directional_lock_veto(TradeAction.SELL) is None
    assert alerts == []


def test_no_trade_action_is_ignored(monkeypatch) -> None:
    alerts: list = []
    loop = _loop(monkeypatch, alerts, {"BUY"})

    assert loop._directional_lock_veto(TradeAction.NO_TRADE) is None
