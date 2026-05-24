"""Verify _market_open + position_manager skip path when market is closed.

This is the C-row "weekend noise" reduction: instead of firing `order_send`
that returns retcode 10018 (`Market closed`) and writing junk into the
`execution_events` table, the position manager now short-circuits with
`executed=False` so callers can skip logging.
"""
from __future__ import annotations

from unittest.mock import MagicMock

from xauusd_system.position_manager import (
    PositionManager,
    PositionPlan,
    PositionSnapshot,
    _market_open,
)


def _make_mt5_mock(*, trade_mode: int = 4, full_mode: int = 4) -> MagicMock:
    mt5 = MagicMock()
    mt5.SYMBOL_TRADE_MODE_FULL = full_mode
    info = MagicMock()
    info.trade_mode = trade_mode
    mt5.symbol_info.return_value = info
    return mt5


def test_market_open_full_trade_mode_returns_true() -> None:
    mt5 = _make_mt5_mock(trade_mode=4, full_mode=4)
    assert _market_open(mt5, "GOLD") is True


def test_market_open_disabled_returns_false() -> None:
    mt5 = _make_mt5_mock(trade_mode=0, full_mode=4)  # SYMBOL_TRADE_MODE_DISABLED
    assert _market_open(mt5, "GOLD") is False


def test_market_open_close_only_returns_false() -> None:
    mt5 = _make_mt5_mock(trade_mode=3, full_mode=4)  # CLOSEONLY
    assert _market_open(mt5, "GOLD") is False


def test_market_open_missing_info_falls_open() -> None:
    """If symbol_info is unavailable, prefer trying the order over silent skip."""
    mt5 = MagicMock()
    mt5.symbol_info.return_value = None
    assert _market_open(mt5, "GOLD") is True


def test_market_open_no_symbol_info_callable_falls_open() -> None:
    mt5 = MagicMock(spec=[])  # no attrs
    assert _market_open(mt5, "GOLD") is True


def test_market_open_swallows_exceptions_falls_open() -> None:
    mt5 = MagicMock()
    mt5.symbol_info.side_effect = RuntimeError("boom")
    assert _market_open(mt5, "GOLD") is True


def test_apply_sltp_skips_when_market_closed() -> None:
    """Live execute=True must short-circuit with executed=False on closed market."""
    pm = PositionManager(symbol="GOLD")
    pm.mt5 = _make_mt5_mock(trade_mode=0, full_mode=4)  # closed

    plan = PositionPlan(ticket=999, symbol="GOLD", action="protect", reason="test", sl=1.0, tp=2.0)
    result = pm._apply_sltp_plan(plan, execute=True)

    assert result.executed is False
    assert result.accepted is True
    assert "market closed" in (result.message or "").lower()
    # And critically: mt5.order_send must NOT have been called
    pm.mt5.order_send.assert_not_called()


def test_apply_sltp_proceeds_when_market_open() -> None:
    """When market is open, the order path runs and order_send is invoked."""
    pm = PositionManager(symbol="GOLD")
    mt5 = _make_mt5_mock(trade_mode=4, full_mode=4)
    # Tick + send-result wiring
    tick = MagicMock(ask=2000.0, bid=1999.0)
    mt5.symbol_info_tick.return_value = tick
    send_result = MagicMock()
    send_result.retcode = 10009
    mt5.TRADE_RETCODE_DONE = 10009
    mt5.order_send.return_value = send_result
    pm.mt5 = mt5

    plan = PositionPlan(ticket=999, symbol="GOLD", action="protect", reason="test", sl=1.0, tp=2.0)
    result = pm._apply_sltp_plan(plan, execute=True)

    pm.mt5.order_send.assert_called_once()
    assert result.executed is True


def test_close_position_skips_when_market_closed() -> None:
    pm = PositionManager(symbol="GOLD")
    pm.mt5 = _make_mt5_mock(trade_mode=0, full_mode=4)

    pos = PositionSnapshot(
        ticket=42,
        symbol="GOLD",
        type=0,
        volume=0.1,
        price_open=2000.0,
        price_current=2010.0,
        sl=1990.0,
        tp=2050.0,
        profit=-100.0,
        comment="xauusd test",
        magic=260427,
    )
    result = pm._close_position(pos, execute=True, comment="emergency_close test")

    assert result.executed is False
    assert result.accepted is True
    assert "market closed" in (result.message or "").lower()
    pm.mt5.order_send.assert_not_called()
