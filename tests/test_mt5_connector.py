from __future__ import annotations

from datetime import timezone
from types import SimpleNamespace

from xauusd_system.models import TradeAction, TradeRequest
from xauusd_system.mt5_connector import BOT_COMMENT_MARKER, BOT_MAGIC, MT5Connector


class _FakeMT5:
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    TRADE_RETCODE_DONE = 10009
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1

    def symbol_info_tick(self, symbol: str):
        return SimpleNamespace(time=1_700_000_000, bid=2300.10, ask=2300.60)

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start_pos: int, count: int):
        return [
            {
                "time": 1_700_000_000,
                "open": 2300.0,
                "high": 2302.0,
                "low": 2298.0,
                "close": 2301.0,
                "tick_volume": 1234,
            }
        ]

    def order_check(self, request: dict):
        return SimpleNamespace(retcode=0, comment="Done")

    def order_send(self, request: dict):
        raise RuntimeError("terminal timeout")


class _AcceptedMT5(_FakeMT5):
    def order_send(self, request: dict):
        return SimpleNamespace(retcode=10009, comment="Request executed", order=77, price=2300.75)


class _RejectedMT5(_FakeMT5):
    def order_send(self, request: dict):
        return SimpleNamespace(retcode=10021, comment="Price changed", order=0, price=2300.95)


class _AutoTradingDisabledMT5(_FakeMT5):
    def terminal_info(self):
        return SimpleNamespace(trade_allowed=False)

    def order_check(self, request: dict):
        raise AssertionError("order_check should not run when preflight fails")


def test_mt5_connector_returns_utc_aware_tick_and_rates() -> None:
    connector = MT5Connector(("GOLD",))
    connector.mt5 = _FakeMT5()
    connector.symbol = "GOLD"

    tick = connector.current_tick()
    rates = connector.rates(timeframe=15, count=1)

    assert tick.time.tzinfo is timezone.utc
    assert tick.time.isoformat() == "2023-11-14T22:13:20+00:00"
    assert rates[0].time.tzinfo is timezone.utc
    assert rates[0].time.isoformat() == "2023-11-14T22:13:20+00:00"


def test_mt5_connector_returns_execution_result_when_order_send_raises() -> None:
    connector = MT5Connector(("GOLD",))
    connector.mt5 = _FakeMT5()
    connector.symbol = "GOLD"

    result = connector.send_order(
        TradeRequest(
            symbol="GOLD",
            action=TradeAction.BUY,
            lot_size=0.01,
            stop_loss=2295.0,
            take_profit=2310.0,
            comment="xauusd-test",
        )
    )

    assert result.accepted is False
    assert result.message == "order_send exception: RuntimeError: terminal timeout"
    assert result.requested_price == 2300.60
    assert result.spread_at_send == 0.5
    assert result.order_check_retcode == 0
    assert result.order_check_comment == "Done"


def test_mt5_connector_records_full_telemetry_for_accepted_order() -> None:
    connector = MT5Connector(("GOLD",))
    connector.mt5 = _AcceptedMT5()
    connector.symbol = "GOLD"

    result = connector.send_order(
        TradeRequest(
            symbol="GOLD",
            action=TradeAction.BUY,
            lot_size=0.01,
            stop_loss=2295.0,
            take_profit=2310.0,
            comment="xauusd-test",
        )
    )

    assert result.accepted is True
    assert result.order_id == "77"
    assert result.requested_price == 2300.60
    assert result.filled_price == 2300.75
    assert round(result.slippage or 0.0, 2) == 0.15
    assert result.latency_ms is not None
    assert result.spread_at_send == 0.5
    assert result.order_check_retcode == 0
    assert result.order_send_retcode == 10009
    assert result.order_check_comment == "Done"
    assert result.order_send_comment == "Request executed"


def test_mt5_connector_records_full_telemetry_for_rejected_order() -> None:
    connector = MT5Connector(("GOLD",))
    connector.mt5 = _RejectedMT5()
    connector.symbol = "GOLD"

    result = connector.send_order(
        TradeRequest(
            symbol="GOLD",
            action=TradeAction.SELL,
            lot_size=0.01,
            stop_loss=2305.0,
            take_profit=2290.0,
            comment="xauusd-test",
        )
    )

    assert result.accepted is False
    assert result.requested_price == 2300.10
    assert result.filled_price == 2300.95
    assert round(result.slippage or 0.0, 2) == -0.85
    assert result.latency_ms is not None
    assert result.spread_at_send == 0.5
    assert result.order_check_retcode == 0
    assert result.order_send_retcode == 10021
    assert result.order_send_comment == "Price changed"


def test_mt5_connector_blocks_before_order_check_when_autotrading_disabled() -> None:
    connector = MT5Connector(("GOLD",))
    connector.mt5 = _AutoTradingDisabledMT5()
    connector.symbol = "GOLD"

    result = connector.send_order(
        TradeRequest(
            symbol="GOLD",
            action=TradeAction.BUY,
            lot_size=0.01,
            stop_loss=2295.0,
            take_profit=2310.0,
            comment="xauusd-test",
        )
    )

    assert result.accepted is False
    assert result.message == "preflight failed: AutoTrading disabled by client"


class _MarkerSentinelMT5(_FakeMT5):
    """Asserts mt5 entrypoints are not reached when comment marker check fails."""

    def terminal_info(self):  # pragma: no cover - guard
        raise AssertionError("terminal_info should not run when marker missing")

    def symbol_info_tick(self, symbol: str):  # pragma: no cover - guard
        raise AssertionError("symbol_info_tick should not run when marker missing")

    def order_check(self, request: dict):  # pragma: no cover - guard
        raise AssertionError("order_check should not run when marker missing")

    def order_send(self, request: dict):  # pragma: no cover - guard
        raise AssertionError("order_send should not run when marker missing")


def test_mt5_connector_rejects_order_when_comment_marker_missing() -> None:
    """Bot ownership preflight: an order with a comment that does not contain
    BOT_COMMENT_MARKER must be rejected before any MT5 call, so that no
    orphan position can ever appear with the wrong identity."""
    connector = MT5Connector(("GOLD",))
    connector.mt5 = _MarkerSentinelMT5()
    connector.symbol = "GOLD"

    result = connector.send_order(
        TradeRequest(
            symbol="GOLD",
            action=TradeAction.BUY,
            lot_size=0.01,
            stop_loss=2295.0,
            take_profit=2310.0,
            comment="manual-no-marker",
        )
    )

    assert result.accepted is False
    assert BOT_COMMENT_MARKER in result.message
    assert "missing" in result.message


def test_mt5_connector_rejects_order_when_comment_is_blank() -> None:
    connector = MT5Connector(("GOLD",))
    connector.mt5 = _MarkerSentinelMT5()
    connector.symbol = "GOLD"

    result = connector.send_order(
        TradeRequest(
            symbol="GOLD",
            action=TradeAction.SELL,
            lot_size=0.01,
            stop_loss=2305.0,
            take_profit=2290.0,
            comment="",
        )
    )

    assert result.accepted is False
    assert BOT_COMMENT_MARKER in result.message


def test_mt5_connector_passes_marker_check_when_xauusd_present_anycase() -> None:
    """Marker check is case-insensitive so 'XAUUSD-system' and 'xauusd-test'
    both pass through to MT5."""
    connector = MT5Connector(("GOLD",))
    connector.mt5 = _AcceptedMT5()
    connector.symbol = "GOLD"

    result = connector.send_order(
        TradeRequest(
            symbol="GOLD",
            action=TradeAction.BUY,
            lot_size=0.01,
            stop_loss=2295.0,
            take_profit=2310.0,
            comment="XAUUSD-System",
        )
    )

    assert result.accepted is True


def test_mt5_connector_uses_bot_magic_constant() -> None:
    """Magic in the outgoing order must equal BOT_MAGIC so that bot-owned
    positions are uniformly identifiable by mt5_account/position_manager."""

    captured: dict[str, dict] = {}

    class _CaptureMT5(_AcceptedMT5):
        def order_send(self, request: dict):
            captured["request"] = dict(request)
            return super().order_send(request)

    connector = MT5Connector(("GOLD",))
    connector.mt5 = _CaptureMT5()
    connector.symbol = "GOLD"

    connector.send_order(
        TradeRequest(
            symbol="GOLD",
            action=TradeAction.BUY,
            lot_size=0.01,
            stop_loss=2295.0,
            take_profit=2310.0,
            comment="xauusd-test",
        )
    )

    assert captured["request"]["magic"] == BOT_MAGIC
    assert captured["request"]["sl"] == 2295.0
    assert captured["request"]["tp"] == 2310.0
    assert captured["request"]["comment"] == "xauusd-test"
