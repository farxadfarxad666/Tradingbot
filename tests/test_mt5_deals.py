from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from xauusd_system.journal import TradeJournal
from xauusd_system.mt5_deals import MT5DealSync


class _FakeMT5:
    DEAL_TYPE_BUY = 0
    DEAL_TYPE_SELL = 1
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1
    DEAL_ENTRY_INOUT = 2
    DEAL_ENTRY_OUT_BY = 3

    def __init__(self, deals):
        self._deals = deals

    def history_deals_get(self, start, end):
        return self._deals


def _deal(**kwargs):
    defaults = {
        "ticket": 1,
        "order": 1,
        "position_id": 1,
        "time": int(datetime(2026, 5, 11, tzinfo=timezone.utc).timestamp()),
        "symbol": "GOLD",
        "type": 1,
        "entry": 1,
        "volume": 0.01,
        "price": 2300.0,
        "profit": 0.0,
        "commission": 0.0,
        "swap": 0.0,
        "magic": 0,
        "comment": "",
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_mt5_deal_sync_imports_only_bot_position_deals_by_default(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    syncer = MT5DealSync(journal=journal)
    syncer.mt5 = _FakeMT5(
        [
            _deal(ticket=1, order=10, position_id=100, type=1, entry=0, magic=260427, comment="xauusd-system"),
            _deal(ticket=2, order=11, position_id=100, type=0, entry=1, profit=-4.0, comment="[sl 2304.00]"),
            _deal(ticket=3, order=20, position_id=200, type=1, entry=0, magic=0, comment="manual"),
            _deal(ticket=4, order=21, position_id=200, type=0, entry=1, profit=9.0, magic=0, comment=""),
        ]
    )

    result = syncer.sync()
    analytics = journal.deal_analytics()

    assert result.imported == 2
    assert result.skipped == 2
    assert result.bot_only is True
    assert result.sync_seen_at is not None
    assert analytics["total"] == 2
    assert analytics["net_pnl"] == -4.0


def test_mt5_deal_sync_requires_magic_and_xauusd_comment_for_entries(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    syncer = MT5DealSync(journal=journal)
    syncer.mt5 = _FakeMT5(
        [
            _deal(ticket=1, order=10, position_id=100, type=1, entry=0, magic=260427, comment="manual same magic"),
            _deal(ticket=2, order=11, position_id=100, type=0, entry=1, profit=10.0, comment="[tp 2290.00]"),
            _deal(ticket=3, order=20, position_id=200, type=1, entry=0, magic=0, comment="xauusd copied comment"),
            _deal(ticket=4, order=21, position_id=200, type=0, entry=1, profit=8.0, comment="[tp 2290.00]"),
            _deal(ticket=5, order=30, position_id=300, type=1, entry=0, magic=260427, comment="xauusd-system"),
            _deal(ticket=6, order=31, position_id=300, type=0, entry=1, profit=3.0, comment="[tp 2290.00]"),
        ]
    )

    result = syncer.sync()
    analytics = journal.deal_analytics()

    assert result.imported == 2
    assert result.skipped == 4
    assert analytics["total"] == 2
    assert analytics["net_pnl"] == 3.0
