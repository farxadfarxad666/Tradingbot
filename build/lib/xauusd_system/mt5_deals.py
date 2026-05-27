from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from typing import Any

from xauusd_system.journal import TradeJournal

BOT_MAGIC = 260427
BOT_COMMENT_MARKER = "xauusd"


@dataclass(frozen=True)
class DealSyncResult:
    symbol: str
    from_time: str
    to_time: str
    scanned: int
    imported: int
    skipped: int
    bot_only: bool = True
    sync_seen_at: str | None = None


class MT5DealSync:
    def __init__(self, symbol: str = "GOLD", terminal_path: str | None = None, journal: TradeJournal | None = None) -> None:
        self.symbol = symbol
        self.terminal_path = terminal_path or os.getenv("MT5_PATH")
        self.journal = journal or TradeJournal()
        self.mt5: Any | None = None

    def __enter__(self) -> "MT5DealSync":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown()

    def connect(self) -> None:
        try:
            import MetaTrader5 as mt5  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("MetaTrader5 package is not installed") from exc
        initialized = mt5.initialize(path=self.terminal_path) if self.terminal_path else mt5.initialize()
        if not initialized:
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
        self.mt5 = mt5

    def shutdown(self) -> None:
        if self.mt5 is not None:
            self.mt5.shutdown()

    def sync(self, *, days: int = 30, to_time: datetime | None = None, bot_only: bool = True) -> DealSyncResult:
        mt5 = self._require_mt5()
        end = to_time or datetime.now(timezone.utc)
        start = end - timedelta(days=max(1, days))
        sync_seen_at = datetime.now(timezone.utc).isoformat()
        deals = list(mt5.history_deals_get(start, end) or [])
        symbol_deals = [deal for deal in deals if str(getattr(deal, "symbol", "")) == self.symbol]
        bot_position_ids = _bot_position_ids(symbol_deals)
        imported = 0
        skipped = 0
        for deal in deals:
            if str(getattr(deal, "symbol", "")) != self.symbol:
                skipped += 1
                continue
            if bot_only and not _is_bot_deal(deal, bot_position_ids):
                skipped += 1
                continue
            self.journal.record_deal_event(
                source="mt5-history-deals",
                ticket=str(getattr(deal, "ticket", "")),
                order_id=_optional_str(getattr(deal, "order", None)),
                position_id=_optional_str(getattr(deal, "position_id", None)),
                deal_time=_deal_time(deal),
                symbol=self.symbol,
                action=_deal_action(mt5, deal),
                entry=_deal_entry(mt5, deal),
                volume=float(getattr(deal, "volume", 0.0) or 0.0),
                price=float(getattr(deal, "price", 0.0) or 0.0),
                profit=float(getattr(deal, "profit", 0.0) or 0.0),
                commission=float(getattr(deal, "commission", 0.0) or 0.0),
                swap=float(getattr(deal, "swap", 0.0) or 0.0),
                magic=_optional_int(getattr(deal, "magic", None)),
                comment=_optional_str(getattr(deal, "comment", None)),
                raw_json=json.dumps(_deal_dict(deal), default=str),
                last_seen_sync_at=sync_seen_at,
            )
            imported += 1
        return DealSyncResult(
            symbol=self.symbol,
            from_time=start.isoformat(),
            to_time=end.isoformat(),
            scanned=len(deals),
            imported=imported,
            skipped=skipped,
            bot_only=bot_only,
            sync_seen_at=sync_seen_at,
        )

    def _require_mt5(self) -> Any:
        if self.mt5 is None:
            raise RuntimeError("MT5 is not connected")
        return self.mt5


def sync_mt5_deals(
    *,
    symbol: str = "GOLD",
    days: int = 30,
    journal: TradeJournal | None = None,
    bot_only: bool = True,
) -> dict[str, Any]:
    with MT5DealSync(symbol=symbol, journal=journal) as syncer:
        return asdict(syncer.sync(days=days, bot_only=bot_only))


def _deal_time(deal: Any) -> datetime:
    raw = getattr(deal, "time", None)
    if raw is None:
        return datetime.now(timezone.utc)
    return datetime.fromtimestamp(int(raw), tz=timezone.utc)


def _deal_action(mt5: Any, deal: Any) -> str:
    deal_type = int(getattr(deal, "type", -1))
    if deal_type == getattr(mt5, "DEAL_TYPE_BUY", 0):
        return "BUY"
    if deal_type == getattr(mt5, "DEAL_TYPE_SELL", 1):
        return "SELL"
    return str(deal_type)


def _deal_entry(mt5: Any, deal: Any) -> str:
    entry = int(getattr(deal, "entry", -1))
    mapping = {
        getattr(mt5, "DEAL_ENTRY_IN", 0): "IN",
        getattr(mt5, "DEAL_ENTRY_OUT", 1): "OUT",
        getattr(mt5, "DEAL_ENTRY_INOUT", 2): "INOUT",
        getattr(mt5, "DEAL_ENTRY_OUT_BY", 3): "OUT_BY",
    }
    return mapping.get(entry, str(entry))


def _optional_str(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _deal_dict(deal: Any) -> dict[str, Any]:
    if hasattr(deal, "_asdict"):
        value = deal._asdict()
        return dict(value) if isinstance(value, dict) else {}
    return {
        key: getattr(deal, key)
        for key in dir(deal)
        if not key.startswith("_") and not callable(getattr(deal, key))
    }


def _bot_position_ids(deals: list[Any]) -> set[str]:
    ids: set[str] = set()
    for deal in deals:
        position_id = getattr(deal, "position_id", None)
        if position_id in {None, ""}:
            continue
        if _is_entry_deal(deal) and _has_bot_entry_identity(deal):
            ids.add(str(position_id))
    return ids


def _is_bot_deal(deal: Any, bot_position_ids: set[str]) -> bool:
    if _is_entry_deal(deal):
        return _has_bot_entry_identity(deal)
    if _has_bot_entry_identity(deal):
        return True
    position_id = getattr(deal, "position_id", None)
    return position_id not in {None, ""} and str(position_id) in bot_position_ids


def _is_entry_deal(deal: Any) -> bool:
    try:
        return int(getattr(deal, "entry", -1)) in {0, 2}
    except (TypeError, ValueError):
        return False


def _has_bot_entry_identity(deal: Any) -> bool:
    try:
        magic = int(getattr(deal, "magic", 0) or 0)
    except (TypeError, ValueError):
        magic = 0
    comment = str(getattr(deal, "comment", "") or "").lower()
    return magic == BOT_MAGIC and BOT_COMMENT_MARKER in comment


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync MT5 history deals into the trading journal.")
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--journal", default="data/journal/trades.sqlite3")
    parser.add_argument(
        "--include-manual",
        action="store_true",
        help="Import manual/non-bot deals too. Default imports strict bot deals only.",
    )
    args = parser.parse_args()
    result = sync_mt5_deals(
        symbol=args.symbol,
        days=args.days,
        journal=TradeJournal(args.journal),
        bot_only=not args.include_manual,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
