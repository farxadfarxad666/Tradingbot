from __future__ import annotations

from datetime import datetime, time, timezone
import os
from typing import Any

from xauusd_system.models import AccountState


BOT_MAGIC = 260427
BOT_COMMENT_MARKER = "xauusd"

_DEFAULT_SYMBOL_CANDIDATES = ("GOLD", "XAUUSD", "XAUUSD.", "GOLD#")


class MT5AccountReader:
    def __init__(self, symbol: str = "GOLD", terminal_path: str | None = None, contract_size: float = 100.0) -> None:
        self._requested_symbol = symbol
        self.symbol = symbol
        self.terminal_path = terminal_path or os.getenv("MT5_PATH")
        self.contract_size = contract_size
        self.mt5: Any | None = None

    def __enter__(self) -> "MT5AccountReader":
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
        self.symbol = self._resolve_symbol()

    def shutdown(self) -> None:
        if self.mt5 is not None:
            self.mt5.shutdown()

    def account_state(self) -> AccountState:
        mt5 = self._require_mt5()
        account = mt5.account_info()
        if account is None:
            raise RuntimeError("No MT5 account is connected.")

        all_positions = list(mt5.positions_get(symbol=self.symbol) or [])
        positions = [position for position in all_positions if _is_bot_managed_position(position)]
        # Bot-owned positions whose SL was removed (manually or by error) are
        # excluded from `positions` above — they look manual to the bot, so
        # neither the risk engine nor position_guard touches them. Counting
        # them separately keeps that dead-zone observable to operators.
        bot_unprotected = sum(
            1
            for position in all_positions
            if _has_bot_identity(position)
            and float(getattr(position, "sl", 0.0) or 0.0) <= 0
        )
        now = datetime.now(timezone.utc)
        day_start = datetime.combine(now.date(), time.min, tzinfo=timezone.utc)
        month_start = datetime(now.year, now.month, 1, tzinfo=timezone.utc)
        day_deals = list(mt5.history_deals_get(day_start, now) or [])
        month_deals = list(mt5.history_deals_get(month_start, now) or [])

        # AutoTrading client-side flag. If the operator turned off the
        # "AutoTrading" button in the MT5 terminal, every order_send and
        # position modify in this process is rejected — but data reads still
        # work, so the bot would otherwise discover the failure only when an
        # order is rejected. Surfacing it on every account_state lets
        # trader_loop / position_guard alert immediately.
        terminal_trade_allowed = True
        try:
            term = mt5.terminal_info()
            if term is not None:
                terminal_trade_allowed = bool(getattr(term, "trade_allowed", True))
        except Exception:
            terminal_trade_allowed = True

        return AccountState(
            balance=float(account.balance),
            equity=float(account.equity),
            daily_realized_pnl=round(_realized_pnl(day_deals, self.symbol), 2),
            floating_pnl=round(sum(float(position.profit) for position in positions), 2),
            open_risk_amount=round(_open_risk_amount(positions, self.contract_size), 2),
            open_lot_size=round(sum(float(getattr(position, "volume", 0.0) or 0.0) for position in positions), 2),
            open_positions=len(positions),
            positions_without_sl_tp=sum(1 for position in positions if float(position.sl or 0.0) <= 0 or float(position.tp or 0.0) <= 0),
            trades_today=_entry_deal_count(day_deals, self.symbol),
            trades_this_month=_entry_deal_count(month_deals, self.symbol),
            losing_positions_today=_losing_positions_today(day_deals, self.symbol),
            consecutive_losses_today=_consecutive_losses_today(day_deals, self.symbol),
            is_demo=account.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
            terminal_trade_allowed=terminal_trade_allowed,
            bot_positions_unprotected=bot_unprotected,
        )

    def open_bot_position_directions(self) -> set[str]:
        """Return {"BUY"} / {"SELL"} / both for currently open bot positions.

        Used by the trader_loop directional lock (audit 1.2) to refuse opening
        an opposite-direction position and stacking a hedge that consumes 2x
        the risk budget. Counts any bot-identified position (magic + comment),
        including ones whose SL was later stripped — a hedge is a hedge.
        """
        mt5 = self._require_mt5()
        directions: set[str] = set()
        for position in mt5.positions_get(symbol=self.symbol) or []:
            if not _has_bot_identity(position):
                continue
            position_type = int(getattr(position, "type", -1))
            if position_type == 0:
                directions.add("BUY")
            elif position_type == 1:
                directions.add("SELL")
        return directions

    def _resolve_symbol(self) -> str:
        mt5 = self._require_mt5()
        candidates = [self._requested_symbol] + [c for c in _DEFAULT_SYMBOL_CANDIDATES if c != self._requested_symbol]
        for candidate in candidates:
            info = mt5.symbol_info(candidate)
            if info is not None:
                if not info.visible:
                    mt5.symbol_select(candidate, True)
                return candidate
        return self._requested_symbol

    def _require_mt5(self) -> Any:
        if self.mt5 is None:
            raise RuntimeError("MT5 is not connected")
        return self.mt5


def _realized_pnl(deals: list[Any], symbol: str) -> float:
    total = 0.0
    for deal in deals:
        if getattr(deal, "symbol", "") != symbol:
            continue
        if not _is_bot_deal(deal):
            continue
        total += float(getattr(deal, "profit", 0.0) or 0.0)
        total += float(getattr(deal, "commission", 0.0) or 0.0)
        total += float(getattr(deal, "swap", 0.0) or 0.0)
    return total


def _losing_positions_today(deals: list[Any], symbol: str) -> int:
    """Count distinct positions that closed today with negative net PnL.

    A position can have multiple partial-close deals; we group by
    position_id and aggregate profit+commission+swap. A position counts
    as losing if its net cashflow today is < 0. Only bot-identified
    deals on the target symbol are considered.
    """
    per_position: dict[int, float] = {}
    seen_close: set[int] = set()
    for deal in deals:
        if getattr(deal, "symbol", "") != symbol:
            continue
        if not _is_bot_deal(deal):
            continue
        position_id = int(getattr(deal, "position_id", 0) or 0)
        if position_id <= 0:
            continue
        entry = int(getattr(deal, "entry", -1))
        if entry == 1:
            seen_close.add(position_id)
        cashflow = (
            float(getattr(deal, "profit", 0.0) or 0.0)
            + float(getattr(deal, "commission", 0.0) or 0.0)
            + float(getattr(deal, "swap", 0.0) or 0.0)
        )
        per_position[position_id] = per_position.get(position_id, 0.0) + cashflow
    return sum(1 for pid in seen_close if per_position.get(pid, 0.0) < 0.0)


def _consecutive_losses_today(deals: list[Any], symbol: str) -> int:
    """Count consecutive losing positions today, walking back from the most
    recent close. Stops at the first winning position.

    Group deals by position_id, compute net cashflow per position, order by
    last close time, then walk in reverse: every position with net < 0 in
    streak counts; the first non-negative break the streak.
    """
    per_position: dict[int, dict[str, Any]] = {}
    for deal in deals:
        if getattr(deal, "symbol", "") != symbol:
            continue
        if not _is_bot_deal(deal):
            continue
        position_id = int(getattr(deal, "position_id", 0) or 0)
        if position_id <= 0:
            continue
        entry = int(getattr(deal, "entry", -1))
        cashflow = (
            float(getattr(deal, "profit", 0.0) or 0.0)
            + float(getattr(deal, "commission", 0.0) or 0.0)
            + float(getattr(deal, "swap", 0.0) or 0.0)
        )
        slot = per_position.setdefault(position_id, {"pnl": 0.0, "last_close": 0, "has_close": False})
        slot["pnl"] += cashflow
        if entry == 1:
            slot["has_close"] = True
            t = int(getattr(deal, "time", 0) or 0)
            if t > slot["last_close"]:
                slot["last_close"] = t

    closed = [(pid, info) for pid, info in per_position.items() if info["has_close"]]
    closed.sort(key=lambda kv: kv[1]["last_close"], reverse=True)
    streak = 0
    for _pid, info in closed:
        if info["pnl"] < 0:
            streak += 1
        else:
            break
    return streak


def _entry_deal_count(deals: list[Any], symbol: str) -> int:
    count = 0
    for deal in deals:
        if getattr(deal, "symbol", "") != symbol:
            continue
        if not _is_bot_deal(deal):
            continue
        entry = int(getattr(deal, "entry", -1))
        if entry in {0, 2}:
            count += 1
    return count


def _open_risk_amount(positions: list[Any], contract_size: float) -> float:
    total = 0.0
    for position in positions:
        sl = float(getattr(position, "sl", 0.0) or 0.0)
        if sl <= 0:
            continue
        price_open = float(getattr(position, "price_open", 0.0) or 0.0)
        position_type = int(getattr(position, "type", -1))
        volume = float(getattr(position, "volume", 0.0) or 0.0)
        if position_type == 0:
            risk_distance = max(price_open - sl, 0.0)
        elif position_type == 1:
            risk_distance = max(sl - price_open, 0.0)
        else:
            risk_distance = abs(price_open - sl)
        total += risk_distance * volume * contract_size
    return total


def _is_bot_managed_position(position: Any) -> bool:
    """Only bot-owned protected positions count toward autonomous risk state.

    Operator rule: unprotected/no-SL GOLD positions are manual and must not
    cause the bot to protect, close, pyramid against, or block itself.
    """

    sl = float(getattr(position, "sl", 0.0) or 0.0)
    if sl <= 0:
        return False
    return _has_bot_identity(position)


def _is_bot_deal(deal: Any) -> bool:
    return _has_bot_identity(deal)


def _has_bot_identity(item: Any) -> bool:
    magic = int(getattr(item, "magic", 0) or 0)
    comment = str(getattr(item, "comment", "") or "").lower()
    return magic == BOT_MAGIC and BOT_COMMENT_MARKER in comment
