"""Real MT5 order execution for the live portfolio trader."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from xauusd_system.research import db

MAGIC = 770_001


class MT5Down(RuntimeError):
    """An MT5 read returned None / the terminal isn't connected — a FAULT, distinct"""


@dataclass
class MT5Executor:
    dry_run: bool = True
    deviation: int = 30
    magic: int = MAGIC
    log: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self._mt5 = None
        self._sym: dict[str, str] = {}

    def _connect(self, mt5) -> None:
        if not mt5.initialize():
            raise MT5Down(f"MT5 initialize failed: {mt5.last_error()}")
        self._mt5 = mt5
        with db.connect() as conn:
            rows = conn.execute(
                "SELECT symbol, mt5_symbol FROM market.instruments WHERE mt5_symbol IS NOT NULL"
            ).fetchall()
        self._sym = {s: m for s, m in rows}

    def _alive(self, mt5) -> bool:
        """True only if the cached session is up AND logged in to the trade server."""
        try:
            ti = mt5.terminal_info()
            return bool(ti and getattr(ti, "connected", False) and mt5.account_info() is not None)
        except Exception:
            return False

    def _ensure(self):
        import MetaTrader5 as mt5

        if self._mt5 is not None and not self._alive(self._mt5):
            self.log.append("MT5 session not connected — re-initializing")
            try:
                self._mt5.shutdown()
            except Exception:  # pragma: no cover - defensive
                pass
            self._mt5 = None
        if self._mt5 is None:
            self._connect(mt5)
            if not self._alive(mt5):
                raise MT5Down(f"MT5 connected=false after initialize: {mt5.last_error()}")
        return self._mt5

    def shutdown(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()
            self._mt5 = None

    def mt5_symbol(self, symbol: str) -> str:
        return self._sym.get(symbol, symbol)

    def our_symbol(self, mt5_symbol: str) -> str | None:
        """Reverse of mt5_symbol: broker symbol -> our canonical symbol. Used to"""
        self._ensure()
        for s, m in self._sym.items():
            if m == mt5_symbol:
                return s
        return None

    def bot_realized_pnl(self, since) -> float:
        """Sum of THIS strategy's realized P&L (magic) for deals after `since` (a"""
        mt5 = self._ensure()
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(since, now + timedelta(days=1))
        if deals is None:
            raise MT5Down(f"history_deals_get returned None: {mt5.last_error()}")
        return sum(float(d.profit) + float(getattr(d, "swap", 0.0)) + float(getattr(d, "commission", 0.0))
                   for d in deals if d.magic == self.magic)

    def bot_floating_pnl(self) -> float:
        """Floating P&L of THIS strategy's OPEN positions only (magic-filtered)."""
        return sum(float(p.profit) for p in self.open_tickets().values())

    def first_bot_deal_time(self, lookback_days: int = 365):
        """UTC datetime of the EARLIEST magic-770001 deal in the lookback, or None if"""
        mt5 = self._ensure()
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(now - timedelta(days=lookback_days), now + timedelta(days=1))
        if deals is None:
            raise MT5Down(f"history_deals_get returned None: {mt5.last_error()}")
        ours = [d for d in deals if d.magic == self.magic]
        if not ours:
            return None
        return datetime.fromtimestamp(min(d.time for d in ours), timezone.utc)

    def bot_equity_peak(self, since, base: float) -> float:
        """Running MAX of (base + cumulative bot realized P&L) over the bot's deals after"""
        mt5 = self._ensure()
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(since, now + timedelta(days=1))
        if deals is None:
            raise MT5Down(f"history_deals_get returned None: {mt5.last_error()}")
        ours = sorted((d for d in deals if d.magic == self.magic), key=lambda d: d.time)
        peak, cum = float(base), 0.0
        for d in ours:
            cum += float(d.profit) + float(getattr(d, "swap", 0.0)) + float(getattr(d, "commission", 0.0))
            peak = max(peak, float(base) + cum)
        return peak

    def realized_exit(self, ticket: int) -> dict | None:
        """Actual close price + net realized PnL for a CLOSED position, from broker"""
        mt5 = self._ensure()
        try:
            deals = mt5.history_deals_get(position=int(ticket))
        except Exception:
            return None
        if not deals:
            return None
        pnl = sum(float(d.profit) + float(getattr(d, "swap", 0.0)) + float(getattr(d, "commission", 0.0))
                  for d in deals)
        outs = [d for d in deals if getattr(d, "entry", 0) == 1]
        exit_price = float(outs[-1].price) if outs else float(deals[-1].price)
        return {"exit_price": exit_price, "pnl": round(pnl, 2)}

    def account_balance(self) -> float | None:
        mt5 = self._ensure()
        ai = mt5.account_info()
        return float(ai.balance) if ai else None

    def account_equity(self) -> float | None:
        """Equity = balance + floating P&L of all open positions. This is what"""
        mt5 = self._ensure()
        ai = mt5.account_info()
        return float(ai.equity) if ai else None

    def _filling(self, mt5, info):
        mode = getattr(info, "filling_mode", 0)
        if mode & 1:
            return mt5.ORDER_FILLING_FOK
        if mode & 2:
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    def _loss_per_lot(self, symbol: str, entry: float, stop: float, direction: str) -> float | None:
        """Authoritative loss of ONE lot stopped out at `stop`, in account"""
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        mt5.symbol_select(ms, True)
        otype = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
        profit = mt5.order_calc_profit(otype, ms, 1.0, float(entry), float(stop))
        if profit is None:
            return None
        return abs(profit)

    def lot_for(self, symbol: str, entry: float, stop: float, risk_money: float,
                direction: str = "BUY") -> float | None:
        """Lot whose loss at `stop` equals `risk_money`, clamped to broker limits."""
        mt5 = self._ensure()
        info = mt5.symbol_info(self.mt5_symbol(symbol))
        loss_per_lot = self._loss_per_lot(symbol, entry, stop, direction)
        if info is None or not loss_per_lot or loss_per_lot <= 0:
            return None
        step = info.volume_step or 0.01
        lot = math.floor((risk_money / loss_per_lot) / step) * step
        lot = max(info.volume_min, min(info.volume_max, lot))
        return round(lot, 2)

    def risk_for(self, symbol: str, entry: float, stop: float, lot: float,
                 direction: str = "BUY") -> float:
        """Actual dollars at risk if `lot` is stopped out — accounts for min-lot floor."""
        loss_per_lot = self._loss_per_lot(symbol, entry, stop, direction)
        return (loss_per_lot or 0.0) * lot

    def _retry_codes(self, mt5) -> set:
        return {mt5.TRADE_RETCODE_REQUOTE, mt5.TRADE_RETCODE_PRICE_CHANGED, mt5.TRADE_RETCODE_PRICE_OFF}

    def _normalize_stop(self, mt5, ms, info, sl: float, direction: str) -> float:
        """Round the SL to the symbol's digits and push it to at least the broker's"""
        point = getattr(info, "point", 0.0) or 0.0
        level = getattr(info, "trade_stops_level", 0) or 0
        tick = mt5.symbol_info_tick(ms)
        if tick is not None and point > 0 and level > 0:
            min_dist = level * point
            if direction == "BUY":
                sl = min(float(sl), float(tick.bid) - min_dist)
            else:
                sl = max(float(sl), float(tick.ask) + min_dist)
        digits = getattr(info, "digits", None)
        return round(float(sl), int(digits)) if digits is not None else float(sl)

    def open(self, symbol: str, direction: str, lot: float, stop_price: float) -> dict | None:
        """Send a market order with an attached stop, retrying on requote."""
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        mt5.symbol_select(ms, True)
        info = mt5.symbol_info(ms)
        if info is None or mt5.symbol_info_tick(ms) is None:
            self.log.append(f"open {symbol}: no symbol/tick info")
            return None
        otype = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
        if self.dry_run:
            tick = mt5.symbol_info_tick(ms)
            price = tick.ask if direction == "BUY" else tick.bid
            self.log.append(f"DRYRUN open {symbol}/{ms} {direction} {lot}lot @~{price:.2f} sl {stop_price:.2f}")
            return {"dry_run": True, "ticket": None, "price": price, "lot": lot}
        done = {mt5.TRADE_RETCODE_DONE, getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", -1)}
        last = None
        for attempt in range(4):
            tick = mt5.symbol_info_tick(ms)
            if tick is None:
                self.log.append(f"open {symbol}: no tick (attempt {attempt})")
                continue
            price = tick.ask if direction == "BUY" else tick.bid
            sl = self._normalize_stop(mt5, ms, info, stop_price, direction)
            req = {
                "action": mt5.TRADE_ACTION_DEAL, "symbol": ms, "volume": float(lot), "type": otype,
                "price": float(price), "sl": sl, "deviation": self.deviation + attempt * 10,
                "magic": self.magic, "comment": "portfolio", "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": self._filling(mt5, info),
            }
            last = mt5.order_send(req)
            if last is not None and last.retcode in done:
                filled = float(last.volume) if getattr(last, "volume", 0) else float(lot)
                ticket = self._position_ticket(last, ms, expected_volume=filled)
                fill_px = float(last.price)
                if not fill_px and ticket:
                    try:
                        p = self._position_by_ticket(ms, ticket)
                        if p is not None:
                            fill_px = float(p.price_open)
                    except Exception:  # pragma: no cover - MT5 dependent
                        pass
                tag = " PARTIAL" if last.retcode != mt5.TRADE_RETCODE_DONE else ""
                self.log.append(f"OPEN{tag} {symbol}/{ms} {direction} {filled}lot @ {fill_px:.2f} "
                                f"sl {stop_price:.2f} #{ticket}")
                return {"dry_run": False, "ticket": ticket, "price": fill_px, "lot": filled}
            if last is None or last.retcode not in self._retry_codes(mt5):
                break
        self.log.append(f"open {symbol} FAILED retcode={getattr(last,'retcode',None)} {mt5.last_error()}")
        return None

    def _position_by_ticket(self, ms: str, ticket: int):
        """The live broker position for `ticket`, or None if it is gone. Used to"""
        pos = self._mt5.positions_get(ticket=int(ticket))
        if pos is None:
            raise MT5Down(f"positions_get(ticket) returned None: {self._mt5.last_error()}")
        return pos[0] if pos else None

    def close(self, symbol: str, ticket: int, volume: float, direction: str) -> bool:
        """Market-close a position by ticket (opposite side), retrying on requote."""
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        if self.dry_run:
            self.log.append(f"DRYRUN close {symbol} #{ticket} {volume}lot")
            return True
        info = mt5.symbol_info(ms)
        if info is None:
            self.log.append(f"close {symbol} #{ticket}: no symbol info")
            return False
        otype = mt5.ORDER_TYPE_SELL if direction == "BUY" else mt5.ORDER_TYPE_BUY
        done = {mt5.TRADE_RETCODE_DONE, getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", -1)}
        last = None
        for attempt in range(6):
            live = self._position_by_ticket(ms, ticket)
            if live is None:
                return True
            remaining = float(live.volume)
            tick = mt5.symbol_info_tick(ms)
            if tick is None:
                self.log.append(f"close {symbol} #{ticket}: no tick (attempt {attempt})")
                continue
            price = tick.bid if direction == "BUY" else tick.ask
            req = {
                "action": mt5.TRADE_ACTION_DEAL, "symbol": ms, "volume": remaining, "type": otype,
                "position": int(ticket), "price": float(price), "deviation": self.deviation + attempt * 10,
                "magic": self.magic, "comment": "portfolio-close", "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": self._filling(mt5, info),
            }
            last = mt5.order_send(req)
            if last is not None and last.retcode in done:
                tag = " PARTIAL" if last.retcode != mt5.TRADE_RETCODE_DONE else ""
                self.log.append(f"CLOSE{tag} {symbol} #{ticket} {remaining}lot @ {last.price:.2f}")
                continue
            if last is None or last.retcode not in self._retry_codes(mt5):
                break
        if self._position_by_ticket(ms, ticket) is None:
            return True
        self.log.append(f"close {symbol} #{ticket} FAILED retcode={getattr(last,'retcode',None)} {mt5.last_error()}")
        return False

    def close_all(self) -> int:
        """Market-close every position this strategy holds. Returns count closed."""
        closed = 0
        for tk, p in self.open_tickets().items():
            direction = "BUY" if p.type == 0 else "SELL"
            try:
                if self.close(p.symbol, tk, p.volume, direction):
                    closed += 1
            except Exception as exc:  # pragma: no cover - defensive; never abort the sweep
                self.log.append(f"close_all: leg #{tk} raised {type(exc).__name__}: {exc}")
        return closed

    def _position_ticket(self, res, ms: str, expected_volume: float | None = None) -> int | None:
        """Resolve the position id from the send result (authoritative), with a"""
        import time
        mt5 = self._ensure()
        for attempt in range(3):
            try:
                deals = mt5.history_deals_get(ticket=res.deal)
                if deals:
                    return deals[0].position_id
            except Exception:
                pass
            time.sleep(0.15 * (attempt + 1))
        fallback = self._newest_ticket(ms, expected_volume)
        self.log.append(f"ticket resolve fell back to newest-magic #{fallback} on {ms} "
                        f"(deal {getattr(res, 'deal', '?')} history lagged) — verify in reconcile")
        return fallback

    def _newest_ticket(self, ms: str, expected_volume: float | None = None) -> int | None:
        mt5 = self._ensure()
        pos = mt5.positions_get(symbol=ms)
        ours = [p for p in (pos or []) if p.magic == self.magic]
        if expected_volume is not None:
            matched = [p for p in ours if abs(float(p.volume) - float(expected_volume)) < 1e-6]
            if matched:
                ours = matched
        return max((p.ticket for p in ours), default=None)

    def modify_stop(self, symbol: str, ticket: int, new_stop: float) -> bool:
        """Push a tightened broker-side stop, retrying on requote."""
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        if self.dry_run:
            self.log.append(f"DRYRUN modify {symbol} #{ticket} sl->{new_stop:.2f}")
            return True
        info = mt5.symbol_info(ms)
        if info is not None:
            try:
                live = self._position_by_ticket(ms, ticket)
                direction = "BUY" if (live is not None and live.type == 0) else "SELL"
                new_stop = self._normalize_stop(mt5, ms, info, new_stop, direction)
                cur = float(live.sl) if (live is not None and live.sl) else 0.0
                if cur:
                    loosens = (new_stop < cur) if direction == "BUY" else (new_stop > cur)
                    if loosens:
                        self.log.append(f"modify {symbol} #{ticket}: refused to loosen sl {cur}->{new_stop}")
                        return True
            except Exception:
                digits = getattr(info, "digits", None)
                if digits is not None:
                    new_stop = round(float(new_stop), int(digits))
        ok_codes = {mt5.TRADE_RETCODE_DONE, getattr(mt5, "TRADE_RETCODE_NO_CHANGES", -2)}
        req = {"action": mt5.TRADE_ACTION_SLTP, "symbol": ms, "position": int(ticket), "sl": float(new_stop)}
        res = None
        for _ in range(4):
            res = mt5.order_send(req)
            if res is not None and res.retcode in ok_codes:
                return True
            if res is None or res.retcode not in self._retry_codes(mt5):
                break
        self.log.append(f"modify {symbol} #{ticket} FAILED retcode={getattr(res,'retcode',None)}")
        return False

    def open_tickets(self) -> dict[int, object]:
        """Position-id -> position for every position this strategy holds."""
        mt5 = self._ensure()
        pos = mt5.positions_get()
        if pos is None:
            raise MT5Down(f"positions_get returned None: {mt5.last_error()}")
        return {p.ticket: p for p in pos if p.magic == self.magic}
