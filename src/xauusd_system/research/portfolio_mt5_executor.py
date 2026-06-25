"""Real MT5 order execution for the live portfolio trader.

This is the ONLY place that touches real money. It translates the portfolio
trader's intent (open a position of direction X on symbol S with stop at P,
risking R dollars) into actual MT5 market orders, and keeps the broker-side
stop-loss trailing as the trader moves its stop. Design choices made for safety:

* **Broker-side stops.** Every position is opened WITH its stop-loss attached on
  the broker. If this process crashes, the broker still closes the trade at the
  stop — the account is never left unprotected.
* **Authoritative lot sizing.** Lot size comes from MT5 `symbol_info`
  (`trade_tick_value`, `trade_tick_size`, volume min/step/max) so risk is correct
  for every instrument regardless of contract size or quote currency.
* **dry_run default.** With `dry_run=True` it computes and logs exactly what it
  WOULD send, but sends nothing. Flip to `dry_run=False` only for real orders.
* **magic number.** All orders carry one magic so reconciliation only ever
  touches this strategy's positions, never anything you opened by hand.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from xauusd_system.research import db

MAGIC = 770_001


@dataclass
class MT5Executor:
    dry_run: bool = True
    deviation: int = 30  # max slippage in points
    magic: int = MAGIC
    log: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self._mt5 = None
        self._sym: dict[str, str] = {}

    # ------------------------------------------------------------------ infra
    def _ensure(self):
        if self._mt5 is None:
            import MetaTrader5 as mt5  # lazy: only when actually executing

            if not mt5.initialize():
                raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
            self._mt5 = mt5
            with db.connect() as conn:
                rows = conn.execute(
                    "SELECT symbol, mt5_symbol FROM market.instruments WHERE mt5_symbol IS NOT NULL"
                ).fetchall()
            self._sym = {s: m for s, m in rows}
        return self._mt5

    def shutdown(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()
            self._mt5 = None

    def mt5_symbol(self, symbol: str) -> str:
        return self._sym.get(symbol, symbol)

    def our_symbol(self, mt5_symbol: str) -> str | None:
        """Reverse of mt5_symbol: broker symbol -> our canonical symbol. Used to
        adopt an orphaned broker position (known only by its mt5 symbol) back into
        state. None if the broker symbol isn't one of ours."""
        self._ensure()  # populate self._sym
        for s, m in self._sym.items():
            if m == mt5_symbol:
                return s
        return None

    def bot_realized_pnl(self, since) -> float:
        """Sum of THIS strategy's realized P&L (magic) for deals after `since` (a
        tz-aware datetime). The bot's own contribution only — manual / other-strategy
        trading on the same account is excluded, so the bot's notional equity tracks
        only its own results."""
        mt5 = self._ensure()
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(since, now + timedelta(days=1))
        return sum(float(d.profit) + float(getattr(d, "swap", 0.0)) + float(getattr(d, "commission", 0.0))
                   for d in (deals or []) if d.magic == self.magic)

    def bot_floating_pnl(self) -> float:
        """Floating P&L of THIS strategy's OPEN positions only (magic-filtered)."""
        return sum(float(p.profit) for p in self.open_tickets().values())

    def first_bot_deal_time(self, lookback_days: int = 365):
        """UTC datetime of the EARLIEST magic-770001 deal in the lookback, or None if
        the bot has never traded. Used on a (re-)transition to anchor bot-scoped
        tracking at the bot's real history — so a lost/reset state file can't make the
        bot forget its drawdown and resume into a blown notional."""
        mt5 = self._ensure()
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(now - timedelta(days=lookback_days), now + timedelta(days=1))
        ours = [d for d in (deals or []) if d.magic == self.magic]
        if not ours:
            return None
        return datetime.fromtimestamp(min(d.time for d in ours), timezone.utc)

    def realized_exit(self, ticket: int) -> dict | None:
        """Actual close price + net realized PnL for a CLOSED position, from broker
        deal history. Booking a broker-closed leg at this REAL fill (not the assumed
        trailed-stop level) keeps the trade ledger honest on gaps / manual closes /
        margin stop-outs, where the real exit differs from the stop. None if history
        isn't available yet (caller falls back to the stop level)."""
        mt5 = self._ensure()
        try:
            deals = mt5.history_deals_get(position=int(ticket))
        except Exception:
            return None
        if not deals:
            return None
        pnl = sum(float(d.profit) + float(getattr(d, "swap", 0.0)) + float(getattr(d, "commission", 0.0))
                  for d in deals)
        outs = [d for d in deals if getattr(d, "entry", 0) == 1]  # DEAL_ENTRY_OUT
        exit_price = float(outs[-1].price) if outs else float(deals[-1].price)
        return {"exit_price": exit_price, "pnl": round(pnl, 2)}

    def account_balance(self) -> float | None:
        mt5 = self._ensure()
        ai = mt5.account_info()
        return float(ai.balance) if ai else None

    def account_equity(self) -> float | None:
        """Equity = balance + floating P&L of all open positions. This is what
        the FTMO daily-loss limit is measured against (an open book bleeding
        unrealised loss can breach the daily cap before anything closes)."""
        mt5 = self._ensure()
        ai = mt5.account_info()
        return float(ai.equity) if ai else None

    def _filling(self, mt5, info):
        # symbol_info.filling_mode is a bitmask (the MT5 python module does NOT
        # expose SYMBOL_FILLING_* constants): bit0=FOK, bit1=IOC.
        mode = getattr(info, "filling_mode", 0)
        if mode & 1:  # FOK
            return mt5.ORDER_FILLING_FOK
        if mode & 2:  # IOC
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    # --------------------------------------------------------------- sizing
    def _loss_per_lot(self, symbol: str, entry: float, stop: float, direction: str) -> float | None:
        """Authoritative loss of ONE lot stopped out at `stop`, in account
        currency. Uses MT5 order_calc_profit — correct for every instrument
        including JPY-quoted ones (manual tick_value math is wrong for those)."""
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

    # ---------------------------------------------------------------- orders
    def open(self, symbol: str, direction: str, lot: float, stop_price: float) -> dict | None:
        """Send a market order with an attached stop, retrying on requote.
        Returns dict with ticket + ACTUAL filled price/volume (partial fills are
        booked at their real size, not the intended lot)."""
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
            if tick is None:  # transient feed gap on a retry — don't deref None
                self.log.append(f"open {symbol}: no tick (attempt {attempt})")
                continue
            price = tick.ask if direction == "BUY" else tick.bid
            req = {
                "action": mt5.TRADE_ACTION_DEAL, "symbol": ms, "volume": float(lot), "type": otype,
                "price": float(price), "sl": float(stop_price), "deviation": self.deviation + attempt * 10,
                "magic": self.magic, "comment": "portfolio", "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": self._filling(mt5, info),
            }
            last = mt5.order_send(req)
            if last is not None and last.retcode in done:
                filled = float(last.volume) if getattr(last, "volume", 0) else float(lot)
                ticket = self._position_ticket(last, ms, expected_volume=filled)
                tag = " PARTIAL" if last.retcode != mt5.TRADE_RETCODE_DONE else ""
                self.log.append(f"OPEN{tag} {symbol}/{ms} {direction} {filled}lot @ {last.price:.2f} "
                                f"sl {stop_price:.2f} #{ticket}")
                return {"dry_run": False, "ticket": ticket, "price": float(last.price), "lot": filled}
            if last is None or last.retcode not in self._retry_codes(mt5):
                break  # non-retryable failure
        self.log.append(f"open {symbol} FAILED retcode={getattr(last,'retcode',None)} {mt5.last_error()}")
        return None

    def close(self, symbol: str, ticket: int, volume: float, direction: str) -> bool:
        """Market-close a position by ticket (opposite side), retrying on requote."""
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        if self.dry_run:
            self.log.append(f"DRYRUN close {symbol} #{ticket} {volume}lot")
            return True
        info = mt5.symbol_info(ms)
        if info is None:  # mirror open()'s guard — a None symbol_info would pick the
            self.log.append(f"close {symbol} #{ticket}: no symbol info")  # wrong filling mode
            return False
        otype = mt5.ORDER_TYPE_SELL if direction == "BUY" else mt5.ORDER_TYPE_BUY
        done = {mt5.TRADE_RETCODE_DONE, getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", -1)}
        last = None
        for attempt in range(4):
            tick = mt5.symbol_info_tick(ms)
            if tick is None:  # transient feed gap — don't deref None; retry this attempt
                self.log.append(f"close {symbol} #{ticket}: no tick (attempt {attempt})")
                continue
            price = tick.bid if direction == "BUY" else tick.ask
            req = {
                "action": mt5.TRADE_ACTION_DEAL, "symbol": ms, "volume": float(volume), "type": otype,
                "position": int(ticket), "price": float(price), "deviation": self.deviation + attempt * 10,
                "magic": self.magic, "comment": "portfolio-close", "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": self._filling(mt5, info),
            }
            last = mt5.order_send(req)
            if last is not None and last.retcode in done:
                self.log.append(f"CLOSE {symbol} #{ticket} {volume}lot @ {last.price:.2f}")
                return True
            if last is None or last.retcode not in self._retry_codes(mt5):
                break
        self.log.append(f"close {symbol} #{ticket} FAILED retcode={getattr(last,'retcode',None)} {mt5.last_error()}")
        return False

    def close_all(self) -> int:
        """Market-close every position this strategy holds. Returns count closed.

        Each leg is isolated: a failure (or an unexpected raise) on one position
        must NOT abort the flatten of the others — during a kill-switch this runs
        on a correlated red book and every remaining leg still needs closing."""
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
        """Resolve the position id from the send result (authoritative), with a
        volume-matched newest-magic fallback.

        history_deals_get can lag immediately post-fill, so retry it a few times
        before falling back. The fallback prefers a same-magic position whose volume
        matches the just-filled lot (so it can't grab a DIFFERENT brick that opened on
        the same symbol in the same cycle). Still logged loudly; if it ever binds the
        wrong ticket, the trader's orphan-adoption + reconcile catches the leftover."""
        mt5 = self._ensure()
        for _ in range(3):
            try:
                deals = mt5.history_deals_get(ticket=res.deal)
                if deals:
                    return deals[0].position_id
            except Exception:
                pass
        fallback = self._newest_ticket(ms, expected_volume)
        self.log.append(f"⚠ ticket resolve fell back to newest-magic #{fallback} on {ms} "
                        f"(deal {getattr(res, 'deal', '?')} history lagged) — verify in reconcile")
        return fallback

    def _newest_ticket(self, ms: str, expected_volume: float | None = None) -> int | None:
        mt5 = self._ensure()
        pos = mt5.positions_get(symbol=ms)
        ours = [p for p in (pos or []) if p.magic == self.magic]
        if expected_volume is not None:  # disambiguate by the just-filled volume
            matched = [p for p in ours if abs(float(p.volume) - float(expected_volume)) < 1e-6]
            if matched:
                ours = matched
        return max((p.ticket for p in ours), default=None)

    def modify_stop(self, symbol: str, ticket: int, new_stop: float) -> bool:
        """Push a tightened broker-side stop, retrying on requote.

        The trail-stop is the position's crash protection; a single-shot send that
        loses a requote during fast movement would leave the broker stop at its
        previous, looser level until the next FULL cycle (~600s) — exactly when
        volatility (the reason to tighten) is highest. Retry like open()/close().
        TRADE_RETCODE_NO_CHANGES (stop already at this level) counts as success."""
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        if self.dry_run:
            self.log.append(f"DRYRUN modify {symbol} #{ticket} sl->{new_stop:.2f}")
            return True
        ok_codes = {mt5.TRADE_RETCODE_DONE, getattr(mt5, "TRADE_RETCODE_NO_CHANGES", -2)}
        req = {"action": mt5.TRADE_ACTION_SLTP, "symbol": ms, "position": int(ticket), "sl": float(new_stop)}
        res = None
        for _ in range(4):
            res = mt5.order_send(req)
            if res is not None and res.retcode in ok_codes:
                return True
            if res is None or res.retcode not in self._retry_codes(mt5):
                break  # non-retryable failure
        self.log.append(f"modify {symbol} #{ticket} FAILED retcode={getattr(res,'retcode',None)}")
        return False

    def open_tickets(self) -> dict[int, object]:
        """Position-id -> position for every position this strategy holds."""
        mt5 = self._ensure()
        pos = mt5.positions_get()
        return {p.ticket: p for p in (pos or []) if p.magic == self.magic}
