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

    def account_balance(self) -> float | None:
        mt5 = self._ensure()
        ai = mt5.account_info()
        return float(ai.balance) if ai else None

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
    def lot_for(self, symbol: str, entry: float, stop: float, risk_money: float) -> float | None:
        """Lot whose loss at `stop` equals `risk_money`, clamped to broker limits."""
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        mt5.symbol_select(ms, True)
        info = mt5.symbol_info(ms)
        if info is None:
            return None
        tick_size = info.trade_tick_size or info.point
        tick_value = info.trade_tick_value
        sd = abs(entry - stop)
        if sd <= 0 or tick_value <= 0 or tick_size <= 0:
            return None
        loss_per_lot = sd / tick_size * tick_value
        if loss_per_lot <= 0:
            return None
        step = info.volume_step or 0.01
        lot = math.floor((risk_money / loss_per_lot) / step) * step
        lot = max(info.volume_min, min(info.volume_max, lot))
        return round(lot, 2)

    def risk_for(self, symbol: str, entry: float, stop: float, lot: float) -> float:
        """Actual dollars at risk if `lot` is stopped out — accounts for min-lot floor."""
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        info = mt5.symbol_info(ms)
        if info is None:
            return 0.0
        tick_size = info.trade_tick_size or info.point
        tick_value = info.trade_tick_value
        if tick_size <= 0:
            return 0.0
        return abs(entry - stop) / tick_size * tick_value * lot

    # ---------------------------------------------------------------- orders
    def open(self, symbol: str, direction: str, lot: float, stop_price: float) -> dict | None:
        """Send a market order with an attached stop. Returns dict with ticket/price."""
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        mt5.symbol_select(ms, True)
        info = mt5.symbol_info(ms)
        tick = mt5.symbol_info_tick(ms)
        if info is None or tick is None:
            self.log.append(f"open {symbol}: no symbol/tick info")
            return None
        price = tick.ask if direction == "BUY" else tick.bid
        otype = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
        req = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": ms, "volume": float(lot), "type": otype,
            "price": float(price), "sl": float(stop_price), "deviation": self.deviation,
            "magic": self.magic, "comment": "portfolio", "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling(mt5, info),
        }
        if self.dry_run:
            self.log.append(f"DRYRUN open {symbol}/{ms} {direction} {lot}lot @~{price:.2f} sl {stop_price:.2f}")
            return {"dry_run": True, "ticket": None, "price": price, "lot": lot}
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            self.log.append(f"open {symbol} FAILED retcode={getattr(res,'retcode',None)} {mt5.last_error()}")
            return None
        ticket = self._newest_ticket(ms)
        self.log.append(f"OPEN {symbol}/{ms} {direction} {lot}lot @ {res.price:.2f} sl {stop_price:.2f} #{ticket}")
        return {"dry_run": False, "ticket": ticket, "price": float(res.price), "lot": float(lot)}

    def _newest_ticket(self, ms: str) -> int | None:
        mt5 = self._ensure()
        pos = mt5.positions_get(symbol=ms)
        ours = [p for p in (pos or []) if p.magic == self.magic]
        return max((p.ticket for p in ours), default=None)

    def modify_stop(self, symbol: str, ticket: int, new_stop: float) -> bool:
        mt5 = self._ensure()
        ms = self.mt5_symbol(symbol)
        if self.dry_run:
            self.log.append(f"DRYRUN modify {symbol} #{ticket} sl->{new_stop:.2f}")
            return True
        req = {"action": mt5.TRADE_ACTION_SLTP, "symbol": ms, "position": int(ticket), "sl": float(new_stop)}
        res = mt5.order_send(req)
        ok = res is not None and res.retcode == mt5.TRADE_RETCODE_DONE
        if not ok:
            self.log.append(f"modify {symbol} #{ticket} FAILED retcode={getattr(res,'retcode',None)}")
        return ok

    def open_tickets(self) -> dict[int, object]:
        """Position-id -> position for every position this strategy holds."""
        mt5 = self._ensure()
        pos = mt5.positions_get()
        return {p.ticket: p for p in (pos or []) if p.magic == self.magic}
