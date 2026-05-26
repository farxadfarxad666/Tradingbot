from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

from xauusd_system.env import load_env_file
from xauusd_system.indicators import atr, recent_high, recent_low
from xauusd_system.models import Candle


POSITION_TYPE_BUY = 0
POSITION_TYPE_SELL = 1
BOT_MAGIC = 260427
BOT_COMMENT_MARKER = "xauusd"


@dataclass(frozen=True)
class PositionSnapshot:
    ticket: int
    symbol: str
    type: int
    volume: float
    price_open: float
    price_current: float
    sl: float
    tp: float
    profit: float
    comment: str
    magic: int = 0

    @property
    def side(self) -> str:
        return "BUY" if self.type == POSITION_TYPE_BUY else "SELL"

    @property
    def protected(self) -> bool:
        return self.sl > 0 and self.tp > 0

    @property
    def managed_by_bot(self) -> bool:
        if self.sl <= 0:
            return False
        return self.magic == BOT_MAGIC and BOT_COMMENT_MARKER in self.comment.lower()


@dataclass(frozen=True)
class PositionPlan:
    ticket: int
    symbol: str
    action: str
    reason: str
    sl: float | None = None
    tp: float | None = None


@dataclass(frozen=True)
class PositionActionResult:
    ticket: int
    action: str
    executed: bool
    accepted: bool
    message: str
    symbol: str = ""
    lot_size: float | None = None
    order_id: str | None = None
    requested_price: float | None = None
    filled_price: float | None = None
    slippage: float | None = None
    latency_ms: int | None = None
    spread_at_send: float | None = None
    order_send_retcode: int | None = None
    order_send_comment: str | None = None


_DEFAULT_SYMBOL_CANDIDATES = ("GOLD", "XAUUSD", "XAUUSD.", "GOLD#")


class PositionManager:
    def __init__(self, symbol: str = "GOLD", terminal_path: str | None = None, *, require_demo_account: bool = False) -> None:
        self._requested_symbol = symbol
        self.symbol = symbol
        self.terminal_path = terminal_path or os.getenv("MT5_PATH")
        self.require_demo_account = require_demo_account
        self.mt5: Any | None = None

    def __enter__(self) -> "PositionManager":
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

    def positions(self, *, managed_only: bool = True) -> list[PositionSnapshot]:
        mt5 = self._require_mt5()
        rows = list(mt5.positions_get(symbol=self.symbol) or [])
        positions = [_position_snapshot(row) for row in rows]
        if not managed_only:
            return positions
        return [position for position in positions if position.managed_by_bot]

    def protect_missing_sl_tp(
        self,
        *,
        sl_distance: float = 5.0,
        tp_distance: float = 5.0,
        execute: bool = False,
    ) -> list[PositionActionResult]:
        info = self._symbol_info()
        plans = [
            build_protection_plan(position, sl_distance=sl_distance, tp_distance=tp_distance, digits=info.digits)
            for position in self.positions()
            if not position.protected
        ]
        return [self._apply_sltp_plan(plan, execute=execute) for plan in plans]

    def move_to_breakeven(
        self,
        *,
        min_profit_distance: float = 6.0,
        buffer_distance: float = 0.5,
        execute: bool = False,
    ) -> list[PositionActionResult]:
        info = self._symbol_info()
        plans: list[PositionPlan] = []
        for position in self.positions():
            plan = build_breakeven_plan(
                position,
                min_profit_distance=min_profit_distance,
                buffer_distance=buffer_distance,
                digits=info.digits,
            )
            if plan is not None:
                plans.append(plan)
        return [self._apply_sltp_plan(plan, execute=execute) for plan in plans]

    def apply_trailing_stop(
        self,
        *,
        min_profit_distance: float = 10.0,
        trail_distance: float = 5.0,
        execute: bool = False,
    ) -> list[PositionActionResult]:
        info = self._symbol_info()
        plans: list[PositionPlan] = []
        for position in self.positions():
            plan = build_trailing_plan(
                position,
                min_profit_distance=min_profit_distance,
                trail_distance=trail_distance,
                digits=info.digits,
            )
            if plan is not None:
                plans.append(plan)
        return [self._apply_sltp_plan(plan, execute=execute) for plan in plans]

    def manage_by_r_multiple(
        self,
        *,
        breakeven_at_r: float = 1.00,
        breakeven_buffer_r: float = 0.00,
        lock_at_r: float = 1.50,
        lock_profit_r: float = 0.50,
        trail_start_r: float = 2.00,
        trail_distance_r: float = 0.75,
        target_r: float = 1.50,
        partial_close_at_r: float = 0.50,
        partial_close_fraction: float = 0.50,
        basket_breakeven_at_r: float = 0.25,
        basket_lock_at_r: float = 0.75,
        basket_lock_profit_r: float = 0.10,
        execute: bool = False,
    ) -> list[PositionActionResult]:
        info = self._symbol_info()
        positions = self.positions()
        candles_m15 = self._recent_m15_candles()
        results: list[PositionActionResult] = []
        for position in positions:
            partial_volume = build_partial_close_volume(
                position,
                partial_close_at_r=partial_close_at_r,
                partial_close_fraction=partial_close_fraction,
                target_r=target_r,
                volume_min=float(getattr(info, "volume_min", 0.01) or 0.01),
                volume_step=float(getattr(info, "volume_step", 0.01) or 0.01),
            )
            if partial_volume is not None:
                results.append(
                    self._close_position(
                        position,
                        execute=execute,
                        comment=f"xauusd partial close {partial_close_at_r:.2f}R",
                        volume=partial_volume,
                        action="partial_close",
                    )
                )
        plans_by_ticket: dict[int, PositionPlan] = {}
        for position in positions:
            plan = build_r_multiple_management_plan(
                position,
                breakeven_at_r=breakeven_at_r,
                breakeven_buffer_r=breakeven_buffer_r,
                lock_at_r=lock_at_r,
                lock_profit_r=lock_profit_r,
                trail_start_r=trail_start_r,
                trail_distance_r=trail_distance_r,
                target_r=target_r,
                candles_m15=candles_m15,
                digits=info.digits,
            )
            if plan is not None:
                plans_by_ticket[position.ticket] = plan
        for plan in build_basket_guard_plans(
            positions,
            basket_breakeven_at_r=basket_breakeven_at_r,
            basket_lock_at_r=basket_lock_at_r,
            basket_lock_profit_r=basket_lock_profit_r,
            target_r=target_r,
            contract_size=100.0,
            digits=info.digits,
        ):
            existing = plans_by_ticket.get(plan.ticket)
            plans_by_ticket[plan.ticket] = _best_plan(existing, plan, positions)
        plans = list(plans_by_ticket.values())
        results.extend(self._apply_sltp_plan(plan, execute=execute) for plan in plans)
        return results

    def close_all(self, *, execute: bool = False, comment: str = "xauusd emergency close") -> list[PositionActionResult]:
        return [self._close_position(position, execute=execute, comment=comment) for position in self.positions()]

    def _apply_sltp_plan(self, plan: PositionPlan, *, execute: bool) -> PositionActionResult:
        if not execute:
            return PositionActionResult(plan.ticket, plan.action, False, True, _plan_message(plan))
        mt5 = self._require_mt5()
        self._require_demo_account()
        if not _market_open(mt5, plan.symbol):
            return PositionActionResult(
                plan.ticket,
                plan.action,
                executed=False,
                accepted=True,
                message=f"skipped: market closed for {plan.symbol}",
                symbol=plan.symbol,
            )
        preflight_error = _trade_preflight_error(mt5)
        if preflight_error is not None:
            return PositionActionResult(plan.ticket, plan.action, True, False, preflight_error, symbol=plan.symbol)
        tick = mt5.symbol_info_tick(plan.symbol)
        spread_at_send = float(tick.ask) - float(tick.bid) if tick is not None else None
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": plan.ticket,
            "symbol": plan.symbol,
            "sl": plan.sl or 0.0,
            "tp": plan.tp or 0.0,
        }
        started = perf_counter()
        try:
            result = mt5.order_send(request)
        except Exception as exc:
            return PositionActionResult(
                plan.ticket,
                plan.action,
                True,
                False,
                f"order_send exception: {type(exc).__name__}: {exc}",
                symbol=plan.symbol,
                latency_ms=_latency_ms(started),
                spread_at_send=spread_at_send,
            )
        accepted = result is not None and result.retcode == mt5.TRADE_RETCODE_DONE
        return PositionActionResult(
            plan.ticket,
            plan.action,
            True,
            accepted,
            str(result),
            symbol=plan.symbol,
            order_id=_order_id(result),
            latency_ms=_latency_ms(started),
            spread_at_send=spread_at_send,
            order_send_retcode=_retcode(result),
            order_send_comment=_comment(result),
        )

    def _close_position(
        self,
        position: PositionSnapshot,
        *,
        execute: bool,
        comment: str,
        volume: float | None = None,
        action: str = "close",
    ) -> PositionActionResult:
        close_volume = round(float(volume if volume is not None else position.volume), 2)
        if not execute:
            return PositionActionResult(
                position.ticket,
                action,
                False,
                True,
                f"dry-run {action} {position.side} {close_volume} {position.symbol}",
                symbol=position.symbol,
                lot_size=close_volume,
            )
        mt5 = self._require_mt5()
        self._require_demo_account()
        if not _market_open(mt5, position.symbol):
            return PositionActionResult(
                position.ticket,
                action,
                executed=False,
                accepted=True,
                message=f"skipped: market closed for {position.symbol}",
                symbol=position.symbol,
                lot_size=close_volume,
            )
        preflight_error = _trade_preflight_error(mt5)
        if preflight_error is not None:
            return PositionActionResult(
                position.ticket,
                action,
                True,
                False,
                preflight_error,
                symbol=position.symbol,
                lot_size=close_volume,
            )
        tick = mt5.symbol_info_tick(position.symbol)
        if tick is None:
            return PositionActionResult(position.ticket, "close", True, False, f"no tick for {position.symbol}")
        order_type = mt5.ORDER_TYPE_SELL if position.type == POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
        price = float(tick.bid if position.type == POSITION_TYPE_BUY else tick.ask)
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": position.symbol,
            "volume": close_volume,
            "type": order_type,
            "position": position.ticket,
            "price": price,
            "deviation": 50,
            "magic": 260427,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        started = perf_counter()
        try:
            result = mt5.order_send(request)
        except Exception as exc:
            return PositionActionResult(
                position.ticket,
                action,
                True,
                False,
                f"order_send exception: {type(exc).__name__}: {exc}",
                symbol=position.symbol,
                lot_size=close_volume,
                requested_price=price,
                latency_ms=_latency_ms(started),
                spread_at_send=float(tick.ask) - float(tick.bid),
            )
        accepted = result is not None and result.retcode in {mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_DONE_PARTIAL}
        filled_price = _filled_price(result)
        return PositionActionResult(
            position.ticket,
            action,
            True,
            accepted,
            str(result),
            symbol=position.symbol,
            lot_size=close_volume,
            order_id=_order_id(result),
            requested_price=price,
            filled_price=filled_price,
            slippage=_close_slippage(position, price, filled_price),
            latency_ms=_latency_ms(started),
            spread_at_send=float(tick.ask) - float(tick.bid),
            order_send_retcode=_retcode(result),
            order_send_comment=_comment(result),
        )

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

    def _symbol_info(self):
        mt5 = self._require_mt5()
        info = mt5.symbol_info(self.symbol)
        if info is None:
            raise RuntimeError(f"Missing symbol info for {self.symbol}")
        return info

    def _require_demo_account(self) -> None:
        return

    def _require_mt5(self) -> Any:
        if self.mt5 is None:
            raise RuntimeError("MT5 is not connected")
        return self.mt5

    def _recent_m15_candles(self, count: int = 80) -> list[Candle]:
        mt5 = self._require_mt5()
        timeframe = getattr(mt5, "TIMEFRAME_M15", None)
        if timeframe is None:
            return []
        rows = mt5.copy_rates_from_pos(self.symbol, timeframe, 0, count)
        if rows is None:
            return []
        return [
            Candle(
                time=datetime.fromtimestamp(int(row["time"]), tz=timezone.utc),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                tick_volume=int(row["tick_volume"]),
            )
            for row in rows
        ]


def build_protection_plan(
    position: PositionSnapshot,
    *,
    sl_distance: float,
    tp_distance: float,
    digits: int,
) -> PositionPlan:
    if position.type == POSITION_TYPE_BUY:
        sl = position.sl if position.sl > 0 else position.price_open - sl_distance
        if sl >= position.price_current:
            sl = position.price_current - sl_distance
        tp = position.tp if position.tp > 0 else position.price_open + tp_distance
        if tp <= position.price_current:
            tp = position.price_current + tp_distance
    else:
        sl = position.sl if position.sl > 0 else position.price_open + sl_distance
        if sl <= position.price_current:
            sl = position.price_current + sl_distance
        tp = position.tp if position.tp > 0 else position.price_open - tp_distance
        if tp >= position.price_current:
            tp = position.price_current - tp_distance
    return PositionPlan(
        ticket=position.ticket,
        symbol=position.symbol,
        action="protect",
        reason="missing SL/TP protection",
        sl=round(sl, digits),
        tp=round(tp, digits),
    )


def build_breakeven_plan(
    position: PositionSnapshot,
    *,
    min_profit_distance: float,
    buffer_distance: float,
    digits: int,
) -> PositionPlan | None:
    profit_distance = _profit_distance(position)
    if profit_distance < min_profit_distance:
        return None
    if position.type == POSITION_TYPE_BUY:
        new_sl = round(position.price_open + buffer_distance, digits)
        if position.sl >= new_sl:
            return None
    else:
        new_sl = round(position.price_open - buffer_distance, digits)
        if position.sl > 0 and position.sl <= new_sl:
            return None
    return PositionPlan(
        ticket=position.ticket,
        symbol=position.symbol,
        action="breakeven",
        reason=f"profit distance {profit_distance:.2f} >= {min_profit_distance:.2f}",
        sl=new_sl,
        tp=position.tp if position.tp > 0 else None,
    )


def build_trailing_plan(
    position: PositionSnapshot,
    *,
    min_profit_distance: float,
    trail_distance: float,
    digits: int,
) -> PositionPlan | None:
    profit_distance = _profit_distance(position)
    if profit_distance < min_profit_distance:
        return None
    if position.type == POSITION_TYPE_BUY:
        new_sl = round(position.price_current - trail_distance, digits)
        if new_sl <= position.price_open or position.sl >= new_sl:
            return None
    else:
        new_sl = round(position.price_current + trail_distance, digits)
        if new_sl >= position.price_open or (position.sl > 0 and position.sl <= new_sl):
            return None
    return PositionPlan(
        ticket=position.ticket,
        symbol=position.symbol,
        action="trailing",
        reason=f"profit distance {profit_distance:.2f} >= {min_profit_distance:.2f}",
        sl=new_sl,
        tp=position.tp if position.tp > 0 else None,
    )


def build_r_multiple_management_plan(
    position: PositionSnapshot,
    *,
    breakeven_at_r: float,
    breakeven_buffer_r: float,
    lock_at_r: float = 1.50,
    lock_profit_r: float = 0.50,
    trail_start_r: float = 2.00,
    trail_distance_r: float = 0.75,
    target_r: float = 1.50,
    candles_m15: list[Candle] | None = None,
    digits: int = 2,
) -> PositionPlan | None:
    initial_r = _initial_risk_distance(position, target_r=target_r)
    if initial_r <= 0:
        return None

    profit_r = _profit_distance(position) / initial_r
    next_sl = position.sl if position.sl > 0 else None
    next_tp = position.tp if position.tp > 0 else _target_price(position, initial_r=initial_r, target_r=target_r)
    reason_parts: list[str] = []

    if position.tp <= 0 and next_tp is not None:
        reason_parts.append(f"missing TP: set target {target_r:.2f}R")

    stop_candidates: list[tuple[float, str]] = []
    if profit_r >= breakeven_at_r:
        stop_candidates.append(
            (
                _breakeven_sl(position, initial_r=initial_r, buffer_r=breakeven_buffer_r),
                f"breakeven SL: profit {profit_r:.2f}R >= {breakeven_at_r:.2f}R",
            )
        )
    if profit_r >= lock_at_r:
        stop_candidates.append(
            (
                _breakeven_sl(position, initial_r=initial_r, buffer_r=lock_profit_r),
                f"partial profit lock: profit {profit_r:.2f}R >= {lock_at_r:.2f}R, lock {lock_profit_r:.2f}R",
            )
        )
    if profit_r >= trail_start_r:
        stop_candidates.append(
            (
                _trailing_sl(position, initial_r=initial_r, trail_distance_r=trail_distance_r),
                f"R trailing SL: profit {profit_r:.2f}R >= {trail_start_r:.2f}R",
            )
        )
        structure_sl = _structure_atr_trailing_sl(position, candles_m15 or [], initial_r=initial_r)
        if structure_sl is not None:
            stop_candidates.append(
                (
                    structure_sl,
                    f"structure/ATR trailing SL: profit {profit_r:.2f}R >= {trail_start_r:.2f}R",
                )
            )

    candidate = _best_stop_candidate(position, stop_candidates)
    if candidate is not None:
        candidate_sl = round(candidate[0], digits)
        if _improves_stop(position, candidate_sl):
            next_sl = candidate_sl
            reason_parts.append(candidate[1])

    if not reason_parts:
        return None

    return PositionPlan(
        ticket=position.ticket,
        symbol=position.symbol,
        action="risk_reward",
        reason="; ".join(reason_parts),
        sl=round(next_sl, digits) if next_sl is not None else None,
        tp=round(next_tp, digits) if next_tp is not None else None,
    )


def build_basket_guard_plans(
    positions: list[PositionSnapshot],
    *,
    basket_breakeven_at_r: float,
    basket_lock_at_r: float,
    basket_lock_profit_r: float,
    target_r: float,
    contract_size: float,
    digits: int,
) -> list[PositionPlan]:
    risk_amount = 0.0
    profit_amount = 0.0
    risk_by_ticket: dict[int, float] = {}
    for position in positions:
        initial_r = _initial_risk_distance(position, target_r=target_r)
        if initial_r <= 0:
            continue
        cash_risk = initial_r * position.volume * contract_size
        risk_amount += cash_risk
        risk_by_ticket[position.ticket] = initial_r
        profit_amount += position.profit
    if risk_amount <= 0:
        return []

    basket_r = profit_amount / risk_amount
    if basket_r < basket_breakeven_at_r:
        return []
    lock_r = basket_lock_profit_r if basket_r >= basket_lock_at_r else 0.0
    reason = (
        f"basket guard: basket profit {basket_r:.2f}R >= {basket_lock_at_r:.2f}R, lock {lock_r:.2f}R"
        if lock_r > 0
        else f"basket guard: basket profit {basket_r:.2f}R >= {basket_breakeven_at_r:.2f}R, protect breakeven"
    )

    plans: list[PositionPlan] = []
    for position in positions:
        initial_r = risk_by_ticket.get(position.ticket)
        if initial_r is None:
            continue
        candidate_sl = round(_breakeven_sl(position, initial_r=initial_r, buffer_r=lock_r), digits)
        if not _valid_stop(position, candidate_sl):
            continue
        if not _improves_stop(position, candidate_sl):
            continue
        plans.append(
            PositionPlan(
                ticket=position.ticket,
                symbol=position.symbol,
                action="basket_guard",
                reason=reason,
                sl=candidate_sl,
                tp=position.tp if position.tp > 0 else None,
            )
        )
    return plans


def build_partial_close_volume(
    position: PositionSnapshot,
    *,
    partial_close_at_r: float,
    partial_close_fraction: float,
    target_r: float,
    volume_min: float,
    volume_step: float,
) -> float | None:
    if partial_close_at_r <= 0 or partial_close_fraction <= 0:
        return None
    if position.volume < volume_min * 2:
        return None
    initial_r = _initial_risk_distance(position, target_r=target_r)
    if initial_r <= 0:
        return None
    profit_r = _profit_distance(position) / initial_r
    if profit_r < partial_close_at_r:
        return None
    step = max(volume_step, 0.01)
    raw_volume = position.volume * min(partial_close_fraction, 1.0)
    steps = int(raw_volume / step)
    close_volume = round(steps * step, 2)
    if close_volume < volume_min:
        return None
    remaining = round(position.volume - close_volume, 2)
    if remaining < volume_min:
        close_volume = round(position.volume - volume_min, 2)
    if close_volume < volume_min:
        return None
    return close_volume


def _initial_risk_distance(position: PositionSnapshot, *, target_r: float) -> float:
    if position.type == POSITION_TYPE_BUY and 0 < position.sl < position.price_open:
        return position.price_open - position.sl
    if position.type == POSITION_TYPE_SELL and position.sl > position.price_open:
        return position.sl - position.price_open
    tp_distance = 0.0
    if target_r > 0:
        if position.type == POSITION_TYPE_BUY and position.tp > position.price_open:
            tp_distance = (position.tp - position.price_open) / target_r
        elif position.type == POSITION_TYPE_SELL and 0 < position.tp < position.price_open:
            tp_distance = (position.price_open - position.tp) / target_r
    if tp_distance > 0:
        return tp_distance
    return 0.0


def _target_price(position: PositionSnapshot, *, initial_r: float, target_r: float) -> float | None:
    if target_r <= 0:
        return None
    if position.type == POSITION_TYPE_BUY:
        return position.price_open + initial_r * target_r
    return position.price_open - initial_r * target_r


def _breakeven_sl(position: PositionSnapshot, *, initial_r: float, buffer_r: float) -> float:
    buffer_distance = initial_r * max(buffer_r, 0.0)
    if position.type == POSITION_TYPE_BUY:
        return position.price_open + buffer_distance
    return position.price_open - buffer_distance


def _trailing_sl(position: PositionSnapshot, *, initial_r: float, trail_distance_r: float) -> float:
    trail_distance = initial_r * max(trail_distance_r, 0.0)
    if position.type == POSITION_TYPE_BUY:
        return max(position.price_current - trail_distance, position.price_open)
    return min(position.price_current + trail_distance, position.price_open)


def _structure_atr_trailing_sl(
    position: PositionSnapshot,
    candles_m15: list[Candle],
    *,
    initial_r: float,
    lookback: int = 10,
    atr_multiplier: float = 0.75,
) -> float | None:
    if len(candles_m15) < 3:
        return None
    atr_value = atr(candles_m15, period=14)
    buffer_distance = max(atr_value * atr_multiplier, initial_r * 0.25)
    if position.type == POSITION_TYPE_BUY:
        structure = recent_low(candles_m15, lookback=lookback)
        if structure <= 0:
            return None
        return max(structure - buffer_distance, position.price_open)
    structure = recent_high(candles_m15, lookback=lookback)
    if structure <= 0:
        return None
    return min(structure + buffer_distance, position.price_open)


def _best_stop_candidate(position: PositionSnapshot, candidates: list[tuple[float, str]]) -> tuple[float, str] | None:
    valid = [(sl, reason) for sl, reason in candidates if _valid_stop(position, sl)]
    if not valid:
        return None
    if position.type == POSITION_TYPE_BUY:
        return max(valid, key=lambda item: item[0])
    return min(valid, key=lambda item: item[0])


def _valid_stop(position: PositionSnapshot, candidate_sl: float) -> bool:
    if position.type == POSITION_TYPE_BUY:
        return candidate_sl < position.price_current
    return candidate_sl > position.price_current


def _improves_stop(position: PositionSnapshot, candidate_sl: float) -> bool:
    if position.type == POSITION_TYPE_BUY:
        return candidate_sl > position.sl
    return position.sl <= 0 or candidate_sl < position.sl


def _best_plan(
    current: PositionPlan | None,
    candidate: PositionPlan,
    positions: list[PositionSnapshot],
) -> PositionPlan:
    if current is None:
        return candidate
    position = next((item for item in positions if item.ticket == candidate.ticket), None)
    if position is None or current.sl is None or candidate.sl is None:
        return candidate
    if position.type == POSITION_TYPE_BUY and candidate.sl > current.sl:
        return candidate
    if position.type == POSITION_TYPE_SELL and candidate.sl < current.sl:
        return candidate
    return current


def _profit_distance(position: PositionSnapshot) -> float:
    if position.type == POSITION_TYPE_BUY:
        return position.price_current - position.price_open
    return position.price_open - position.price_current


def _position_snapshot(row: Any) -> PositionSnapshot:
    return PositionSnapshot(
        ticket=int(row.ticket),
        symbol=str(row.symbol),
        type=int(row.type),
        volume=float(row.volume),
        price_open=float(row.price_open),
        price_current=float(row.price_current),
        sl=float(row.sl or 0.0),
        tp=float(row.tp or 0.0),
        profit=float(row.profit),
        comment=str(getattr(row, "comment", "") or ""),
        magic=int(getattr(row, "magic", 0) or 0),
    )


def _plan_message(plan: PositionPlan) -> str:
    return (
        f"dry-run {plan.action} ticket={plan.ticket} symbol={plan.symbol} "
        f"sl={plan.sl} tp={plan.tp} reason={plan.reason}"
    )


def _latency_ms(started: float) -> int:
    return max(0, int(round((perf_counter() - started) * 1000)))


def _retcode(result: Any | None) -> int | None:
    if result is None:
        return None
    retcode = getattr(result, "retcode", None)
    return None if retcode is None else int(retcode)


def _comment(result: Any | None) -> str | None:
    if result is None:
        return None
    comment = getattr(result, "comment", None)
    return None if comment is None else str(comment)


def _order_id(result: Any | None) -> str | None:
    if result is None:
        return None
    order = getattr(result, "order", None)
    return None if not order else str(order)


def _filled_price(result: Any | None) -> float | None:
    if result is None:
        return None
    price = getattr(result, "price", None)
    if price is None:
        return None
    price = float(price)
    return price if price > 0 else None


def _close_slippage(position: PositionSnapshot, requested_price: float, filled_price: float | None) -> float | None:
    if filled_price is None:
        return None
    if position.type == POSITION_TYPE_BUY:
        return requested_price - filled_price
    return filled_price - requested_price


def _trade_preflight_error(mt5: Any) -> str | None:
    terminal_info = _safe_call(getattr(mt5, "terminal_info", None))
    if terminal_info is not None and getattr(terminal_info, "trade_allowed", True) is False:
        return "preflight failed: AutoTrading disabled by client"

    account_info = _safe_call(getattr(mt5, "account_info", None))
    if account_info is not None and getattr(account_info, "trade_allowed", True) is False:
        return "preflight failed: account trading disabled"

    return None


def _market_open(mt5: Any, symbol: str) -> bool:
    """Return True only when the symbol is fully tradeable.

    Cuts down on the weekend/holiday `10018 market closed` retcode noise that
    fills `execution_events` whenever the position manager tries to nudge SL/TP
    on a closed market. Conservative: returns True on missing info so the call
    falls through to the normal `order_send` path rather than getting silently
    skipped.
    """
    try:
        info_fn = getattr(mt5, "symbol_info", None)
        if not callable(info_fn):
            return True
        info = info_fn(symbol)
        if info is None:
            return True
        trade_mode = getattr(info, "trade_mode", None)
        if trade_mode is None:
            return True
        # SYMBOL_TRADE_MODE_FULL = 4 in the MT5 SDK enum; anything else (disabled,
        # close-only, long-only, short-only) means we should not push SL/TP.
        full_mode = getattr(mt5, "SYMBOL_TRADE_MODE_FULL", 4)
        return int(trade_mode) == int(full_mode)
    except Exception:
        return True


def _safe_call(func: Any) -> Any | None:
    if not callable(func):
        return None
    try:
        return func()
    except Exception:
        return None


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Guarded MT5 position manager for XAUUSD/GOLD.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    positions = subparsers.add_parser("positions", help="List current positions.")
    positions.add_argument("--symbol", default="GOLD")

    protect = subparsers.add_parser("protect", help="Add missing SL/TP to unprotected positions.")
    protect.add_argument("--symbol", default="GOLD")
    protect.add_argument("--sl-distance", type=float, default=5.0)
    protect.add_argument("--tp-distance", type=float, default=5.0)
    protect.add_argument("--execute", action="store_true")

    breakeven = subparsers.add_parser("breakeven", help="Move SL to breakeven when profit is enough.")
    breakeven.add_argument("--symbol", default="GOLD")
    breakeven.add_argument("--min-profit-distance", type=float, default=6.0)
    breakeven.add_argument("--buffer-distance", type=float, default=0.5)
    breakeven.add_argument("--execute", action="store_true")

    trailing = subparsers.add_parser("trail", help="Apply a simple trailing stop plan.")
    trailing.add_argument("--symbol", default="GOLD")
    trailing.add_argument("--min-profit-distance", type=float, default=10.0)
    trailing.add_argument("--trail-distance", type=float, default=5.0)
    trailing.add_argument("--execute", action="store_true")

    manage = subparsers.add_parser("manage", help="Manage SL/TP by R-multiple rules.")
    manage.add_argument("--symbol", default="GOLD")
    manage.add_argument("--breakeven-at-r", type=float, default=1.00)
    manage.add_argument("--breakeven-buffer-r", type=float, default=0.00)
    manage.add_argument("--lock-at-r", type=float, default=1.50)
    manage.add_argument("--lock-profit-r", type=float, default=0.50)
    manage.add_argument("--trail-start-r", type=float, default=2.00)
    manage.add_argument("--trail-distance-r", type=float, default=0.75)
    manage.add_argument("--target-r", type=float, default=1.50)
    manage.add_argument("--basket-breakeven-at-r", type=float, default=0.25)
    manage.add_argument("--basket-lock-at-r", type=float, default=0.75)
    manage.add_argument("--basket-lock-profit-r", type=float, default=0.10)
    manage.add_argument("--execute", action="store_true")

    close_all = subparsers.add_parser("close-all", help="Close all symbol positions.")
    close_all.add_argument("--symbol", default="GOLD")
    close_all.add_argument("--execute", action="store_true")

    args = parser.parse_args()
    with PositionManager(args.symbol) as manager:
        if args.command == "positions":
            rows = manager.positions()
            print(f"positions={len(rows)} time={datetime.now(timezone.utc).isoformat()}")
            for position in rows:
                print(
                    f"ticket={position.ticket} {position.side} {position.volume} {position.symbol} "
                    f"open={position.price_open} current={position.price_current} "
                    f"sl={position.sl} tp={position.tp} profit={position.profit} protected={position.protected}"
                )
        elif args.command == "protect":
            _print_results(
                manager.protect_missing_sl_tp(
                    sl_distance=args.sl_distance,
                    tp_distance=args.tp_distance,
                    execute=args.execute,
                )
            )
        elif args.command == "breakeven":
            _print_results(
                manager.move_to_breakeven(
                    min_profit_distance=args.min_profit_distance,
                    buffer_distance=args.buffer_distance,
                    execute=args.execute,
                )
            )
        elif args.command == "trail":
            _print_results(
                manager.apply_trailing_stop(
                    min_profit_distance=args.min_profit_distance,
                    trail_distance=args.trail_distance,
                    execute=args.execute,
                )
            )
        elif args.command == "manage":
            _print_results(
                manager.manage_by_r_multiple(
                    breakeven_at_r=args.breakeven_at_r,
                    breakeven_buffer_r=args.breakeven_buffer_r,
                    lock_at_r=args.lock_at_r,
                    lock_profit_r=args.lock_profit_r,
                    trail_start_r=args.trail_start_r,
                    trail_distance_r=args.trail_distance_r,
                    target_r=args.target_r,
                    basket_breakeven_at_r=args.basket_breakeven_at_r,
                    basket_lock_at_r=args.basket_lock_at_r,
                    basket_lock_profit_r=args.basket_lock_profit_r,
                    execute=args.execute,
                )
            )
        elif args.command == "close-all":
            _print_results(manager.close_all(execute=args.execute))


def _print_results(results: list[PositionActionResult]) -> None:
    print(f"results={len(results)}")
    for result in results:
        print(
            f"ticket={result.ticket} action={result.action} executed={result.executed} "
            f"accepted={result.accepted} message={result.message}"
        )


if __name__ == "__main__":
    main()
