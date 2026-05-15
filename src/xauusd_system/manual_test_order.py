from __future__ import annotations

import argparse
import os
from time import perf_counter

import MetaTrader5 as mt5

from xauusd_system.env import load_env_file
from xauusd_system.journal import TradeJournal


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Place a guarded MT5 test order.")
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--action", choices=["BUY", "SELL"], required=True)
    parser.add_argument("--volume", type=float, default=0.01)
    parser.add_argument("--sl-distance", type=float, default=5.0)
    parser.add_argument("--tp-distance", type=float, default=5.0)
    parser.add_argument("--check-only", action="store_true", help="Run MT5 order_check but do not send the order.")
    args = parser.parse_args()

    terminal_path = os.getenv("MT5_PATH")
    initialized = mt5.initialize(path=terminal_path) if terminal_path else mt5.initialize()
    if not initialized:
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

    try:
        account = mt5.account_info()
        if account is None:
            raise RuntimeError("No MT5 account is connected.")

        if not mt5.symbol_select(args.symbol, True):
            raise RuntimeError(f"symbol_select failed: {args.symbol}")

        info = mt5.symbol_info(args.symbol)
        tick = mt5.symbol_info_tick(args.symbol)
        if info is None or tick is None:
            raise RuntimeError(f"Missing symbol info/tick for {args.symbol}")
        if args.volume < info.volume_min:
            raise RuntimeError(f"Volume {args.volume} below minimum {info.volume_min}")

        is_buy = args.action == "BUY"
        order_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL
        price = float(tick.ask if is_buy else tick.bid)
        if is_buy:
            stop_loss = round(price - args.sl_distance, info.digits)
            take_profit = round(price + args.tp_distance, info.digits)
        else:
            stop_loss = round(price + args.sl_distance, info.digits)
            take_profit = round(price - args.tp_distance, info.digits)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": args.symbol,
            "volume": args.volume,
            "type": order_type,
            "price": price,
            "sl": stop_loss,
            "tp": take_profit,
            "deviation": 50,
            "magic": 260427,
            "comment": "review guarded test order",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        journal = TradeJournal()
        started = perf_counter()
        check = mt5.order_check(request)
        print(f"order_check={check}")
        if check is None:
            journal.record_execution_event(
                source="manual-test-order",
                symbol=args.symbol,
                action=args.action,
                lot_size=args.volume,
                execution_accepted=False,
                execution_order_id=None,
                execution_message=f"order_check failed: {mt5.last_error()}",
                requested_price=price,
                latency_ms=_latency_ms(started),
                spread_at_send=float(tick.ask) - float(tick.bid),
            )
            raise RuntimeError(f"order_check failed: {mt5.last_error()}")
        if check.retcode not in (0, mt5.TRADE_RETCODE_DONE):
            journal.record_execution_event(
                source="manual-test-order",
                symbol=args.symbol,
                action=args.action,
                lot_size=args.volume,
                execution_accepted=False,
                execution_order_id=None,
                execution_message=f"order_check retcode={check.retcode} comment={check.comment}",
                requested_price=price,
                latency_ms=_latency_ms(started),
                spread_at_send=float(tick.ask) - float(tick.bid),
                order_check_retcode=int(check.retcode),
                order_check_comment=str(check.comment),
            )
            raise RuntimeError(f"order_check retcode={check.retcode} comment={check.comment}")

        if args.check_only:
            print(
                "check_only=true "
                f"symbol={args.symbol} action={args.action} volume={args.volume} "
                f"price={price} sl={stop_loss} tp={take_profit} "
                f"spread={float(tick.ask) - float(tick.bid)} "
                f"retcode={check.retcode} comment={check.comment}"
            )
            return

        result = mt5.order_send(request)
        print(f"order_send={result}")
        latency_ms = _latency_ms(started)
        if result is None:
            journal.record_execution_event(
                source="manual-test-order",
                symbol=args.symbol,
                action=args.action,
                lot_size=args.volume,
                execution_accepted=False,
                execution_order_id=None,
                execution_message=f"order_send failed: {mt5.last_error()}",
                requested_price=price,
                latency_ms=latency_ms,
                spread_at_send=float(tick.ask) - float(tick.bid),
                order_check_retcode=int(check.retcode),
                order_check_comment=str(check.comment),
            )
            raise RuntimeError(f"order_send failed: {mt5.last_error()}")
        accepted = result.retcode in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_DONE_PARTIAL)
        filled_price = float(result.price or 0.0) if getattr(result, "price", 0.0) else None
        journal.record_execution_event(
            source="manual-test-order",
            symbol=args.symbol,
            action=args.action,
            lot_size=args.volume,
            execution_accepted=accepted,
            execution_order_id=str(result.order) if getattr(result, "order", None) else None,
            execution_message=str(result),
            requested_price=price,
            filled_price=filled_price,
            slippage=_slippage(args.action, price, filled_price),
            latency_ms=latency_ms,
            spread_at_send=float(tick.ask) - float(tick.bid),
            order_check_retcode=int(check.retcode),
            order_send_retcode=int(result.retcode),
            order_check_comment=str(check.comment),
            order_send_comment=str(result.comment),
        )
        if not accepted:
            raise RuntimeError(f"order_send retcode={result.retcode} comment={result.comment}")

        print(
            "opened=true "
            f"symbol={args.symbol} action={args.action} volume={args.volume} "
            f"order={result.order} deal={result.deal} price={result.price} "
            f"sl={stop_loss} tp={take_profit}"
        )
    finally:
        mt5.shutdown()


def _latency_ms(started: float) -> int:
    return max(0, int(round((perf_counter() - started) * 1000)))


def _slippage(action: str, requested_price: float, filled_price: float | None) -> float | None:
    if filled_price is None:
        return None
    if action == "SELL":
        return requested_price - filled_price
    return filled_price - requested_price


if __name__ == "__main__":
    main()
