"""Quick MT5 connectivity and order test."""
import sys
sys.path.insert(0, "src")

from xauusd_system.env import load_env_file
load_env_file()

import MetaTrader5 as mt5

if not mt5.initialize():
    print(f"FAIL: MT5 initialize: {mt5.last_error()}")
    sys.exit(1)

print(f"MT5 connected: {mt5.terminal_info().name}")
print(f"Account: {mt5.account_info().login} server={mt5.account_info().server} balance={mt5.account_info().balance}")
print(f"Trade allowed: {mt5.account_info().trade_allowed}")
print()

# Find gold symbol
candidates = ("GOLD", "XAUUSD", "XAUUSD.", "GOLD#", "XAUUSDm", "XAU/USD")
symbol = None
for c in candidates:
    info = mt5.symbol_info(c)
    if info is not None:
        if not info.visible:
            mt5.symbol_select(c, True)
        symbol = c
        break

if not symbol:
    print(f"FAIL: no gold symbol found among {candidates}")
    mt5.shutdown()
    sys.exit(1)

info = mt5.symbol_info(symbol)
tick = mt5.symbol_info_tick(symbol)
print(f"Symbol: {symbol}")
print(f"  bid={tick.bid} ask={tick.ask} spread={tick.ask - tick.bid:.2f}")
print(f"  volume_min={info.volume_min} volume_step={info.volume_step}")
print(f"  trade_mode={info.trade_mode} filling_mode={info.filling_mode}")
print(f"  point={info.point} digits={info.digits}")
print()

# Check stop level
stop_level = info.trade_stops_level
print(f"  stops_level={stop_level} points (min distance)")
min_dist = max(stop_level, 500) * info.point
print(f"  using distance={min_dist}")

# Try order_check first (dry run)
price = tick.ask
sl = round(price - min_dist, info.digits)
tp = round(price + min_dist * 1.8, info.digits)

request = {
    "action": mt5.TRADE_ACTION_DEAL,
    "symbol": symbol,
    "volume": info.volume_min,
    "type": mt5.ORDER_TYPE_BUY,
    "price": price,
    "sl": sl,
    "tp": tp,
    "deviation": 20,
    "magic": 999999,
    "comment": "test_connectivity",
    "type_time": mt5.ORDER_TIME_GTC,
    "type_filling": mt5.ORDER_FILLING_IOC,
}

print(f"=== order_check (dry run) ===")
print(f"  BUY {info.volume_min} {symbol} @ {price} SL={sl} TP={tp}")
check = mt5.order_check(request)
if check is None:
    print(f"  FAIL: order_check returned None, last_error={mt5.last_error()}")
else:
    print(f"  retcode={check.retcode} comment={check.comment}")
    if check.retcode == 0:
        print(f"  margin={check.margin} free_margin={check.margin_free}")
        print(f"  ORDER CHECK PASSED - ready to send")

        # Actually send the order
        print()
        print(f"=== order_send (REAL) ===")
        result = mt5.order_send(request)
        if result is None:
            print(f"  FAIL: order_send returned None, last_error={mt5.last_error()}")
        else:
            print(f"  retcode={result.retcode} comment={result.comment}")
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"  SUCCESS! order={result.order} price={result.price} volume={result.volume}")
            else:
                print(f"  FAILED: {result}")
    else:
        print(f"  ORDER CHECK FAILED: {check}")

# Try FOK filling if IOC failed
if check and check.retcode != 0:
    print()
    print("=== Retry with ORDER_FILLING_FOK ===")
    request["type_filling"] = mt5.ORDER_FILLING_FOK
    check2 = mt5.order_check(request)
    if check2:
        print(f"  retcode={check2.retcode} comment={check2.comment}")
        if check2.retcode == 0:
            result2 = mt5.order_send(request)
            print(f"  send retcode={result2.retcode} comment={result2.comment}")
            if result2.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"  SUCCESS with FOK! order={result2.order}")

# Try RETURN filling
if check and check.retcode != 0:
    print()
    print("=== Retry with ORDER_FILLING_RETURN ===")
    request["type_filling"] = mt5.ORDER_FILLING_RETURN
    check3 = mt5.order_check(request)
    if check3:
        print(f"  retcode={check3.retcode} comment={check3.comment}")
        if check3.retcode == 0:
            result3 = mt5.order_send(request)
            print(f"  send retcode={result3.retcode} comment={result3.comment}")
            if result3.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"  SUCCESS with RETURN! order={result3.order}")

mt5.shutdown()
