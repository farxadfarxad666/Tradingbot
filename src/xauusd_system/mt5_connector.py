from __future__ import annotations

from datetime import datetime, timezone
import os
from time import perf_counter
from typing import Any

from xauusd_system.models import Candle, ExecutionResult, Tick, TradeRequest

BOT_MAGIC = 260427
BOT_COMMENT_MARKER = "xauusd"


class MT5Connector:
    def __init__(self, symbol_candidates: tuple[str, ...], terminal_path: str | None = None) -> None:
        self.symbol_candidates = symbol_candidates
        self.terminal_path = terminal_path or os.getenv("MT5_PATH")
        self.mt5: Any | None = None
        self.symbol: str | None = None

    def connect(self) -> None:
        try:
            import MetaTrader5 as mt5  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("MetaTrader5 package is not installed") from exc

        initialized = mt5.initialize(path=self.terminal_path) if self.terminal_path else mt5.initialize()
        if not initialized:
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
        self.mt5 = mt5
        self.symbol = self._select_symbol()

    def shutdown(self) -> None:
        if self.mt5 is not None:
            self.mt5.shutdown()

    def dxy_trend(
        self,
        *,
        period_days: int = 10,
    ) -> float:
        """DXY trend from the official ICE basket formula, normalised to [-1, 1].

        Computes DXY from six major forex pairs using the real ICE weights:
          DXY = 50.14348112 × EURUSD^-0.576 × USDJPY^0.136
                × GBPUSD^-0.119 × USDCAD^0.091 × USDSEK^0.042 × USDCHF^0.036

        Major forex pairs are priced identically across all brokers
        (interbank market), so this gives consistent results regardless of
        which MT5 terminal is used — unlike broker-specific DXY/USDX CFDs.

        Trend = (dxy_now - dxy_then) / dxy_then, scaled by 50 so a 2%
        move ≈ ±1, clipped to [-1, 1].
        """
        mt5 = self._require_mt5()
        dxy_now = self._compute_dxy_from_basket(mt5, offset=0)
        if dxy_now is None:
            return 0.0
        dxy_then = self._compute_dxy_from_basket(mt5, offset=period_days)
        if dxy_then is None or dxy_then <= 0:
            return 0.0
        raw_pct = (dxy_now - dxy_then) / dxy_then
        scaled = raw_pct * 50.0
        return max(-1.0, min(1.0, scaled))

    def _compute_dxy_from_basket(self, mt5: Any, *, offset: int = 0) -> float | None:
        """Compute DXY value at a given bar offset using ICE basket formula."""
        basket = _DXY_BASKET
        closes: dict[str, float] = {}
        for sym, _weight, candidates in basket:
            close = self._resolve_close(mt5, candidates, offset)
            if close is None:
                return None
            closes[sym] = close
        return (
            _DXY_CONSTANT
            * (closes["EURUSD"] ** -0.576)
            * (closes["USDJPY"] ** 0.136)
            * (closes["GBPUSD"] ** -0.119)
            * (closes["USDCAD"] ** 0.091)
            * (closes["USDSEK"] ** 0.042)
            * (closes["USDCHF"] ** 0.036)
        )

    @staticmethod
    def _resolve_close(mt5: Any, candidates: tuple[str, ...], offset: int) -> float | None:
        """Get daily close for the first available symbol from candidates."""
        for sym in candidates:
            try:
                info = mt5.symbol_info(sym)
            except Exception:
                continue
            if info is None:
                continue
            if not info.visible:
                try:
                    mt5.symbol_select(sym, True)
                except Exception:
                    pass
            try:
                rows = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, offset + 1)
            except Exception:
                continue
            if rows is None or len(rows) < offset + 1:
                continue
            try:
                return float(rows[0]["close"])
            except (KeyError, ValueError, TypeError):
                continue
        return None


    def current_tick(self) -> Tick:
        mt5 = self._require_mt5()
        symbol = self._require_symbol()
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"no tick for {symbol}")
        return Tick(time=datetime.fromtimestamp(tick.time, tz=timezone.utc), bid=float(tick.bid), ask=float(tick.ask))

    def rates(self, timeframe: int, count: int) -> list[Candle]:
        mt5 = self._require_mt5()
        symbol = self._require_symbol()
        rows = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rows is None:
            raise RuntimeError(f"no rates for {symbol}: {mt5.last_error()}")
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

    def send_order(
        self,
        request: TradeRequest,
        *,
        max_retries: int = 0,
        deviation_step_points: int = 5,
    ) -> ExecutionResult:
        """Send a TradeRequest with optional REQUOTE/RESEND retry.

        `max_retries=0` keeps legacy fail-fast behaviour. Each retry bumps
        `deviation` by `deviation_step_points` to absorb the price move
        and re-quotes the live tick before retrying. Round-3 audit #7.
        """
        mt5 = self._require_mt5()
        symbol = self._require_symbol()
        # Bot ownership preflight: every autonomous order must carry the
        # "xauusd" comment marker so that mt5_account / position_manager /
        # mt5_deals / journal can reliably identify it as bot-owned. A
        # blank or wrong-marker comment would create an invisible orphan
        # position that escapes risk accounting and emergency-close logic.
        comment = request.comment or ""
        if BOT_COMMENT_MARKER not in comment.lower():
            return ExecutionResult(
                False,
                None,
                f"preflight failed: comment marker '{BOT_COMMENT_MARKER}' missing (got {comment!r})",
            )
        preflight_error = _trade_preflight_error(mt5)
        if preflight_error is not None:
            return ExecutionResult(False, None, preflight_error)
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return ExecutionResult(False, None, f"no tick for {symbol}")

        order_type = mt5.ORDER_TYPE_BUY if request.action.value == "BUY" else mt5.ORDER_TYPE_SELL
        price = tick.ask if request.action.value == "BUY" else tick.bid
        spread_at_send = float(tick.ask) - float(tick.bid)
        base_deviation = 20
        trade_request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": request.lot_size,
            "type": order_type,
            "price": price,
            "sl": request.stop_loss,
            "tp": request.take_profit,
            "deviation": base_deviation,
            "magic": BOT_MAGIC,
            "comment": request.comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        started = perf_counter()
        try:
            check = mt5.order_check(trade_request)
        except Exception as exc:
            return ExecutionResult(
                False,
                None,
                f"order_check exception: {type(exc).__name__}: {exc}",
                requested_price=float(price),
                latency_ms=_latency_ms(started),
                spread_at_send=spread_at_send,
            )
        check_retcode = _retcode(check)
        check_comment = _comment(check)
        if check is None or check.retcode not in {0, mt5.TRADE_RETCODE_DONE}:
            return ExecutionResult(
                False,
                None,
                f"order_check failed: {check}",
                requested_price=float(price),
                latency_ms=_latency_ms(started),
                spread_at_send=spread_at_send,
                order_check_retcode=check_retcode,
                order_check_comment=check_comment,
            )
        # Retry-capable send loop. On REQUOTE/PRICE_OFF/PRICE_CHANGED we
        # re-quote the live tick, bump deviation, and retry up to
        # max_retries times. Other retcodes fail fast as before.
        retryable_codes = {
            getattr(mt5, "TRADE_RETCODE_REQUOTE", 10004),
            getattr(mt5, "TRADE_RETCODE_PRICE_OFF", 10021),
            getattr(mt5, "TRADE_RETCODE_PRICE_CHANGED", 10020),
        }
        attempts_max = max(0, int(max_retries))
        result = None
        retry_notes: list[str] = []
        last_send_comment = ""
        last_send_retcode = 0
        for attempt in range(attempts_max + 1):
            try:
                result = mt5.order_send(trade_request)
            except Exception as exc:
                return ExecutionResult(
                    False,
                    None,
                    f"order_send exception: {type(exc).__name__}: {exc}",
                    requested_price=float(price),
                    latency_ms=_latency_ms(started),
                    spread_at_send=spread_at_send,
                    order_check_retcode=check_retcode,
                    order_check_comment=check_comment,
                )
            last_send_retcode = _retcode(result)
            last_send_comment = _comment(result)
            if result is not None and result.retcode == mt5.TRADE_RETCODE_DONE:
                break
            if attempt >= attempts_max or last_send_retcode not in retryable_codes:
                break
            # Retry: re-quote, bump deviation, refresh price.
            refreshed_tick = mt5.symbol_info_tick(symbol)
            if refreshed_tick is None:
                break
            price = refreshed_tick.ask if request.action.value == "BUY" else refreshed_tick.bid
            trade_request["price"] = price
            trade_request["deviation"] = int(trade_request["deviation"]) + max(1, int(deviation_step_points))
            retry_notes.append(
                f"retry#{attempt+1} after rc={last_send_retcode} dev->{trade_request['deviation']}"
            )
        latency_ms = _latency_ms(started)
        send_retcode = last_send_retcode
        send_comment = last_send_comment
        filled_price = _filled_price(result)
        retry_suffix = (" | " + "; ".join(retry_notes)) if retry_notes else ""
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            return ExecutionResult(
                False,
                None,
                f"order_send failed: {result}{retry_suffix}",
                requested_price=float(price),
                filled_price=filled_price,
                slippage=_slippage(request.action.value, float(price), filled_price),
                latency_ms=latency_ms,
                spread_at_send=spread_at_send,
                order_check_retcode=check_retcode,
                order_send_retcode=send_retcode,
                order_check_comment=check_comment,
                order_send_comment=send_comment,
            )
        return ExecutionResult(
            True,
            str(result.order),
            "order accepted" + retry_suffix,
            requested_price=float(price),
            filled_price=filled_price,
            slippage=_slippage(request.action.value, float(price), filled_price),
            latency_ms=latency_ms,
            spread_at_send=spread_at_send,
            order_check_retcode=check_retcode,
            order_send_retcode=send_retcode,
            order_check_comment=check_comment,
            order_send_comment=send_comment,
        )

    def _select_symbol(self) -> str:
        mt5 = self._require_mt5()
        for candidate in self.symbol_candidates:
            info = mt5.symbol_info(candidate)
            if info is not None:
                if not info.visible:
                    mt5.symbol_select(candidate, True)
                return candidate
        raise RuntimeError(f"none of symbol candidates found: {self.symbol_candidates}")

    def _require_mt5(self) -> Any:
        if self.mt5 is None:
            raise RuntimeError("MT5 is not connected")
        return self.mt5

    def _require_symbol(self) -> str:
        if self.symbol is None:
            raise RuntimeError("MT5 symbol is not selected")
        return self.symbol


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


def _filled_price(result: Any | None) -> float | None:
    if result is None:
        return None
    price = getattr(result, "price", None)
    if price is None:
        return None
    price = float(price)
    return price if price > 0 else None


def _slippage(action: str, requested_price: float, filled_price: float | None) -> float | None:
    if filled_price is None:
        return None
    if action == "SELL":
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


def _safe_call(func: Any) -> Any | None:
    if not callable(func):
        return None
    try:
        return func()
    except Exception:
        return None


_DXY_CONSTANT = 50.14348112

_DXY_BASKET: list[tuple[str, float, tuple[str, ...]]] = [
    ("EURUSD", -0.576, ("EURUSD", "EURUSDm", "EURUSD.a", "EURUSD_i")),
    ("USDJPY", 0.136, ("USDJPY", "USDJPYm", "USDJPY.a", "USDJPY_i")),
    ("GBPUSD", -0.119, ("GBPUSD", "GBPUSDm", "GBPUSD.a", "GBPUSD_i")),
    ("USDCAD", 0.091, ("USDCAD", "USDCADm", "USDCAD.a", "USDCAD_i")),
    ("USDSEK", 0.042, ("USDSEK", "USDSEKm", "USDSEK.a", "USDSEK_i")),
    ("USDCHF", 0.036, ("USDCHF", "USDCHFm", "USDCHF.a", "USDCHF_i")),
]
