"""Realistic per-night swap costs for the portfolio backtest.

The headline backtest charges only a one-shot spread. This adds the dominant
unmodeled cost for a multi-day trend book: overnight SWAP, using the broker's
REAL per-instrument rates pulled from MT5 (swap_long/short, swap_mode, the
triple-swap weekday). Expressed as an R-multiple hit per trade so it slots into
`instrument_trades` directly.

For POINTS swap mode the value-per-point cancels against the stop distance, so
swap_R = swap_points * nights * point / stop_distance — currency-independent.
For CURRENCY mode we divide the money swap by the per-lot loss at the stop.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from xauusd_system.research import db

# snapshot of XM rates (2026-06, pulled from MT5) — used if MT5 isn't available.
FALLBACK_SWAP = {
    "GOLD":   {"long": -93.39, "short": 10.74, "mode": 1, "point": 0.01, "tick_size": 0.01, "tick_value": 1.0, "roll3": 3},
    "BTCUSD": {"long": -2659.07, "short": -2659.07, "mode": 1, "point": 0.01, "tick_size": 0.01, "tick_value": 0.01, "roll3": 7},
    "SP500":  {"long": -1.15, "short": 0.12, "mode": 3, "point": 0.01, "tick_size": 0.01, "tick_value": 0.01, "roll3": 5},
    "NAS100": {"long": -4.60, "short": 0.49, "mode": 3, "point": 0.01, "tick_size": 0.01, "tick_value": 0.01, "roll3": 5},
    "NATGAS": {"long": 0.0, "short": 0.0, "mode": 3, "point": 0.001, "tick_size": 0.001, "tick_value": 1.0, "roll3": 5},
    "JP225":  {"long": -4.16, "short": -2.01, "mode": 3, "point": 1.0, "tick_size": 1.0, "tick_value": 1.0, "roll3": 5},
}


def load_swap_table() -> dict:
    """Live per-instrument swap params from MT5 (falls back to the snapshot)."""
    try:
        import MetaTrader5 as mt5
        if not mt5.initialize():
            return dict(FALLBACK_SWAP)
        with db.connect() as conn:
            rows = dict(conn.execute(
                "SELECT symbol, mt5_symbol FROM market.instruments WHERE mt5_symbol IS NOT NULL").fetchall())
        table: dict = {}
        for sym, ms in rows.items():
            mt5.symbol_select(ms, True)
            i = mt5.symbol_info(ms)
            if i is None:
                continue
            table[sym] = {"long": i.swap_long, "short": i.swap_short, "mode": i.swap_mode,
                          "point": i.point, "tick_size": i.trade_tick_size or i.point,
                          "tick_value": i.trade_tick_value, "roll3": i.swap_rollover3days}
        mt5.shutdown()
        return table or dict(FALLBACK_SWAP)
    except Exception:
        return dict(FALLBACK_SWAP)


def _triple_weekday(roll3: int) -> int:
    """MT5 swap_rollover3days (0=Sun..6=Sat) -> python weekday (Mon=0..Sun=6)."""
    return (roll3 + 6) % 7 if 0 <= roll3 <= 6 else -1


def count_nights(entry: datetime, exit_t: datetime, roll3: int) -> int:
    """Swap nights held. Brokers charge swap only on WEEKDAY rollovers — there is no
    Sat/Sun rollover; the triple-swap weekday (usually Wed/Fri) is charged x3 to cover
    the weekend. So count weekday nights, the triple weekday x3, and SKIP Sat/Sun —
    counting every calendar day PLUS a triple double-charged the weekend (audit M6)."""
    triple_wd = _triple_weekday(roll3)
    nights = 0
    d = entry.date() + timedelta(days=1)
    while d <= exit_t.date():
        wd = d.weekday()
        if wd not in (5, 6):  # no Sat/Sun rollover
            nights += 3 if wd == triple_wd else 1
        d += timedelta(days=1)
    return nights


def swap_r(entry: dict, direction: str, entry_time: datetime, exit_time: datetime, stop_dist: float) -> float:
    """Signed R-multiple impact of swap (negative = cost). stop_dist in price."""
    if stop_dist <= 0 or entry_time is None or exit_time is None:
        return 0.0
    swap = entry["long"] if direction == "BUY" else entry["short"]
    if swap == 0:
        return 0.0
    nights = count_nights(entry_time, exit_time, entry["roll3"])
    if nights == 0:
        return 0.0
    if entry["mode"] == 1:  # POINTS — value-per-point cancels with stop distance
        return swap * nights * entry["point"] / stop_dist
    loss_per_lot = stop_dist / entry["tick_size"] * entry["tick_value"]  # CURRENCY per lot
    return swap * nights / loss_per_lot if loss_per_lot else 0.0
