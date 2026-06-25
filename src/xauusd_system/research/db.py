"""Postgres access for the `market` schema (instruments / ohlc / backtests / trades).

Reads DATABASE_URL from the environment or .env. Used by the multi-instrument
portfolio so price history and results live in one normalized place rather than
scattered CSVs.
"""
from __future__ import annotations

import os
from pathlib import Path

from xauusd_system.models import Candle


def database_url() -> str | None:
    url = os.getenv("DATABASE_URL")
    if url:
        return url
    env = Path(".env")
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("DATABASE_URL="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def connect(*, statement_timeout_ms: int = 60_000, connect_timeout: int = 8):
    import psycopg  # lazy: only needed when a DB is actually used

    url = database_url()
    if not url:
        raise RuntimeError("DATABASE_URL is not configured (env or .env)")
    # statement_timeout bounds a wedged query (lock wait / stuck COPY) so a hung
    # connection can't silently freeze the caller forever — it raises and the loop
    # recovers. 60s is generous for sync upserts / full-history reads; a hot-path
    # best-effort write (save_trade) passes a much shorter budget.
    return psycopg.connect(url, connect_timeout=connect_timeout,
                           options=f"-c statement_timeout={int(statement_timeout_ms)}")


def load_ohlc(symbol: str, timeframe: str = "M15") -> list[Candle]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT ts, open, high, low, close, coalesce(volume, 0)
               FROM market.ohlc o JOIN market.instruments i ON i.instrument_id = o.instrument_id
               WHERE i.symbol = %s AND o.timeframe = %s ORDER BY ts""",
            (symbol, timeframe),
        ).fetchall()
    return [Candle(time=r[0], open=r[1], high=r[2], low=r[3], close=r[4], tick_volume=int(r[5])) for r in rows]


def instruments() -> list[dict]:
    with connect() as conn:
        return [
            {"symbol": r[0], "asset_class": r[1], "point_size": r[2], "contract_size": r[3]}
            for r in conn.execute(
                "SELECT symbol, asset_class, point_size, contract_size FROM market.instruments ORDER BY symbol"
            ).fetchall()
        ]


def save_trade(strategy: str, symbol: str, *, direction: str, entry_ts, entry_price: float,
               exit_ts, exit_price: float, lot: float, pnl: float, reason: str) -> None:
    """Persist ONE of the bot's OWN closed trades to market.trades. Called only for
    the strategy's magic-770001 positions (manual/other account activity is never
    routed here), so the table is a clean record of the bot's operations for analytics.

    Runs in the trader's hot path (inside _close), so it uses a SHORT timeout budget
    (~3s connect + 3s statement) instead of the default 60s — a wedged DB must never
    stall the trading / kill-switch thread for a best-effort analytics insert."""
    with connect(statement_timeout_ms=3000, connect_timeout=3) as conn:
        conn.execute(
            """INSERT INTO market.trades(strategy, instrument_id, direction, entry_ts, entry_price,
                  exit_ts, exit_price, lot, pnl, reason, created_at)
               SELECT %s, instrument_id, %s, %s, %s, %s, %s, %s, %s, %s, now()
               FROM market.instruments WHERE symbol=%s""",
            (strategy, direction, entry_ts, entry_price, exit_ts, exit_price, lot, pnl, reason, symbol),
        )
        conn.commit()


def save_backtest(strategy: str, symbol: str, *, net_profit: float, max_drawdown: float,
                  num_trades: int, win_rate: float, risk_pct: float) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO market.backtests(strategy, instrument_id, net_profit, max_drawdown,
               num_trades, win_rate, risk_pct, period_start, period_end)
               SELECT %s, instrument_id, %s, %s, %s, %s, %s,
                      (SELECT min(ts)::date FROM market.ohlc oo WHERE oo.instrument_id=i.instrument_id),
                      (SELECT max(ts)::date FROM market.ohlc oo WHERE oo.instrument_id=i.instrument_id)
               FROM market.instruments i WHERE i.symbol=%s""",
            (strategy, net_profit, max_drawdown, num_trades, win_rate, risk_pct, symbol),
        )
        conn.commit()
