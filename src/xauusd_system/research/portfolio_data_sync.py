"""Live data pipeline for the multi-instrument portfolio.

Pulls the latest M15 (and D1) bars for every instrument in market.instruments
from MT5 and upserts them into Postgres (market.ohlc). Run once or on an
interval so the portfolio always trades on fresh prices — the gold CSV is kept
fresh by data_monitor, but the non-gold instruments only live in Postgres and
need this sync.

    python -m xauusd_system.research.portfolio_data_sync            # one-shot
    python -m xauusd_system.research.portfolio_data_sync --loop 300 # every 5min
"""
from __future__ import annotations

import argparse
import io
import time
from datetime import datetime, timezone

from xauusd_system.research import db

_RECENT_BARS = 2000  # enough to cover the gap since last sync on any timeframe


def _mt5_timeframe(mt5, tf: str):
    return {"M15": mt5.TIMEFRAME_M15, "D1": mt5.TIMEFRAME_D1}[tf]


def sync_all(timeframes=("M15", "D1"), recent_bars: int = _RECENT_BARS) -> tuple[dict, dict]:
    """Fetch recent bars per instrument and upsert into market.ohlc.

    Returns (report, freshness):
      report    = {symbol: {tf: rows_added}}
      freshness = {symbol: last_ok_iso} — the sync wall-clock time we LAST
                  successfully fetched M15 bars for that symbol. A symbol whose
                  feed went quiet is simply absent from this map, so the trader
                  can detect a single dead feed instead of trusting the global
                  heartbeat (which stays green as long as ANY symbol synced).
    Skips instruments without an mt5_symbol or that the terminal can't serve."""
    import MetaTrader5 as mt5  # lazy: only needed when syncing live

    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    report: dict = {}
    freshness: dict = {}
    try:
        with db.connect() as conn:
            instruments = conn.execute(
                "SELECT instrument_id, symbol, mt5_symbol FROM market.instruments WHERE mt5_symbol IS NOT NULL"
            ).fetchall()
            for iid, symbol, mt5_symbol in instruments:
                report[symbol] = {}
                mt5.symbol_select(mt5_symbol, True)
                for tf in timeframes:
                    rows = mt5.copy_rates_from_pos(mt5_symbol, _mt5_timeframe(mt5, tf), 0, recent_bars)
                    if rows is None or len(rows) == 0:
                        report[symbol][tf] = 0
                        continue
                    if tf == "M15":  # M15 is what the live trader runs on — mark it fresh
                        freshness[symbol] = datetime.now(timezone.utc).isoformat()
                    before = conn.execute(
                        "SELECT count(*) FROM market.ohlc WHERE instrument_id=%s AND timeframe=%s", (iid, tf)
                    ).fetchone()[0]
                    buf = io.StringIO()
                    for x in rows:
                        # ⚠ TIMEZONE (audit MED): MT5 bar `time` is BROKER-SERVER time
                        # (XM ≈ UTC+2/+3 w/ DST), but it is stored here AS IF UTC. The
                        # daily/H4 resample floors to a UTC-midnight grid, so session and
                        # regime boundaries are shifted by the broker offset. The system is
                        # self-consistent (backtest used the same export) so the EDGE holds,
                        # but absolute session times are wrong and DST flips create a 1h
                        # discontinuity. Fixing means converting to true UTC AND re-syncing
                        # all existing rows (a deliberate migration — not a silent edit, or
                        # new bars would be inconsistent with the historical DB).
                        ts = datetime.fromtimestamp(int(x["time"]), timezone.utc).isoformat()
                        buf.write(f"{iid}\t{tf}\t{ts}\t{x['open']}\t{x['high']}\t{x['low']}\t{x['close']}\t{int(x['tick_volume'])}\n")
                    buf.seek(0)
                    # upsert via a temp staging table (COPY can't ON CONFLICT directly)
                    with conn.cursor() as cur:
                        # IF NOT EXISTS guards against a future refactor that batches the
                        # commit (today each iteration commits, so ON COMMIT DROP clears it).
                        cur.execute("CREATE TEMP TABLE IF NOT EXISTS _stage (LIKE market.ohlc INCLUDING DEFAULTS) ON COMMIT DROP")
                        with cur.copy("COPY _stage(instrument_id,timeframe,ts,open,high,low,close,volume) FROM STDIN") as cp:
                            cp.write(buf.read())
                        cur.execute("""INSERT INTO market.ohlc(instrument_id,timeframe,ts,open,high,low,close,volume)
                                       SELECT instrument_id,timeframe,ts,open,high,low,close,volume FROM _stage
                                       ON CONFLICT(instrument_id,timeframe,ts) DO UPDATE
                                       SET high=EXCLUDED.high, low=EXCLUDED.low, close=EXCLUDED.close, volume=EXCLUDED.volume""")
                    conn.commit()
                    after = conn.execute(
                        "SELECT count(*) FROM market.ohlc WHERE instrument_id=%s AND timeframe=%s", (iid, tf)
                    ).fetchone()[0]
                    report[symbol][tf] = after - before
    finally:
        mt5.shutdown()
    return report, freshness


SYNC_STATUS_PATH = "data/runtime/portfolio_sync_status.json"


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description="Sync portfolio M15/D1 from MT5 into Postgres")
    p.add_argument("--loop", type=int, default=0, help="seconds between syncs (0 = run once)")
    args = p.parse_args(argv)

    def _once() -> None:
        rep, fresh = sync_all()
        now = datetime.now(timezone.utc)
        added = sum(v for tfs in rep.values() for v in tfs.values())
        # heartbeat the trader reads to gate live entries on data freshness.
        # per_symbol_ok carries each symbol's last successful M15 fetch so the trader
        # can stale-gate ONE dead feed; carry forward prior entries so a symbol that
        # fails a single sync ages out gradually rather than vanishing instantly.
        sp = Path(SYNC_STATUS_PATH)
        prior: dict = {}
        if sp.exists():
            try:
                prior = (json.loads(sp.read_text(encoding="utf-8")) or {}).get("per_symbol_ok") or {}
            except (OSError, json.JSONDecodeError):
                prior = {}
        per_symbol_ok = {**prior, **fresh}  # fresh fetches overwrite; stale ones keep their old ts
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps({"updated_at": now.isoformat(), "instruments": len(rep),
                                  "bars_added": added, "per_symbol_ok": per_symbol_ok}, indent=2),
                      encoding="utf-8")
        print(f"[{now.strftime('%H:%M:%S')}] synced {len(rep)} instruments, +{added} new bars "
              f"(fresh M15: {sorted(fresh)})", flush=True)

    if args.loop <= 0:
        _once()
        return
    while True:
        _once()
        time.sleep(args.loop)


if __name__ == "__main__":  # pragma: no cover
    main()
