from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from xauusd_system.config import AppConfig
from xauusd_system.models import Candle, MacroState, MarketSnapshot, PoliticalState
from xauusd_system.mt5_connector import MT5Connector


@dataclass(frozen=True)
class CollectionResult:
    source: str
    symbol: str
    timeframe: str
    rows: int
    output: str


TIMEFRAMES = {
    "M1": "TIMEFRAME_M1",
    "M5": "TIMEFRAME_M5",
    "M15": "TIMEFRAME_M15",
    "H1": "TIMEFRAME_H1",
    "H4": "TIMEFRAME_H4",
    "D1": "TIMEFRAME_D1",
}


class MT5DataCollector:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()

    def collect_candles(
        self,
        *,
        timeframe: str,
        from_date: str,
        to_date: str,
        output: str | Path,
    ) -> CollectionResult:
        connector = MT5Connector(self.config.symbol.symbol_candidates)
        connector.connect()
        try:
            mt5 = connector._require_mt5()
            symbol = connector._require_symbol()
            mt5_timeframe = getattr(mt5, TIMEFRAMES[timeframe])
            start = datetime.fromisoformat(from_date).replace(tzinfo=timezone.utc)
            end = datetime.fromisoformat(to_date).replace(tzinfo=timezone.utc)
            rows = []
            chunk_start = start
            while chunk_start < end:
                chunk_end = min(_add_months(chunk_start, 1), end)
                chunk_rows = mt5.copy_rates_range(symbol, mt5_timeframe, chunk_start, chunk_end)
                if chunk_rows is None:
                    raise RuntimeError(
                        f"MT5 copy_rates_range failed for {chunk_start.isoformat()} "
                        f"to {chunk_end.isoformat()}: {mt5.last_error()}"
                    )
                rows.extend(chunk_rows)
                chunk_start = chunk_end

            rows_by_time = {int(row["time"]): row for row in rows}
            rows = [rows_by_time[key] for key in sorted(rows_by_time)]

            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["time", "open", "high", "low", "close", "tick_volume"],
                )
                writer.writeheader()
                for row in rows:
                    writer.writerow(
                        {
                            "time": datetime.fromtimestamp(int(row["time"]), tz=timezone.utc).isoformat(),
                            "open": float(row["open"]),
                            "high": float(row["high"]),
                            "low": float(row["low"]),
                            "close": float(row["close"]),
                            "tick_volume": int(row["tick_volume"]),
                        }
                    )
            return CollectionResult(
                source="mt5",
                symbol=symbol,
                timeframe=timeframe,
                rows=len(rows),
                output=str(output_path),
            )
        finally:
            connector.shutdown()

    def live_snapshot(self, symbol: str | None = None) -> MarketSnapshot:
        connector = MT5Connector(self.config.symbol.symbol_candidates)
        connector.connect()
        try:
            mt5 = connector._require_mt5()
            selected_symbol = symbol or connector._require_symbol()
            tick = connector.current_tick()
            candles_m5 = self._rates(connector, getattr(mt5, "TIMEFRAME_M5"), 250)
            candles_m15 = self._rates(connector, getattr(mt5, "TIMEFRAME_M15"), 250)
            candles_h1 = self._rates(connector, getattr(mt5, "TIMEFRAME_H1"), 300)
            # Higher-timeframe candles for MTF confluence (round-3 #4).
            # Fail-soft: if MT5 returns nothing we just provide empty lists
            # and downstream agents gracefully fall back to H1-only logic.
            try:
                candles_h4 = self._rates(connector, getattr(mt5, "TIMEFRAME_H4"), 200)
            except Exception:
                candles_h4 = []
            try:
                candles_d1 = self._rates(connector, getattr(mt5, "TIMEFRAME_D1"), 250)
            except Exception:
                candles_d1 = []
            return MarketSnapshot(
                symbol=selected_symbol,
                tick=tick,
                candles_m5=candles_m5,
                candles_m15=candles_m15,
                candles_h1=candles_h1,
                candles_h4=candles_h4,
                candles_d1=candles_d1,
                macro=MacroState(),
                political=PoliticalState(),
            )
        finally:
            connector.shutdown()

    @staticmethod
    def _rates(connector: MT5Connector, timeframe: int, count: int) -> list[Candle]:
        return connector.rates(timeframe, count)


def _add_months(value: datetime, months: int) -> datetime:
    month = value.month - 1 + months
    year = value.year + month // 12
    month = month % 12 + 1
    day = min(value.day, _days_in_month(year, month))
    return value.replace(year=year, month=month, day=day)


def _days_in_month(year: int, month: int) -> int:
    if month == 12:
        next_month = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        next_month = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    this_month = datetime(year, month, 1, tzinfo=timezone.utc)
    return (next_month - this_month).days
