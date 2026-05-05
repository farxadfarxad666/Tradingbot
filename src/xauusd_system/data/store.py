from __future__ import annotations

import csv
import sqlite3
from pathlib import Path


class MarketDataStore:
    def __init__(self, path: str | Path = "data/market/market.sqlite3") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def import_price_csv(self, path: str | Path, symbol: str = "GOLD", timeframe: str = "M15") -> int:
        source = Path(path)
        if not source.exists():
            return 0
        with source.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        with sqlite3.connect(self.path) as connection:
            connection.execute("DELETE FROM prices WHERE symbol = ? AND timeframe = ?", (symbol, timeframe))
            connection.executemany(
                """
                INSERT OR REPLACE INTO prices
                (symbol, timeframe, time, open, high, low, close, tick_volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        symbol,
                        timeframe,
                        row["time"],
                        float(row["open"]),
                        float(row["high"]),
                        float(row["low"]),
                        float(row["close"]),
                        int(float(row.get("tick_volume") or 0)),
                    )
                    for row in rows
                ],
            )
            connection.commit()
        return len(rows)

    def import_fundamentals_csv(self, path: str | Path) -> int:
        if not Path(path).exists():
            return 0
        rows = self._read_csv_if_exists(path)
        with sqlite3.connect(self.path) as connection:
            connection.execute("DELETE FROM fundamentals")
            connection.executemany(
                """
                INSERT OR REPLACE INTO fundamentals
                (time, dxy_trend, us10y_trend, real_yield_trend, fed_bias, inflation_surprise, jobs_surprise)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        row["time"],
                        float(row.get("dxy_trend") or 0.0),
                        float(row.get("us10y_trend") or 0.0),
                        float(row.get("real_yield_trend") or 0.0),
                        float(row.get("fed_bias") or 0.0),
                        float(row.get("inflation_surprise") or 0.0),
                        float(row.get("jobs_surprise") or 0.0),
                    )
                    for row in rows
                ],
            )
            connection.commit()
        return len(rows)

    def import_political_csv(self, path: str | Path) -> int:
        if not Path(path).exists():
            return 0
        rows = self._read_csv_if_exists(path)
        with sqlite3.connect(self.path) as connection:
            connection.execute("DELETE FROM political")
            connection.executemany(
                """
                INSERT OR REPLACE INTO political
                (time, regime, safe_haven_pressure, note)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        row["time"],
                        row.get("regime") or "NORMAL",
                        float(row.get("safe_haven_pressure") or 0.0),
                        row.get("note") or "",
                    )
                    for row in rows
                ],
            )
            connection.commit()
        return len(rows)

    def import_calendar_csv(self, path: str | Path) -> int:
        if not Path(path).exists():
            return 0
        rows = self._read_csv_if_exists(path)
        with sqlite3.connect(self.path) as connection:
            connection.execute("DELETE FROM economic_calendar")
            connection.executemany(
                """
                INSERT OR REPLACE INTO economic_calendar
                (time, currency, impact, event, actual, forecast, previous, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        row["time"],
                        row.get("currency") or "",
                        row.get("impact") or "",
                        row.get("event") or "",
                        row.get("actual") or "",
                        row.get("forecast") or "",
                        row.get("previous") or "",
                        row.get("source") or "",
                    )
                    for row in rows
                ],
            )
            connection.commit()
        return len(rows)

    def counts(self) -> dict[str, int]:
        with sqlite3.connect(self.path) as connection:
            return {
                table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                for table in ["prices", "fundamentals", "political", "economic_calendar"]
            }

    def import_all_raw(self) -> dict[str, int]:
        return {
            "prices": self.import_price_csv("data/raw/xauusd_prices.csv"),
            "fundamentals": self.import_fundamentals_csv("data/raw/fundamentals.csv"),
            "political": self.import_political_csv("data/raw/political.csv"),
            "economic_calendar": self.import_calendar_csv("data/raw/economic_calendar.csv"),
        }

    @staticmethod
    def _read_csv_if_exists(path: str | Path) -> list[dict[str, str]]:
        source = Path(path)
        if not source.exists():
            return []
        with source.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _init_db(self) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prices (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    time TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    tick_volume INTEGER NOT NULL,
                    PRIMARY KEY (symbol, timeframe, time)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS fundamentals (
                    time TEXT PRIMARY KEY,
                    dxy_trend REAL NOT NULL,
                    us10y_trend REAL NOT NULL,
                    real_yield_trend REAL NOT NULL,
                    fed_bias REAL NOT NULL,
                    inflation_surprise REAL NOT NULL,
                    jobs_surprise REAL NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS political (
                    time TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    safe_haven_pressure REAL NOT NULL,
                    note TEXT NOT NULL,
                    PRIMARY KEY (time, note)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS economic_calendar (
                    time TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    impact TEXT NOT NULL,
                    event TEXT NOT NULL,
                    actual TEXT NOT NULL,
                    forecast TEXT NOT NULL,
                    previous TEXT NOT NULL,
                    source TEXT NOT NULL,
                    PRIMARY KEY (time, event, source)
                )
                """
            )
            connection.commit()
