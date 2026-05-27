from __future__ import annotations

import csv
import os
import sqlite3
from pathlib import Path
from typing import Any


DEFAULT_SQLITE_PATH = Path("data/market/market.sqlite3")
TABLES = ["prices", "fundamentals", "political", "economic_calendar"]


class MarketDataStore:
    def __init__(
        self,
        path: str | Path = DEFAULT_SQLITE_PATH,
        *,
        database_url: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.database_url = database_url or _database_url_from_env(path)
        self.backend = "postgres" if self.database_url else "sqlite"
        if self.backend == "sqlite":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def import_price_csv(self, path: str | Path, symbol: str = "GOLD", timeframe: str = "M15") -> int:
        source = Path(path)
        if not source.exists():
            return 0
        with source.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            return 0
        existing = self._price_count(symbol, timeframe)
        if self.backend == "postgres" and existing > len(rows):
            return existing
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
                self._param_sql("DELETE FROM prices WHERE symbol = %s AND timeframe = %s"),
                (symbol, timeframe),
            )
            cursor.executemany(
                self._param_sql("""
                INSERT INTO prices
                (symbol, timeframe, time, open, high, low, close, tick_volume)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """),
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
            self._commit(connection)
        return len(rows)

    def import_fundamentals_csv(self, path: str | Path) -> int:
        if not Path(path).exists():
            return 0
        rows = self._read_csv_if_exists(path)
        if not rows:
            return 0
        existing = self._table_count("fundamentals")
        if self.backend == "postgres" and existing > len(rows):
            return existing
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute("DELETE FROM fundamentals")
            cursor.executemany(
                self._param_sql("""
                INSERT INTO fundamentals
                (time, dxy_trend, us10y_trend, real_yield_trend, fed_bias, inflation_surprise, jobs_surprise)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """),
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
            self._commit(connection)
        return len(rows)

    def import_political_csv(self, path: str | Path) -> int:
        if not Path(path).exists():
            return 0
        rows = self._read_csv_if_exists(path)
        if not rows:
            return 0
        existing = self._table_count("political")
        if self.backend == "postgres" and existing > len(rows):
            return existing
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute("DELETE FROM political")
            cursor.executemany(
                self._param_sql("""
                INSERT INTO political
                (time, regime, safe_haven_pressure, note)
                VALUES (%s, %s, %s, %s)
                """),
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
            self._commit(connection)
        return len(rows)

    def import_calendar_csv(self, path: str | Path) -> int:
        if not Path(path).exists():
            return 0
        rows = self._read_csv_if_exists(path)
        if not rows:
            return 0
        existing = self._table_count("economic_calendar")
        if self.backend == "postgres" and existing > len(rows):
            return existing
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute("DELETE FROM economic_calendar")
            cursor.executemany(
                self._param_sql("""
                INSERT INTO economic_calendar
                (time, currency, impact, event, actual, forecast, previous, source)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """),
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
            self._commit(connection)
        return len(rows)

    def counts(self) -> dict[str, int]:
        with self._connect() as connection:
            cursor = connection.cursor()
            counts: dict[str, int] = {}
            for table in TABLES:
                cursor.execute(f"SELECT COUNT(*) AS count FROM {table}")
                row = cursor.fetchone()
                counts[table] = _count_value(row)
            return counts

    def import_all_raw(self) -> dict[str, int]:
        return {
            "prices": self.import_price_csv("data/raw/xauusd_prices.csv"),
            "fundamentals": self.import_fundamentals_csv("data/raw/fundamentals.csv"),
            "political": self.import_political_csv("data/raw/political.csv"),
            "economic_calendar": self.import_calendar_csv("data/raw/economic_calendar.csv"),
        }

    def latest_fundamental(self) -> dict[str, Any] | None:
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
                """
                SELECT time, dxy_trend, us10y_trend, real_yield_trend,
                       fed_bias, inflation_surprise, jobs_surprise
                FROM fundamentals
                ORDER BY time DESC
                LIMIT 1
                """
            )
            row = cursor.fetchone()
        return _row_to_dict(row) if row else None

    def political_rows(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
                """
                SELECT time, regime, safe_haven_pressure, note
                FROM political
                ORDER BY time
                """
            )
            rows = cursor.fetchall()
        return [_row_to_dict(row) for row in rows]

    def calendar_rows(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
                """
                SELECT time, currency, impact, event, actual, forecast, previous, source
                FROM economic_calendar
                ORDER BY time
                """
            )
            rows = cursor.fetchall()
        return [_row_to_dict(row) for row in rows]

    @classmethod
    def central_configured(cls) -> bool:
        return bool(_database_url_from_env(DEFAULT_SQLITE_PATH))

    @staticmethod
    def _read_csv_if_exists(path: str | Path) -> list[dict[str, str]]:
        source = Path(path)
        if not source.exists():
            return []
        with source.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _init_db(self) -> None:
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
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
            cursor.execute(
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
            cursor.execute(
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
            cursor.execute(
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
            self._commit(connection)

    def _connect(self):
        if self.backend == "postgres":
            try:
                import psycopg
                from psycopg.rows import dict_row
            except ImportError as exc:  # pragma: no cover - depends on deployment env
                raise RuntimeError("DATABASE_URL requires psycopg; install with: python -m pip install 'psycopg[binary]'") from exc
            return psycopg.connect(str(self.database_url), row_factory=dict_row)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _price_count(self, symbol: str, timeframe: str) -> int:
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
                self._param_sql("SELECT COUNT(*) AS count FROM prices WHERE symbol = %s AND timeframe = %s"),
                (symbol, timeframe),
            )
            return _count_value(cursor.fetchone())

    def _table_count(self, table: str) -> int:
        if table not in TABLES:
            raise ValueError(f"unknown market data table: {table}")
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(f"SELECT COUNT(*) AS count FROM {table}")
            return _count_value(cursor.fetchone())

    def _param_sql(self, query: str) -> str:
        return query.replace("%s", "?") if self.backend == "sqlite" else query

    @staticmethod
    def _commit(connection) -> None:
        connection.commit()


def _database_url_from_env(path: str | Path) -> str | None:
    if Path(path) != DEFAULT_SQLITE_PATH:
        return None
    return os.getenv("DATABASE_URL") or _database_url_from_dotenv()


def _database_url_from_dotenv() -> str | None:
    for directory in (Path.cwd(), *Path.cwd().parents):
        env_path = directory / ".env"
        if not env_path.exists():
            continue
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, value = stripped.split("=", 1)
            if name.strip() != "DATABASE_URL":
                continue
            value = value.strip().strip('"').strip("'")
            return value or None
    return None


def _row_to_dict(row: Any) -> dict[str, Any]:
    if hasattr(row, "keys"):
        return {key: row[key] for key in row.keys()}
    columns = getattr(row, "_fields", None)
    if columns:
        return {key: getattr(row, key) for key in columns}
    return dict(row)


def _count_value(row: Any) -> int:
    if hasattr(row, "keys"):
        return int(row["count"])
    return int(row[0])
