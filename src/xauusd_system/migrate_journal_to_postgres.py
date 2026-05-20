from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path
from collections.abc import Iterator
from typing import Any

from xauusd_system.env import load_env_file
from xauusd_system.journal import TradeJournal


TABLES = ["decisions", "execution_events", "deal_events", "outcomes", "trade_outcomes"]
BATCH_SIZE = 1000


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Migrate a SQLite TradeJournal into PostgreSQL.")
    parser.add_argument("--source", default="data/journal/trades.sqlite3")
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if not args.database_url:
        raise SystemExit("DATABASE_URL is required; set .env or pass --database-url")
    counts = migrate_journal_to_postgres(
        source=Path(args.source),
        database_url=str(args.database_url),
        instance_id=str(args.instance_id),
        batch_size=max(1, int(args.batch_size)),
    )
    print(counts)


def migrate_journal_to_postgres(
    *,
    source: Path,
    database_url: str,
    instance_id: str,
    batch_size: int = BATCH_SIZE,
) -> dict[str, int]:
    if not source.exists():
        raise FileNotFoundError(source)
    TradeJournal(database_url=database_url, instance_id=instance_id)
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise RuntimeError("Install psycopg first: python -m pip install 'psycopg[binary]'") from exc

    source_conn = sqlite3.connect(source)
    source_conn.row_factory = sqlite3.Row
    try:
        inserted: dict[str, int] = {}
        with source_conn:
            with psycopg.connect(database_url, row_factory=dict_row) as target_conn:
                for table in TABLES:
                    source_columns = _sqlite_columns(source_conn, table)
                    if not source_columns:
                        inserted[table] = 0
                        continue
                    target_columns = _postgres_columns(target_conn, table)
                    columns = [column for column in source_columns if column in target_columns and column != "instance_id"]
                    if "instance_id" in target_columns:
                        columns = ["instance_id", *columns]
                    placeholders = ", ".join(["%s"] * len(columns))
                    column_sql = ", ".join(columns)
                    query = f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders}) ON CONFLICT DO NOTHING"
                    total = 0
                    for rows in _sqlite_batches(source_conn, table, batch_size):
                        payload = []
                        for row in rows:
                            item = dict(row)
                            values = []
                            for column in columns:
                                values.append(instance_id if column == "instance_id" else item.get(column))
                            payload.append(tuple(values))
                        if payload:
                            target_conn.cursor().executemany(query, payload)
                            total += len(payload)
                    inserted[table] = total
                _reset_sequences(target_conn)
                target_conn.commit()
                return {
                    table: _postgres_count(target_conn, table, instance_id)
                    for table in TABLES
                }
    finally:
        source_conn.close()


def _sqlite_columns(connection: sqlite3.Connection, table: str) -> list[str]:
    try:
        rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    except sqlite3.OperationalError:
        return []
    return [str(row["name"]) for row in rows]


def _sqlite_batches(connection: sqlite3.Connection, table: str, batch_size: int) -> Iterator[list[sqlite3.Row]]:
    offset = 0
    while True:
        rows = connection.execute(f"SELECT * FROM {table} ORDER BY id LIMIT ? OFFSET ?", (batch_size, offset)).fetchall()
        if not rows:
            return
        yield rows
        offset += batch_size


def _postgres_columns(connection: Any, table: str) -> set[str]:
    rows = connection.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = %s
        """,
        (table,),
    ).fetchall()
    return {str(row["column_name"]) for row in rows}


def _postgres_count(connection: Any, table: str, instance_id: str) -> int:
    row = connection.execute(f"SELECT COUNT(*) AS count FROM {table} WHERE instance_id = %s", (instance_id,)).fetchone()
    return int(row["count"] if isinstance(row, dict) else row[0])


def _reset_sequences(connection: Any) -> None:
    for table in TABLES:
        connection.execute(
            """
            SELECT setval(
                pg_get_serial_sequence(%s, 'id'),
                GREATEST(COALESCE((SELECT MAX(id) FROM """ + table + """), 1), 1),
                true
            )
            """,
            (table,),
        )


if __name__ == "__main__":
    main()
