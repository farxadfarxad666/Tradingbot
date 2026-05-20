from __future__ import annotations

import argparse
import os
import sqlite3
from collections.abc import Iterable
from pathlib import Path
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
) -> dict[str, Any]:
    """Copy one SQLite journal into the central PostgreSQL journal.

    SQLite row IDs are local to one machine. This migrator always allocates new
    PostgreSQL IDs and stores an idempotent source-id mapping so multiple
    machines can be merged without primary-key collisions.
    """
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
        with source_conn:
            with psycopg.connect(database_url, row_factory=dict_row) as target_conn:
                _ensure_migration_map(target_conn)
                decision_map = _load_existing_map(target_conn, instance_id, "decisions")
                inserted = {
                    "decisions": _migrate_decisions(
                        source_conn,
                        target_conn,
                        instance_id,
                        decision_map,
                        batch_size,
                    )
                }
                inserted["execution_events"] = _migrate_simple_table(
                    source_conn,
                    target_conn,
                    instance_id,
                    "execution_events",
                    batch_size,
                )
                inserted["deal_events"] = _migrate_simple_table(
                    source_conn,
                    target_conn,
                    instance_id,
                    "deal_events",
                    batch_size,
                    conflict_lookup=("ticket",),
                )
                inserted["outcomes"] = _migrate_decision_child_table(
                    source_conn,
                    target_conn,
                    instance_id,
                    "outcomes",
                    decision_map,
                    batch_size,
                    conflict_lookup=("decision_id", "horizon_minutes"),
                )
                inserted["trade_outcomes"] = _migrate_decision_child_table(
                    source_conn,
                    target_conn,
                    instance_id,
                    "trade_outcomes",
                    decision_map,
                    batch_size,
                    conflict_lookup=("decision_id",),
                )
                _reset_sequences(target_conn)
                target_conn.commit()
                counts = {
                    table: _postgres_count(target_conn, table, instance_id)
                    for table in TABLES
                }
                return {"inserted": inserted, "counts": counts}
    finally:
        source_conn.close()


def _migrate_decisions(
    source_conn: sqlite3.Connection,
    target_conn: Any,
    instance_id: str,
    decision_map: dict[int, int],
    batch_size: int,
) -> int:
    source_columns = _sqlite_columns(source_conn, "decisions")
    target_columns = _postgres_columns(target_conn, "decisions")
    columns = _insert_columns(source_columns, target_columns)
    inserted = 0
    for rows in _sqlite_batches(source_conn, "decisions", batch_size):
        for row in rows:
            source_id = int(row["id"])
            if source_id in decision_map:
                continue
            target_id = _insert_row_returning_id(target_conn, "decisions", columns, row, instance_id)
            _record_map(target_conn, instance_id, "decisions", source_id, target_id)
            decision_map[source_id] = target_id
            inserted += 1
    return inserted


def _migrate_simple_table(
    source_conn: sqlite3.Connection,
    target_conn: Any,
    instance_id: str,
    table: str,
    batch_size: int,
    *,
    conflict_lookup: tuple[str, ...] = (),
) -> int:
    source_columns = _sqlite_columns(source_conn, table)
    if not source_columns:
        return 0
    target_columns = _postgres_columns(target_conn, table)
    columns = _insert_columns(source_columns, target_columns)
    existing = _load_existing_map(target_conn, instance_id, table)
    inserted = 0
    for rows in _sqlite_batches(source_conn, table, batch_size):
        for row in rows:
            source_id = int(row["id"])
            if source_id in existing:
                continue
            target_id = _insert_row_returning_id(
                target_conn,
                table,
                columns,
                row,
                instance_id,
                conflict_lookup=conflict_lookup,
            )
            _record_map(target_conn, instance_id, table, source_id, target_id)
            existing[source_id] = target_id
            inserted += 1
    return inserted


def _migrate_decision_child_table(
    source_conn: sqlite3.Connection,
    target_conn: Any,
    instance_id: str,
    table: str,
    decision_map: dict[int, int],
    batch_size: int,
    *,
    conflict_lookup: tuple[str, ...],
) -> int:
    source_columns = _sqlite_columns(source_conn, table)
    if not source_columns:
        return 0
    target_columns = _postgres_columns(target_conn, table)
    columns = _insert_columns(source_columns, target_columns)
    existing = _load_existing_map(target_conn, instance_id, table)
    inserted = 0
    for rows in _sqlite_batches(source_conn, table, batch_size):
        for row in rows:
            source_id = int(row["id"])
            if source_id in existing:
                continue
            source_decision_id = row["decision_id"]
            target_decision_id = decision_map.get(int(source_decision_id)) if source_decision_id is not None else None
            if target_decision_id is None:
                continue
            overrides = {"decision_id": target_decision_id}
            target_id = _insert_row_returning_id(
                target_conn,
                table,
                columns,
                row,
                instance_id,
                overrides=overrides,
                conflict_lookup=conflict_lookup,
            )
            _record_map(target_conn, instance_id, table, source_id, target_id)
            existing[source_id] = target_id
            inserted += 1
    return inserted


def _insert_row_returning_id(
    connection: Any,
    table: str,
    columns: list[str],
    row: sqlite3.Row,
    instance_id: str,
    *,
    overrides: dict[str, Any] | None = None,
    conflict_lookup: tuple[str, ...] = (),
) -> int:
    overrides = overrides or {}
    values = [instance_id if column == "instance_id" else overrides.get(column, row[column]) for column in columns]
    placeholders = ", ".join(["%s"] * len(columns))
    column_sql = ", ".join(columns)
    query = f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders}) ON CONFLICT DO NOTHING RETURNING id"
    inserted = connection.execute(query, values).fetchone()
    if inserted:
        return int(inserted["id"])
    if conflict_lookup:
        return _find_existing_id(connection, table, instance_id, columns, values, conflict_lookup)
    raise RuntimeError(f"insert skipped by conflict without lookup table={table} source_id={row['id']}")


def _find_existing_id(
    connection: Any,
    table: str,
    instance_id: str,
    columns: list[str],
    values: list[Any],
    conflict_lookup: tuple[str, ...],
) -> int:
    value_by_column = dict(zip(columns, values, strict=True))
    clauses = ["instance_id = %s"]
    params = [instance_id]
    for column in conflict_lookup:
        clauses.append(f"{column} = %s")
        params.append(value_by_column[column])
    row = connection.execute(
        f"SELECT id FROM {table} WHERE {' AND '.join(clauses)} ORDER BY id LIMIT 1",
        params,
    ).fetchone()
    if not row:
        raise RuntimeError(f"could not resolve conflicting row table={table} lookup={conflict_lookup}")
    return int(row["id"])


def _insert_columns(source_columns: list[str], target_columns: set[str]) -> list[str]:
    columns = [column for column in source_columns if column in target_columns and column not in {"id", "instance_id"}]
    if "instance_id" in target_columns:
        columns = ["instance_id", *columns]
    return columns


def _ensure_migration_map(connection: Any) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS journal_migration_map (
            instance_id TEXT NOT NULL,
            table_name TEXT NOT NULL,
            source_id INTEGER NOT NULL,
            target_id INTEGER NOT NULL,
            migrated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(instance_id, table_name, source_id)
        )
        """
    )


def _load_existing_map(connection: Any, instance_id: str, table: str) -> dict[int, int]:
    rows = connection.execute(
        """
        SELECT source_id, target_id
        FROM journal_migration_map
        WHERE instance_id = %s AND table_name = %s
        """,
        (instance_id, table),
    ).fetchall()
    return {int(row["source_id"]): int(row["target_id"]) for row in rows}


def _record_map(connection: Any, instance_id: str, table: str, source_id: int, target_id: int) -> None:
    connection.execute(
        """
        INSERT INTO journal_migration_map (instance_id, table_name, source_id, target_id)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT(instance_id, table_name, source_id) DO NOTHING
        """,
        (instance_id, table, source_id, target_id),
    )


def _sqlite_columns(connection: sqlite3.Connection, table: str) -> list[str]:
    try:
        rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    except sqlite3.OperationalError:
        return []
    return [str(row["name"]) for row in rows]


def _sqlite_batches(connection: sqlite3.Connection, table: str, batch_size: int) -> Iterable[list[sqlite3.Row]]:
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
