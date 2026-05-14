from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from xauusd_system.journal_backup import backup_journal


def test_backup_journal_copies_sqlite_and_rotates_old_backups(tmp_path) -> None:
    source = tmp_path / "trades.sqlite3"
    with sqlite3.connect(source) as connection:
        connection.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY, value TEXT)")
        connection.execute("INSERT INTO sample (value) VALUES ('ok')")
        connection.commit()
    backup_dir = tmp_path / "backups"
    for day in range(1, 5):
        (backup_dir).mkdir(parents=True, exist_ok=True)
        (backup_dir / f"2026-05-0{day}.sqlite3").write_text("old", encoding="utf-8")

    result = backup_journal(
        source=source,
        backup_dir=backup_dir,
        keep_days=3,
        now=datetime(2026, 5, 14, tzinfo=timezone.utc),
    )

    assert result.backup.endswith("2026-05-14.sqlite3")
    with sqlite3.connect(result.backup) as connection:
        value = connection.execute("SELECT value FROM sample").fetchone()[0]
    assert value == "ok"
    assert len(list(backup_dir.glob("*.sqlite3"))) == 3
