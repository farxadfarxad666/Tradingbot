from __future__ import annotations

import argparse
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class JournalBackupResult:
    source: str
    backup: str
    removed: list[str]


def backup_journal(
    *,
    source: str | Path = "data/journal/trades.sqlite3",
    backup_dir: str | Path = "data/journal/backups",
    keep_days: int = 30,
    now: datetime | None = None,
) -> JournalBackupResult:
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"journal not found: {source_path}")
    current = now or datetime.now(timezone.utc)
    target_dir = Path(backup_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    backup_path = target_dir / f"{current.date().isoformat()}.sqlite3"
    with sqlite3.connect(source_path) as src, sqlite3.connect(backup_path) as dst:
        src.backup(dst)
    removed = _rotate_backups(target_dir, keep_days=keep_days)
    return JournalBackupResult(
        source=str(source_path),
        backup=str(backup_path),
        removed=[str(item) for item in removed],
    )


def _rotate_backups(path: Path, *, keep_days: int) -> list[Path]:
    if keep_days <= 0:
        return []
    backups = sorted(path.glob("*.sqlite3"), key=lambda item: item.name, reverse=True)
    removed: list[Path] = []
    for item in backups[keep_days:]:
        try:
            item.unlink()
        except OSError:
            continue
        removed.append(item)
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Back up the trading journal SQLite database.")
    parser.add_argument("--source", default="data/journal/trades.sqlite3")
    parser.add_argument("--backup-dir", default="data/journal/backups")
    parser.add_argument("--keep-days", type=int, default=30)
    args = parser.parse_args()
    result = backup_journal(source=args.source, backup_dir=args.backup_dir, keep_days=args.keep_days)
    print(f"backup={result.backup} removed={len(result.removed)} source={result.source}")


if __name__ == "__main__":
    main()
