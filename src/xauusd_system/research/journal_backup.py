"""Journal backup — safe SQLite snapshot via online backup API.

Uses `sqlite3.Connection.backup()` — works on a LIVE database while supervisor writes to it.
Output: timestamped .sqlite3 in `data/journal/backups/`. Optional retention pruning.

Run:
    PYTHONPATH=src python -m xauusd_system.research.journal_backup
    PYTHONPATH=src python -m xauusd_system.research.journal_backup --keep 30
    PYTHONPATH=src python -m xauusd_system.research.journal_backup --output-dir /custom/path

Schedule (Windows Task Scheduler / cron):
    daily at 03:00 local time → keep 30 days
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_DB = Path("data/journal/trades.sqlite3")
DEFAULT_BACKUP_DIR = Path("data/journal/backups")


def backup_database(source: Path, backup_dir: Path) -> Path:
    """Create timestamped backup using SQLite online backup API.

    Safe to run while supervisor writes to the source DB — uses page-level locking
    rather than full DB lock.
    """
    if not source.exists():
        raise FileNotFoundError(f"Source DB not found: {source}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = backup_dir / f"trades.{stamp}.sqlite3"

    src = sqlite3.connect(str(source))
    try:
        dst = sqlite3.connect(str(target))
        try:
            # Online backup — copies pages in batches without locking source long.
            src.backup(dst, pages=200, sleep=0.005)
        finally:
            dst.close()
    finally:
        src.close()

    # Verify backup is readable + has expected tables
    verify = sqlite3.connect(str(target))
    try:
        tables = {row[0] for row in verify.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        required = {"decisions", "execution_events", "deal_events", "outcomes"}
        missing = required - tables
        if missing:
            raise RuntimeError(f"Backup missing required tables: {sorted(missing)}")
        decisions_count = verify.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
    finally:
        verify.close()

    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"[ok] {target.name}  size={size_mb:.2f}MB  decisions={decisions_count}")
    return target


def prune_old_backups(backup_dir: Path, keep: int) -> int:
    """Keep the `keep` most recent backups, delete older. Returns count pruned."""
    if not backup_dir.exists():
        return 0
    backups = sorted(
        (p for p in backup_dir.glob("trades.*.sqlite3") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    to_delete = backups[keep:]
    for p in to_delete:
        try:
            p.unlink()
            print(f"[prune] removed {p.name}")
        except OSError as exc:
            print(f"[warn] cannot delete {p.name}: {exc}", file=sys.stderr)
    return len(to_delete)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backup the trades.sqlite3 journal")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Source DB path")
    parser.add_argument("--output-dir", default=str(DEFAULT_BACKUP_DIR), help="Backup destination directory")
    parser.add_argument("--keep", type=int, default=30, help="Number of recent backups to retain")
    args = parser.parse_args()

    source = Path(args.db)
    backup_dir = Path(args.output_dir)
    target = backup_database(source, backup_dir)
    pruned = prune_old_backups(backup_dir, args.keep)
    if pruned:
        print(f"Retention: kept {args.keep}, pruned {pruned}")


if __name__ == "__main__":
    main()
