from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from xauusd_system.journal import TradeJournal


DEFAULT_JOURNAL_PATH = Path("data/journal/trades.sqlite3")


def journal_source_exists(path: str | Path = DEFAULT_JOURNAL_PATH) -> bool:
    """Return True when the requested journal source is available.

    The default journal path is logical: with DATABASE_URL it resolves to
    PostgreSQL, even if the local SQLite file is absent.
    """

    journal = TradeJournal(path)
    return journal.backend == "postgres" or Path(path).exists()


def journal_source_name(path: str | Path = DEFAULT_JOURNAL_PATH) -> str:
    journal = TradeJournal(path)
    if journal.backend == "postgres":
        return f"postgres:{journal.instance_id}"
    return str(Path(path))


@contextmanager
def connect_journal(path: str | Path = DEFAULT_JOURNAL_PATH) -> Iterator[object]:
    journal = TradeJournal(path)
    with journal._connect() as connection:
        connection.row_factory = sqlite3.Row
        yield connection
