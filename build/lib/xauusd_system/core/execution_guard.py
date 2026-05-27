"""MT5 execution circuit breaker — spread shock detection and cooldown state.

Round-3 audit #7. Goal: don't fire orders when spread is shocked (news,
liquidity vacuum, broker rollover). Detection compares current tick
spread to a rolling baseline computed from recent `decisions.spread`
values in the journal. When current > `multiplier × baseline`, we
record a shock timestamp in a small JSON state file. The risk engine
reads that file on every evaluate and blocks new entries for the
configured cooldown window after the most recent shock.

The state file is small (< 200 bytes), updated only on shock detection,
and read with mtime-guarded caching so the hot loop pays no I/O when
quiet.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


_DEFAULT_STATE_PATH = Path("data/runtime/execution_shock.json")
_DEFAULT_JOURNAL_PATH = Path("data/journal/trades.sqlite3")


@dataclass(frozen=True)
class ShockRecord:
    occurred_at: datetime
    baseline_spread: float
    observed_spread: float
    multiplier: float

    def to_json(self) -> dict:
        return {
            "occurred_at": self.occurred_at.isoformat(),
            "baseline_spread": round(self.baseline_spread, 5),
            "observed_spread": round(self.observed_spread, 5),
            "multiplier": round(self.multiplier, 3),
        }


def load_recent_shock(path: Path | None = None) -> ShockRecord | None:
    p = Path(path) if path else _DEFAULT_STATE_PATH
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        ts = datetime.fromisoformat(str(payload.get("occurred_at") or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ShockRecord(
        occurred_at=ts,
        baseline_spread=float(payload.get("baseline_spread") or 0.0),
        observed_spread=float(payload.get("observed_spread") or 0.0),
        multiplier=float(payload.get("multiplier") or 0.0),
    )


def record_shock(shock: ShockRecord, path: Path | None = None) -> None:
    p = Path(path) if path else _DEFAULT_STATE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(shock.to_json(), indent=2), encoding="utf-8")


def rolling_spread_baseline(
    lookback: int,
    *,
    journal_path: Path | None = None,
) -> float | None:
    """Median of `spread` field across the last `lookback` decisions.

    Median (not mean) so a single shock event in the lookback window
    cannot pollute the baseline that the next-iteration shock check
    compares against.
    """
    if lookback <= 0:
        return None
    if journal_path is None:
        try:
            from xauusd_system.journal import TradeJournal

            rows = TradeJournal().latest(limit=int(lookback))
            spreads = [float(row["spread"]) for row in rows if row.get("spread") is not None]
            return _median_positive(spreads)
        except Exception:
            pass
    p = Path(journal_path) if journal_path else _DEFAULT_JOURNAL_PATH
    if not p.exists():
        return None
    try:
        conn = sqlite3.connect(str(p))
        cur = conn.cursor()
        cur.execute(
            "SELECT spread FROM decisions WHERE spread IS NOT NULL "
            "ORDER BY rowid DESC LIMIT ?",
            (int(lookback),),
        )
        spreads = [float(row[0]) for row in cur.fetchall() if row[0] is not None]
        conn.close()
    except (sqlite3.DatabaseError, OSError):
        return None
    return _median_positive(spreads)


def _median_positive(values: list[float]) -> float | None:
    spreads = [s for s in values if s > 0]
    if not spreads:
        return None
    spreads.sort()
    mid = len(spreads) // 2
    if len(spreads) % 2 == 1:
        return spreads[mid]
    return 0.5 * (spreads[mid - 1] + spreads[mid])


def is_in_cooldown(
    shock: ShockRecord | None,
    cooldown_seconds: int,
    *,
    now: datetime | None = None,
) -> tuple[bool, float]:
    """Returns (in_cooldown, seconds_remaining)."""
    if shock is None or cooldown_seconds <= 0:
        return False, 0.0
    now = now or datetime.now(timezone.utc)
    age = (now - shock.occurred_at).total_seconds()
    if age >= cooldown_seconds:
        return False, 0.0
    return True, max(0.0, cooldown_seconds - age)
