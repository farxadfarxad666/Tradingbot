"""Hard-window news blackout helper.

`MacroState.high_impact_event_now / _soon` are booleans derived from a
calendar collector and can lag the actual release by several minutes
(refresh cadence, calendar feed staleness). For ±N-minute hard blackout
around CPI/NFP/FOMC/PCE/PPI we read the calendar CSV directly and check
whether the current tick is inside ±N minutes of any high-impact USD
release.

Cached by file mtime so live trader_loop pays one read per calendar
refresh, not one read per iteration.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


_DEFAULT_CALENDAR_PATH = Path("data/raw/economic_calendar.csv")
# Currencies whose high-impact events spike XAUUSD. Gold reacts mainly to
# USD macro releases; ECB/CHF rate decisions occasionally matter but are
# noise vs. CPI/NFP/FOMC, so we keep this conservative.
_BLACKOUT_CURRENCIES = frozenset({"USD"})
# Events that move XAUUSD on release. Matches event names produced by
# `fred_release_calendar.py` and `external_calendar_collector.py`. We
# match by substring (case-insensitive) so "NFP / Employment Situation"
# triggers on "nfp" or "employment".
_BLACKOUT_EVENT_SUBSTRINGS = (
    "cpi",
    "nfp",
    "employment situation",
    "non-farm",
    "fomc",
    "fed funds",
    "interest rate decision",
    "pce",
    "ppi",
    "gdp",
)


@dataclass(frozen=True)
class NewsEvent:
    time: datetime
    currency: str
    impact: str
    event: str


@dataclass(frozen=True)
class BlackoutHit:
    event: NewsEvent
    minutes_to_event: float


class NewsWindow:
    """Loads and queries the high-impact news blackout window.

    Use as a singleton via `default()` for live code paths. Tests can
    instantiate with a custom path or events list for determinism.
    """

    def __init__(
        self,
        path: Path | None = None,
        *,
        events: list[NewsEvent] | None = None,
    ) -> None:
        self._path = Path(path) if path else _DEFAULT_CALENDAR_PATH
        self._events: list[NewsEvent] = events or []
        self._static_events = events is not None
        self._loaded_mtime: float | None = None if events is None else 0.0
        if events is None:
            self._maybe_reload()

    def check_blackout(
        self,
        now_utc: datetime,
        window_minutes: int,
    ) -> BlackoutHit | None:
        """Return BlackoutHit if `now_utc` is within ±window_minutes of any
        high-impact USD release; None otherwise.

        window_minutes <= 0 disables the gate.
        """
        if window_minutes <= 0:
            return None
        self._maybe_reload()
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        delta = timedelta(minutes=window_minutes)
        for ev in self._events:
            if abs(ev.time - now_utc) <= delta:
                mins = (ev.time - now_utc).total_seconds() / 60.0
                return BlackoutHit(event=ev, minutes_to_event=mins)
        return None

    def _maybe_reload(self) -> None:
        if self._static_events:
            return
        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            self._events = []
            self._loaded_mtime = None
            return
        if self._loaded_mtime is not None and self._loaded_mtime == mtime:
            return
        try:
            self._events = list(_iter_blackout_events(self._path))
        except OSError:
            self._events = []
        self._loaded_mtime = mtime


def _iter_blackout_events(path: Path):
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if (row.get("impact") or "").strip().upper() != "HIGH":
                continue
            currency = (row.get("currency") or "").strip().upper()
            if currency not in _BLACKOUT_CURRENCIES:
                continue
            event_name = (row.get("event") or "").strip()
            lower = event_name.lower()
            if not any(token in lower for token in _BLACKOUT_EVENT_SUBSTRINGS):
                continue
            time_str = (row.get("time") or "").strip()
            if not time_str:
                continue
            try:
                ts = datetime.fromisoformat(time_str.replace("Z", "+00:00"))
            except ValueError:
                continue
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            yield NewsEvent(
                time=ts,
                currency=currency,
                impact="HIGH",
                event=event_name,
            )


_default_window: NewsWindow | None = None


def default() -> NewsWindow:
    """Process-wide singleton with calendar mtime caching."""
    global _default_window
    if _default_window is None:
        _default_window = NewsWindow()
    return _default_window


def reset_default() -> None:
    """Drop the cached singleton — used by tests so each test gets a
    fresh load and doesn't see another test's events."""
    global _default_window
    _default_window = None
