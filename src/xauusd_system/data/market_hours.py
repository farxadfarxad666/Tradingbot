"""Forex/gold market hours helper.

XAUUSD on XM and most brokers follows forex trading hours:
- Closes Friday 21:00 UTC (after NY close at 17:00 EST)
- Opens Sunday 22:00 UTC (Sydney open; 21:00 UTC during DST)

Used to skip AI API calls (cost saving) and avoid running analysis on
stale frozen ticks when the market is closed.
"""
from __future__ import annotations

from datetime import datetime, timezone


def is_forex_open(tick_time: datetime) -> bool:
    """Return True if forex/XAUUSD market is open at the given UTC time.

    Conservative window — assumes UK/winter DST. False-positives risk extra
    AI calls (minor cost), false-negatives risk skipping a valid Sunday-evening
    re-open hour; we lean to "closed" during weekend boundaries to be safe.
    """
    if tick_time.tzinfo is None:
        tick_time = tick_time.replace(tzinfo=timezone.utc)
    else:
        tick_time = tick_time.astimezone(timezone.utc)
    weekday = tick_time.weekday()  # Mon=0..Sun=6
    hour = tick_time.hour
    if weekday == 5:  # Saturday — always closed
        return False
    if weekday == 4 and hour >= 21:  # Friday 21:00 UTC and later
        return False
    if weekday == 6 and hour < 22:  # Sunday before 22:00 UTC
        return False
    return True


def market_closed_reason(tick_time: datetime) -> str:
    """Human-readable reason when market is closed."""
    if tick_time.tzinfo is None:
        tick_time = tick_time.replace(tzinfo=timezone.utc)
    else:
        tick_time = tick_time.astimezone(timezone.utc)
    weekday = tick_time.weekday()
    if weekday == 5:
        return "weekend (Saturday)"
    if weekday == 4 and tick_time.hour >= 21:
        return f"weekend (Friday {tick_time.hour:02d}:00 UTC, market closed at 21:00)"
    if weekday == 6 and tick_time.hour < 22:
        return f"weekend (Sunday {tick_time.hour:02d}:00 UTC, market opens 22:00)"
    return "open"
