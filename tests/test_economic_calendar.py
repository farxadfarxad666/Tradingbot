from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone

from xauusd_system.data.economic_calendar import EconomicCalendar


def test_upcoming_filters_high_impact_usd_events(tmp_path) -> None:
    calendar_path = tmp_path / "calendar.csv"
    now = datetime(2026, 4, 27, 12, 0, tzinfo=timezone.utc)
    with calendar_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["time", "currency", "impact", "event", "actual", "forecast", "previous", "source"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "time": (now + timedelta(hours=2)).isoformat(),
                "currency": "USD",
                "impact": "HIGH",
                "event": "FOMC Statement",
                "actual": "",
                "forecast": "",
                "previous": "",
                "source": "test",
            }
        )
        writer.writerow(
            {
                "time": (now + timedelta(hours=2)).isoformat(),
                "currency": "EUR",
                "impact": "HIGH",
                "event": "ECB Speech",
                "actual": "",
                "forecast": "",
                "previous": "",
                "source": "test",
            }
        )

    events = EconomicCalendar(calendar_path).upcoming(now=now, hours=4)

    assert len(events) == 1
    assert events[0].event == "FOMC Statement"


def test_blackout_flags_detect_event_window(tmp_path) -> None:
    calendar_path = tmp_path / "calendar.csv"
    now = datetime(2026, 4, 27, 12, 0, tzinfo=timezone.utc)
    with calendar_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["time", "currency", "impact", "event", "actual", "forecast", "previous", "source"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "time": (now + timedelta(minutes=30)).isoformat(),
                "currency": "USD",
                "impact": "HIGH",
                "event": "CPI",
                "actual": "",
                "forecast": "0.3%",
                "previous": "0.2%",
                "source": "test",
            }
        )

    event_now, event_soon = EconomicCalendar(calendar_path).blackout_flags(now=now)

    assert event_now is True
    assert event_soon is False

