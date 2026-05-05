from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from xauusd_system.data.http import get_json


@dataclass(frozen=True)
class FredRelease:
    release_id: int
    name: str
    currency: str
    impact: str
    event: str
    hour_utc: int
    minute_utc: int


HIGH_IMPACT_RELEASES = [
    FredRelease(10, "Consumer Price Index", "USD", "HIGH", "CPI", 12, 30),
    FredRelease(50, "Employment Situation", "USD", "HIGH", "NFP / Employment Situation", 12, 30),
    FredRelease(54, "Gross Domestic Product", "USD", "HIGH", "GDP", 12, 30),
    FredRelease(110, "Personal Income and Outlays", "USD", "HIGH", "PCE / Personal Income", 12, 30),
]


class FredReleaseCalendarCollector:
    def collect(
        self,
        *,
        from_date: str,
        to_date: str,
        output: str | Path = "data/raw/economic_calendar.csv",
    ) -> int:
        api_key = os.getenv("FRED_API_KEY")
        if not api_key:
            raise RuntimeError("FRED_API_KEY is required for FRED release calendar")

        rows: list[dict[str, str]] = []
        for release in HIGH_IMPACT_RELEASES:
            for day in self._release_dates(release.release_id, from_date, to_date, api_key):
                event_time = datetime.fromisoformat(day).replace(
                    hour=release.hour_utc,
                    minute=release.minute_utc,
                    second=0,
                    microsecond=0,
                    tzinfo=timezone.utc,
                )
                rows.append(
                    {
                        "time": event_time.isoformat(),
                        "currency": release.currency,
                        "impact": release.impact,
                        "event": release.event,
                        "actual": "",
                        "forecast": "",
                        "previous": "",
                        "source": f"FRED release calendar {release.release_id}",
                    }
                )

        rows.sort(key=lambda item: item["time"])
        self._write(rows, output)
        return len(rows)

    @staticmethod
    def _release_dates(release_id: int, from_date: str, to_date: str, api_key: str) -> list[str]:
        url = "https://api.stlouisfed.org/fred/release/dates"
        params = {
            "release_id": str(release_id),
            "api_key": api_key,
            "file_type": "json",
            "realtime_start": from_date,
            "realtime_end": to_date,
            "include_release_dates_with_no_data": "true",
            "limit": "10000",
            "sort_order": "asc",
        }
        payload = get_json(url, params)
        dates = []
        for row in payload.get("release_dates", []):
            day = row.get("date")
            if day:
                dates.append(day)
        return dates

    @staticmethod
    def _write(rows: list[dict[str, str]], output: str | Path) -> None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["time", "currency", "impact", "event", "actual", "forecast", "previous", "source"],
            )
            writer.writeheader()
            writer.writerows(rows)
