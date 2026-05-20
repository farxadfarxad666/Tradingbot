from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EconomicEvent:
    time: datetime
    currency: str
    impact: str
    event: str
    actual: str
    forecast: str
    previous: str
    source: str


class EconomicCalendar:
    def __init__(self, path: str | Path = "data/raw/economic_calendar.csv") -> None:
        self.path = Path(path)

    def load(self) -> list[EconomicEvent]:
        central_rows = self._central_rows()
        if central_rows is not None:
            return [self._parse(row) for row in central_rows if row.get("time")]
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            return [self._parse(row) for row in reader if row.get("time")]

    def save_events(self, events: list[EconomicEvent]) -> int:
        existing = self.load()
        by_key = {
            (event.time.isoformat(), event.currency, event.event, event.source): event
            for event in existing
        }
        for event in events:
            by_key[(event.time.isoformat(), event.currency, event.event, event.source)] = event
        merged = sorted(by_key.values(), key=lambda item: item.time)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["time", "currency", "impact", "event", "actual", "forecast", "previous", "source"],
            )
            writer.writeheader()
            for event in merged:
                writer.writerow(
                    {
                        "time": event.time.isoformat(),
                        "currency": event.currency,
                        "impact": event.impact,
                        "event": event.event,
                        "actual": event.actual,
                        "forecast": event.forecast,
                        "previous": event.previous,
                        "source": event.source,
                    }
                )
        return len(events)

    def upcoming(
        self,
        *,
        now: datetime | None = None,
        hours: int = 48,
        currency: str | None = "USD",
        min_impact: str = "HIGH",
    ) -> list[EconomicEvent]:
        current = now or datetime.now(timezone.utc)
        end = current + timedelta(hours=hours)
        min_rank = _impact_rank(min_impact)
        events = []
        for event in self.load():
            if not current <= event.time <= end:
                continue
            if currency and event.currency.upper() != currency.upper():
                continue
            if _impact_rank(event.impact) < min_rank:
                continue
            events.append(event)
        return sorted(events, key=lambda item: item.time)

    def blackout_flags(
        self,
        *,
        now: datetime | None = None,
        before_minutes: int = 60,
        after_minutes: int = 30,
    ) -> tuple[bool, bool]:
        current = now or datetime.now(timezone.utc)
        high_impact = self.upcoming(now=current - timedelta(minutes=after_minutes), hours=24)
        event_now = False
        event_soon = False
        for event in high_impact:
            start = event.time - timedelta(minutes=before_minutes)
            end = event.time + timedelta(minutes=after_minutes)
            if start <= current <= end:
                event_now = True
            elif current < event.time and event.time - current <= timedelta(minutes=before_minutes):
                event_soon = True
        return event_now, event_soon

    @staticmethod
    def _parse(row: dict[str, Any]) -> EconomicEvent:
        return EconomicEvent(
            time=datetime.fromisoformat(str(row["time"]).replace("Z", "+00:00")),
            currency=str(row.get("currency") or "").upper(),
            impact=str(row.get("impact") or "").upper(),
            event=str(row.get("event") or ""),
            actual=str(row.get("actual") or ""),
            forecast=str(row.get("forecast") or ""),
            previous=str(row.get("previous") or ""),
            source=str(row.get("source") or "manual"),
        )

    def _central_rows(self) -> list[dict[str, Any]] | None:
        if self.path != Path("data/raw/economic_calendar.csv"):
            return None
        try:
            from xauusd_system.data.store import MarketDataStore

            store = MarketDataStore()
            if store.backend != "postgres":
                return None
            return store.calendar_rows()
        except Exception:
            return None


def _impact_rank(value: str) -> int:
    return {
        "LOW": 1,
        "MEDIUM": 2,
        "HIGH": 3,
    }.get(value.upper(), 0)
