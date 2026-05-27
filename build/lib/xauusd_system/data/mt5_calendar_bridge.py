from __future__ import annotations

import csv
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.data.economic_calendar import EconomicCalendar, EconomicEvent
from xauusd_system.data.store import MarketDataStore


MT5_CALENDAR_FILENAME = "xauusd_mt5_calendar.csv"


class MT5CalendarBridge:
    """Import economic calendar rows exported by an MQL5 script/EA."""

    def __init__(
        self,
        *,
        source_path: str | Path | None = None,
        output_path: str | Path = "data/raw/economic_calendar.csv",
        store: MarketDataStore | None = None,
    ) -> None:
        self.source_path = Path(source_path) if source_path else default_mt5_common_calendar_path()
        self.output_path = Path(output_path)
        self.store = store or MarketDataStore()

    def import_export(self, *, currency: str | None = "USD", min_impact: str = "LOW") -> int:
        events = self.load_export(currency=currency, min_impact=min_impact)
        if not events:
            return 0
        rows = EconomicCalendar(self.output_path).save_events(events)
        self.store.import_calendar_csv(self.output_path)
        return rows

    def load_export(self, *, currency: str | None = "USD", min_impact: str = "LOW") -> list[EconomicEvent]:
        if not self.source_path.exists():
            return []
        min_rank = _impact_rank(min_impact)
        events: list[EconomicEvent] = []
        with self.source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                event = self._parse_row(row)
                if currency and event.currency.upper() != currency.upper():
                    continue
                if _impact_rank(event.impact) < min_rank:
                    continue
                events.append(event)
        return sorted(events, key=lambda item: item.time)

    @staticmethod
    def _parse_row(row: dict[str, str]) -> EconomicEvent:
        time_text = _first(row, "time_utc", "utc_time", "time", "server_time")
        offset_text = _first(row, "server_gmt_offset_seconds", "gmt_offset_seconds")
        event_time = _parse_calendar_time(time_text, offset_text)
        importance = _first(row, "importance", "impact", "impact_type")
        return EconomicEvent(
            time=event_time,
            currency=_first(row, "currency").upper() or "USD",
            impact=_normalize_importance(importance),
            event=_first(row, "event", "name", "event_name"),
            actual=_first(row, "actual", "actual_value"),
            forecast=_first(row, "forecast", "forecast_value"),
            previous=_first(row, "previous", "prev", "previous_value", "prev_value"),
            source=_first(row, "source") or "mt5-calendar",
        )


def default_mt5_common_calendar_path(filename: str = MT5_CALENDAR_FILENAME) -> Path:
    configured = os.getenv("MT5_CALENDAR_EXPORT")
    if configured:
        return Path(configured)
    appdata = os.getenv("APPDATA")
    if appdata:
        return Path(appdata) / "MetaQuotes" / "Terminal" / "Common" / "Files" / filename
    return Path("data/raw") / filename


def _parse_calendar_time(value: str, offset_seconds: str = "") -> datetime:
    value = value.strip()
    if not value:
        raise ValueError("MT5 calendar row has no time")
    normalized = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        parsed = datetime.strptime(value, "%Y.%m.%d %H:%M:%S")
    if parsed.tzinfo is not None:
        return parsed.astimezone(timezone.utc)
    offset = _safe_int(offset_seconds)
    return parsed.replace(tzinfo=timezone.utc) - timedelta(seconds=offset)


def _normalize_importance(value: str) -> str:
    text = value.strip().upper()
    if not text:
        return "LOW"
    if text in {"LOW", "MEDIUM", "HIGH"}:
        return text
    if "HIGH" in text:
        return "HIGH"
    if "MEDIUM" in text or "MODERATE" in text:
        return "MEDIUM"
    if "LOW" in text:
        return "LOW"
    number = _safe_int(text)
    if number >= 3:
        return "HIGH"
    if number == 2:
        return "MEDIUM"
    return "LOW"


def _impact_rank(value: str) -> int:
    return {"LOW": 1, "MEDIUM": 2, "HIGH": 3}.get(value.upper(), 0)


def _first(row: dict[str, str], *names: str) -> str:
    lowered = {key.lower(): value for key, value in row.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value is not None:
            return value.strip()
    return ""


def _safe_int(value: str) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0
