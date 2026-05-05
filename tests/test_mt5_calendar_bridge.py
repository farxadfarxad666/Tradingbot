from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timezone

from xauusd_system.data.mt5_calendar_bridge import MT5CalendarBridge
from xauusd_system.data.store import MarketDataStore


def test_mt5_calendar_bridge_converts_server_time_to_utc(tmp_path) -> None:
    source = tmp_path / "xauusd_mt5_calendar.csv"
    output = tmp_path / "economic_calendar.csv"
    db_path = tmp_path / "market.sqlite3"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "time",
                "server_gmt_offset_seconds",
                "currency",
                "importance",
                "event",
                "actual",
                "forecast",
                "previous",
                "source",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "time": "2026.04.27 16:30:00",
                "server_gmt_offset_seconds": "10800",
                "currency": "USD",
                "importance": "CALENDAR_IMPORTANCE_HIGH",
                "event": "Core CPI",
                "actual": "",
                "forecast": "0.300000",
                "previous": "0.200000",
                "source": "mt5-calendar",
            }
        )

    rows = MT5CalendarBridge(source_path=source, output_path=output, store=MarketDataStore(db_path)).import_export()

    assert rows == 1
    with output.open("r", encoding="utf-8", newline="") as handle:
        exported = list(csv.DictReader(handle))
    assert exported[0]["time"] == datetime(2026, 4, 27, 13, 30, tzinfo=timezone.utc).isoformat()
    assert exported[0]["impact"] == "HIGH"
    with sqlite3.connect(db_path) as connection:
        count = connection.execute("SELECT COUNT(*) FROM economic_calendar").fetchone()[0]
    assert count == 1


def test_mt5_calendar_bridge_filters_currency_and_impact(tmp_path) -> None:
    source = tmp_path / "xauusd_mt5_calendar.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["time", "currency", "importance", "event", "actual", "forecast", "previous"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "time": "2026-04-27T13:30:00+00:00",
                "currency": "USD",
                "importance": "LOW",
                "event": "Low Impact",
                "actual": "",
                "forecast": "",
                "previous": "",
            }
        )
        writer.writerow(
            {
                "time": "2026-04-27T14:00:00+00:00",
                "currency": "USD",
                "importance": "HIGH",
                "event": "High Impact",
                "actual": "",
                "forecast": "",
                "previous": "",
            }
        )
        writer.writerow(
            {
                "time": "2026-04-27T14:30:00+00:00",
                "currency": "EUR",
                "importance": "HIGH",
                "event": "EUR Event",
                "actual": "",
                "forecast": "",
                "previous": "",
            }
        )

    events = MT5CalendarBridge(source_path=source, output_path=tmp_path / "out.csv").load_export(
        currency="USD",
        min_impact="HIGH",
    )

    assert [event.event for event in events] == ["High Impact"]
