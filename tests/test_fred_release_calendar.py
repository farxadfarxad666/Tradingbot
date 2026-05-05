from __future__ import annotations

import os

from xauusd_system.data.fred_release_calendar import FredReleaseCalendarCollector


def test_fred_release_calendar_writes_rows(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", "test")

    def fake_release_dates(release_id: int, from_date: str, to_date: str, api_key: str) -> list[str]:
        return ["2026-04-29"]

    monkeypatch.setattr(FredReleaseCalendarCollector, "_release_dates", staticmethod(fake_release_dates))
    output = tmp_path / "economic_calendar.csv"

    rows = FredReleaseCalendarCollector().collect(
        from_date="2026-04-01",
        to_date="2026-04-30",
        output=output,
    )

    text = output.read_text(encoding="utf-8")
    assert rows >= 1
    assert "USD" in text
    assert "FRED release calendar" in text

