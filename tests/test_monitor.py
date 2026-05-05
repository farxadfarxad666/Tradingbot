from __future__ import annotations

import json

from xauusd_system.monitor import DataMonitor, MonitorSchedule


def test_monitor_force_refresh_runs_all_jobs_and_writes_status(tmp_path, monkeypatch) -> None:
    calls: list[str] = []

    class FakeFundamentals:
        def collect(self, **kwargs):
            calls.append("fundamentals")
            return 10

    class FakePoliticalNews:
        def collect(self, **kwargs):
            calls.append("political_news")
            return 5

    class FakePolitical:
        def collect(self, **kwargs):
            calls.append("political")
            return 3

    class FakeStore:
        def import_all_raw(self):
            calls.append("db_import")
            return {"prices": 1, "fundamentals": 10, "political": 3, "economic_calendar": 2}

        def counts(self):
            return {"prices": 1, "fundamentals": 10, "political": 3, "economic_calendar": 2}

    monkeypatch.setattr("xauusd_system.monitor.FundamentalDataCollector", FakeFundamentals)
    monkeypatch.setattr("xauusd_system.monitor.PoliticalNewsCollector", FakePoliticalNews)
    monkeypatch.setattr("xauusd_system.monitor.PoliticalDataCollector", FakePolitical)
    monkeypatch.setattr("xauusd_system.monitor.MarketDataStore", FakeStore)
    monkeypatch.setattr(DataMonitor, "_refresh_prices", staticmethod(lambda from_date: (11, "updated=data/raw/xauusd_prices.csv added_rows=10")))
    monkeypatch.setattr(DataMonitor, "_refresh_calendar", staticmethod(lambda from_date, to_date: (2, "source=mt5-calendar")))

    status_path = tmp_path / "status.json"
    monitor = DataMonitor(MonitorSchedule(), status_path=status_path)

    monitor._refresh_if_due(1000.0, "2021-04-27", "2026-04-27", force=True)

    assert calls == ["fundamentals", "political_news", "political", "db_import"]
    payload = json.loads(status_path.read_text(encoding="utf-8"))
    assert payload["jobs"]["prices"]["message"] == "rows=11 updated=data/raw/xauusd_prices.csv added_rows=10"
    assert payload["jobs"]["fundamentals"]["ok"] is True
    assert payload["jobs"]["calendar"]["message"] == "rows=2 source=mt5-calendar"
    assert payload["jobs"]["db_import"]["rows"] == 16
    assert payload["db_counts"]["economic_calendar"] == 2


def test_monitor_calendar_falls_back_to_fred(monkeypatch) -> None:
    class FakeMt5Calendar:
        def __init__(self, **kwargs):
            pass

        def import_export(self, **kwargs):
            return 0

    class FakeFredCalendar:
        def collect(self, **kwargs):
            return 12

    monkeypatch.setattr("xauusd_system.monitor.MT5CalendarBridge", FakeMt5Calendar)
    monkeypatch.setattr("xauusd_system.monitor.FredReleaseCalendarCollector", FakeFredCalendar)

    assert DataMonitor._refresh_calendar("2021-04-27", "2026-12-31") == (12, "source=fred-calendar")


def test_monitor_safe_csv_refresh_preserves_existing_when_new_rows_degrade(tmp_path) -> None:
    output = tmp_path / "political.csv"
    output.write_text(
        "time,regime,safe_haven_pressure,note\n"
        + "".join(f"2026-04-{day:02d}T00:00:00+00:00,NORMAL,0,note {day}\n" for day in range(1, 11)),
        encoding="utf-8",
    )

    def degraded_collect(path):
        path.write_text(
            "time,regime,safe_haven_pressure,note\n"
            "2026-04-01T00:00:00+00:00,NORMAL,0,manual seed only\n",
            encoding="utf-8",
        )
        return 1

    rows, message = DataMonitor._safe_csv_refresh(output, degraded_collect)

    assert rows == 10
    assert "preserved=" in message
    assert "manual seed only" not in output.read_text(encoding="utf-8")


def test_monitor_safe_csv_refresh_retries_empty_result(tmp_path) -> None:
    output = tmp_path / "fundamentals.csv"
    attempts = 0

    def flaky_collect(path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            path.write_text("time,value\n", encoding="utf-8")
            return 0
        path.write_text("time,value\n2026-04-28T00:00:00+00:00,1\n", encoding="utf-8")
        return 1

    rows, message = DataMonitor._safe_csv_refresh(output, flaky_collect, attempts=2)

    assert rows == 1
    assert attempts == 2
    assert "attempts=2" in message
    assert "2026-04-28" in output.read_text(encoding="utf-8")


def test_monitor_safe_csv_refresh_seeds_temp_with_existing_rows(tmp_path) -> None:
    output = tmp_path / "fundamentals.csv"
    output.write_text(
        "time,value\n"
        "2026-04-27T00:00:00+00:00,1\n"
        "2026-04-28T00:00:00+00:00,2\n",
        encoding="utf-8",
    )

    def existing_aware_collect(path):
        assert path.exists()
        return sum(1 for _ in path.read_text(encoding="utf-8").splitlines()[1:])

    rows, message = DataMonitor._safe_csv_refresh(output, existing_aware_collect, attempts=2)

    assert rows == 2
    assert "attempted_rows=0" not in message
    assert "2026-04-28" in output.read_text(encoding="utf-8")


def test_monitor_live_snapshot_error_does_not_crash(monkeypatch, capsys) -> None:
    class FailingLiveDataSource:
        def snapshot(self, symbol):
            raise RuntimeError("MT5 initialize failed")

    monkeypatch.setattr("xauusd_system.monitor.LiveDataSource", FailingLiveDataSource)

    DataMonitor._print_live_snapshot("GOLD")

    output = capsys.readouterr().out
    assert "monitor=tick status=error error=RuntimeError: MT5 initialize failed" in output


def test_merge_price_refresh_keeps_existing_and_adds_new_rows(tmp_path) -> None:
    from xauusd_system.monitor import _merge_csv_by_time

    target = tmp_path / "xauusd_prices.csv"
    update = tmp_path / "xauusd_prices.monitor.tmp.csv"
    target.write_text(
        "time,open,high,low,close,tick_volume\n"
        "2026-04-27T00:00:00+00:00,1,2,0.5,1.5,10\n",
        encoding="utf-8",
    )
    update.write_text(
        "time,open,high,low,close,tick_volume\n"
        "2026-04-27T00:00:00+00:00,1,2,0.5,1.6,11\n"
        "2026-04-27T00:15:00+00:00,1.6,2,1.5,1.8,12\n",
        encoding="utf-8",
    )

    rows, added = _merge_csv_by_time(target, update)

    assert rows == 2
    assert added == 1
    assert "2026-04-27T00:15:00+00:00" in target.read_text(encoding="utf-8")
