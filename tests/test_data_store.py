from __future__ import annotations

from xauusd_system.data.store import MarketDataStore


def test_market_store_import_replaces_stale_political_rows(tmp_path) -> None:
    csv_path = tmp_path / "political.csv"
    db_path = tmp_path / "market.sqlite3"
    store = MarketDataStore(db_path)

    csv_path.write_text(
        "time,regime,safe_haven_pressure,note\n"
        "2026-04-27T00:00:00+00:00,HIGH,0.8,old\n",
        encoding="utf-8",
    )
    assert store.import_political_csv(csv_path) == 1

    csv_path.write_text(
        "time,regime,safe_haven_pressure,note\n"
        "2026-04-28T00:00:00+00:00,NORMAL,0.0,new\n",
        encoding="utf-8",
    )
    assert store.import_political_csv(csv_path) == 1

    assert store.counts()["political"] == 1


def test_market_store_missing_csv_does_not_clear_existing_rows(tmp_path) -> None:
    csv_path = tmp_path / "fundamentals.csv"
    db_path = tmp_path / "market.sqlite3"
    store = MarketDataStore(db_path)

    csv_path.write_text(
        "time,dxy_trend,us10y_trend,real_yield_trend,fed_bias,inflation_surprise,jobs_surprise\n"
        "2026-04-28T00:00:00+00:00,0,0,0,0,0,0\n",
        encoding="utf-8",
    )
    assert store.import_fundamentals_csv(csv_path) == 1
    csv_path.unlink()

    assert store.import_fundamentals_csv(csv_path) == 0
    assert store.counts()["fundamentals"] == 1

    csv_path.write_text(
        "time,dxy_trend,us10y_trend,real_yield_trend,fed_bias,inflation_surprise,jobs_surprise\n",
        encoding="utf-8",
    )
    assert store.import_fundamentals_csv(csv_path) == 0
    assert store.counts()["fundamentals"] == 1


def test_market_store_reads_latest_fundamental_and_calendar_rows(tmp_path) -> None:
    db_path = tmp_path / "market.sqlite3"
    fundamentals = tmp_path / "fundamentals.csv"
    calendar = tmp_path / "calendar.csv"
    store = MarketDataStore(db_path)

    fundamentals.write_text(
        "time,dxy_trend,us10y_trend,real_yield_trend,fed_bias,inflation_surprise,jobs_surprise\n"
        "2026-04-27T00:00:00+00:00,0,0.1,0.2,0.3,0.4,0.5\n"
        "2026-04-28T00:00:00+00:00,0,0.6,0.7,0.8,0.9,1.0\n",
        encoding="utf-8",
    )
    calendar.write_text(
        "time,currency,impact,event,actual,forecast,previous,source\n"
        "2026-04-28T12:30:00+00:00,USD,HIGH,CPI,,,,test\n",
        encoding="utf-8",
    )

    assert store.import_fundamentals_csv(fundamentals) == 2
    assert store.import_calendar_csv(calendar) == 1

    latest = store.latest_fundamental()
    assert latest is not None
    assert latest["time"] == "2026-04-28T00:00:00+00:00"
    assert latest["jobs_surprise"] == 1.0
    assert store.calendar_rows()[0]["event"] == "CPI"
