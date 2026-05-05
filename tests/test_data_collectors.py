from __future__ import annotations

import csv

from xauusd_system.data.fundamental_collector import _trend_map
from xauusd_system.data.political_collector import PoliticalDataCollector


def test_trend_map_normalizes_change() -> None:
    values = {
        "2026-01-01": 1.0,
        "2026-01-02": 1.1,
        "2026-01-03": 1.2,
        "2026-01-04": 1.3,
        "2026-01-05": 1.4,
        "2026-01-06": 1.6,
    }

    trends = _trend_map(values, lookback=5)

    assert trends["2026-01-01"] == 0.0
    assert round(trends["2026-01-06"], 2) == 0.6


def test_political_collector_writes_manual_seed(tmp_path) -> None:
    output = tmp_path / "political.csv"

    rows = PoliticalDataCollector().collect(
        from_date="2021-04-27",
        to_date="2026-04-27",
        output=output,
        include_gdelt_recent=False,
        include_gdelt_historical=False,
        include_news=False,
    )

    with output.open("r", encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))

    assert rows >= 1
    assert any(record["regime"] == "HIGH" for record in records)
    assert any("Russia Ukraine" in record["note"] for record in records)


def test_political_collector_does_not_mix_company_filings(tmp_path) -> None:
    output = tmp_path / "political.csv"

    PoliticalDataCollector().collect(
        from_date="2026-04-26",
        to_date="2026-04-27",
        output=output,
        include_gdelt_recent=False,
        include_gdelt_historical=False,
        include_news=False,
    )

    with output.open("r", encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))

    assert all("S&P500/mega-cap filing risk proxy" not in record["note"] for record in records)
