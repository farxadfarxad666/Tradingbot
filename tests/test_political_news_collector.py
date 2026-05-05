from __future__ import annotations

import csv
from pathlib import Path
from uuid import uuid4

from xauusd_system.data.political_news_collector import (
    NewsSource,
    PoliticalNewsCollector,
    score_political_headline,
)


def _workspace_tmp(name: str) -> Path:
    path = Path("data/runtime/test_political_news") / f"{name}-{uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def test_score_political_headline_treats_plain_sanctions_as_caution() -> None:
    score, category = score_political_headline("Treasury sanctions Iran missile procurement network")

    assert 0.25 <= score < 0.7
    assert category == "sanctions_trade"


def test_score_political_headline_blocks_real_supply_shock() -> None:
    score, category = score_political_headline("Oil tanker attack disrupts Strait of Hormuz shipping")

    assert score >= 0.8
    assert category == "commodity_supply_shock"


def test_score_political_headline_does_not_match_federal_as_fed() -> None:
    score, category = score_political_headline("Man sentenced to federal prison for wire fraud")

    assert score == 0.0
    assert category == "info"


def test_political_news_collector_reads_rss_without_network(monkeypatch) -> None:
    tmp_path = _workspace_tmp("rss")
    rss = """<?xml version="1.0"?>
    <rss><channel>
      <item>
        <title>Defense Department reports Red Sea missile attack</title>
        <link>https://example.test/news</link>
        <pubDate>Mon, 27 Apr 2026 12:30:00 GMT</pubDate>
      </item>
    </channel></rss>
    """

    def fake_get_text(url: str, params=None, timeout: int = 30) -> str:
        return rss

    monkeypatch.setattr("xauusd_system.data.political_news_collector.get_text", fake_get_text)
    collector = PoliticalNewsCollector([NewsSource("test", "https://example.test/rss")])
    output = tmp_path / "political_news.csv"

    rows = collector.collect(output=output, include_gdelt=False)

    assert rows == 1
    with output.open("r", encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    assert records[0]["source"] == "test"
    assert records[0]["category"] == "commodity_supply_shock"


def test_political_news_preserves_existing_csv_when_sources_empty(monkeypatch) -> None:
    tmp_path = _workspace_tmp("preserve")
    output = tmp_path / "political_news.csv"
    output.write_text(
        "time,source,title,link,risk_score,category\n"
        "2026-04-27T12:30:00+00:00,test,Existing headline,https://example.test,0.8,commodity_supply_shock\n",
        encoding="utf-8",
    )
    def fake_get_text(url: str, params=None, timeout: int = 30) -> str:
        raise TimeoutError("network unavailable")

    monkeypatch.setattr("xauusd_system.data.political_news_collector.get_text", fake_get_text)
    collector = PoliticalNewsCollector([NewsSource("empty", "https://example.test/rss")])

    rows = collector.collect(output=output, include_gdelt=False)

    assert rows == 1
    assert "Existing headline" in output.read_text(encoding="utf-8")


def test_political_points_convert_headlines_to_regime(monkeypatch) -> None:
    rss = """<?xml version="1.0"?>
    <rss><channel>
      <item>
        <title>Government shutdown and debt ceiling default risk rises</title>
        <link>https://example.test/news</link>
        <pubDate>Mon, 27 Apr 2026 12:30:00 GMT</pubDate>
      </item>
    </channel></rss>
    """

    def fake_get_text(url: str, params=None, timeout: int = 30) -> str:
        return rss

    monkeypatch.setattr("xauusd_system.data.political_news_collector.get_text", fake_get_text)
    collector = PoliticalNewsCollector([NewsSource("test", "https://example.test/rss")])

    points = collector.political_points(include_gdelt=False)

    assert points
    assert points[0][1] == "HIGH"
    assert "Government shutdown" in points[0][3]
