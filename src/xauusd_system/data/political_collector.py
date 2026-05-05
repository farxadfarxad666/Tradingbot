from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from xauusd_system.data.http import get_json
from xauusd_system.data.political_news_collector import PoliticalNewsCollector


@dataclass(frozen=True)
class PoliticalPoint:
    time: datetime
    regime: str
    safe_haven_pressure: float
    note: str


class PoliticalDataCollector:
    def collect(
        self,
        *,
        from_date: str,
        to_date: str,
        output: str | Path = "data/raw/political.csv",
        include_gdelt_recent: bool = True,
        include_gdelt_historical: bool = False,
        include_news: bool = True,
    ) -> int:
        points = self._manual_seed(from_date, to_date)
        if include_gdelt_historical:
            points.extend(self._gdelt_historical_points(from_date, to_date))
        if include_gdelt_recent:
            points.extend(self._gdelt_recent_points())
        if include_news:
            points.extend(self._political_news_points())
        points = _dedupe_sorted(points)
        self._write(points, output)
        return len(points)

    @staticmethod
    def _political_news_points() -> list[PoliticalPoint]:
        try:
            collector = PoliticalNewsCollector()
            items = collector.latest_items()
            collector.save_items(items)
            raw_points = collector.political_points(items=items)
        except Exception:
            return []
        return [
            PoliticalPoint(
                time=time,
                regime=regime,
                safe_haven_pressure=pressure,
                note=note,
            )
            for time, regime, pressure, note in raw_points
        ]

    @staticmethod
    def _manual_seed(from_date: str, to_date: str) -> list[PoliticalPoint]:
        start = _parse_date(from_date)
        end = _parse_date(to_date)
        seed = [
            PoliticalPoint(start, "NORMAL", 0.0, "baseline"),
            PoliticalPoint(_dt("2022-02-24"), "HIGH", 0.8, "Russia Ukraine escalation"),
            PoliticalPoint(_dt("2023-03-10"), "CAUTION", 0.35, "US regional banking stress"),
            PoliticalPoint(_dt("2023-10-07"), "HIGH", 0.7, "Middle East escalation"),
            PoliticalPoint(_dt("2024-04-13"), "HIGH", 0.75, "Iran Israel escalation"),
            PoliticalPoint(_dt("2024-11-05"), "CAUTION", 0.3, "US election risk window"),
            PoliticalPoint(_dt("2025-01-20"), "CAUTION", 0.25, "US administration transition risk"),
        ]
        return [point for point in seed if start <= point.time <= end]

    def _gdelt_historical_points(self, from_date: str, to_date: str) -> list[PoliticalPoint]:
        points: list[PoliticalPoint] = []
        start = _parse_date(from_date).replace(day=1)
        end = _parse_date(to_date)
        current = start
        while current <= end:
            next_month = _add_months(current, 1)
            score = self._gdelt_doc_count_score(current, min(next_month, end))
            regime = "HIGH" if score >= 0.7 else "CAUTION" if score >= 0.25 else "NORMAL"
            points.append(
                PoliticalPoint(
                    time=current,
                    regime=regime,
                    safe_haven_pressure=round(score, 3),
                    note="GDELT monthly geopolitical/news risk proxy",
                )
            )
            current = next_month
        return points

    @staticmethod
    def _gdelt_doc_count_score(start: datetime, end: datetime) -> float:
        query = (
            '("war escalation" OR sanctions OR "missile attack" OR "middle east" '
            'OR "russia ukraine" OR "iran israel" OR "banking crisis" OR "debt ceiling")'
        )
        url = "https://api.gdeltproject.org/api/v2/doc/doc"
        params = {
            "query": query,
            "mode": "artlist",
            "format": "json",
            "maxrecords": "250",
            "startdatetime": start.strftime("%Y%m%d%H%M%S"),
            "enddatetime": end.strftime("%Y%m%d%H%M%S"),
        }
        try:
            payload = get_json(url, params, timeout=45)
        except Exception:
            return 0.0
        return min(len(payload.get("articles", [])) / 250.0, 1.0)

    def _gdelt_recent_points(self) -> list[PoliticalPoint]:
        query = (
            '("war escalation" OR sanctions OR "missile attack" OR "middle east" '
            'OR "russia ukraine" OR "iran israel" OR "banking crisis")'
        )
        url = "https://api.gdeltproject.org/api/v2/doc/doc"
        params = {
            "query": query,
            "mode": "timelinevolraw",
            "format": "json",
            "timespan": "3months",
        }
        try:
            payload = get_json(url, params, timeout=45)
        except Exception:
            return []
        timeline = payload.get("timeline", [])
        points: list[PoliticalPoint] = []
        for row in timeline[-14:]:
            day_raw = row.get("date")
            count_raw = row.get("value")
            if not day_raw:
                continue
            try:
                count = float(count_raw or 0.0)
                time = _parse_gdelt_date(str(day_raw))
            except ValueError:
                continue
            pressure = min(count / 100.0, 1.0)
            regime = "HIGH" if pressure >= 0.7 else "CAUTION" if pressure >= 0.25 else "NORMAL"
            points.append(
                PoliticalPoint(
                    time=time,
                    regime=regime,
                    safe_haven_pressure=round(pressure, 3),
                    note="GDELT recent geopolitical/news volume proxy",
                )
            )
        return points

    @staticmethod
    def _write(points: list[PoliticalPoint], output: str | Path) -> None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["time", "regime", "safe_haven_pressure", "note"],
            )
            writer.writeheader()
            for point in points:
                writer.writerow(
                    {
                        "time": point.time.isoformat(),
                        "regime": point.regime,
                        "safe_haven_pressure": point.safe_haven_pressure,
                        "note": point.note,
                    }
                )


def _dedupe_sorted(points: list[PoliticalPoint]) -> list[PoliticalPoint]:
    by_key: dict[tuple[str, str], PoliticalPoint] = {}
    for point in points:
        by_key[(point.time.isoformat(), point.note)] = point
    return sorted(by_key.values(), key=lambda item: item.time)


def _dt(day: str) -> datetime:
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc)


def _parse_date(day: str) -> datetime:
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc)


def _parse_gdelt_date(value: str) -> datetime:
    clean = value.replace("Z", "")
    if len(clean) >= 14 and clean[:14].isdigit():
        return datetime.strptime(clean[:14], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    if len(clean) >= 8 and clean[:8].isdigit():
        return datetime.strptime(clean[:8], "%Y%m%d").replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(clean).replace(tzinfo=timezone.utc)


def _add_months(value: datetime, months: int) -> datetime:
    month = value.month - 1 + months
    year = value.year + month // 12
    month = month % 12 + 1
    day = min(value.day, _days_in_month(year, month))
    return value.replace(year=year, month=month, day=day)


def _days_in_month(year: int, month: int) -> int:
    if month == 12:
        next_month = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        next_month = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    this_month = datetime(year, month, 1, tzinfo=timezone.utc)
    return (next_month - this_month).days
