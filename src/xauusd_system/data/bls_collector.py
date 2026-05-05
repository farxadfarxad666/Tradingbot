from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class BlsSeries:
    id: str
    name: str


LABOR_SERIES = [
    BlsSeries("LNS14000000", "Unemployment Rate"),
    BlsSeries("CES0000000001", "All Employees Total Nonfarm"),
    BlsSeries("CES0500000003", "Average Hourly Earnings"),
    BlsSeries("LNS11300000", "Labor Force Participation Rate"),
]


class BlsDataCollector:
    def latest_labor_snapshot(self, start_year: int = 2021, end_year: int = 2026) -> dict[str, float]:
        payload = {
            "seriesid": [item.id for item in LABOR_SERIES],
            "startyear": str(start_year),
            "endyear": str(end_year),
        }
        request = Request(
            "https://api.bls.gov/publicAPI/v2/timeseries/data/",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "xauusd-trading-system/0.1"},
        )
        with urlopen(request, timeout=45) as response:
            data = json.loads(response.read().decode("utf-8"))
        result: dict[str, float] = {}
        for series in data.get("Results", {}).get("series", []):
            series_id = series.get("seriesID")
            points = series.get("data", [])
            if len(points) < 2:
                continue
            latest = _value(points[0])
            previous = _value(points[1])
            result[series_id] = latest - previous
        return result


def _value(row: dict) -> float:
    try:
        return float(row.get("value"))
    except (TypeError, ValueError):
        return 0.0

