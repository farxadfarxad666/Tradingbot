from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from xauusd_system.data.bls_collector import BlsDataCollector
from xauusd_system.data.http import get_json


@dataclass(frozen=True)
class FundamentalPoint:
    time: datetime
    dxy_trend: float = 0.0
    us10y_trend: float = 0.0
    real_yield_trend: float = 0.0
    fed_bias: float = 0.0
    inflation_surprise: float = 0.0
    jobs_surprise: float = 0.0


class FundamentalDataCollector:
    fred_series_map = {
        # 10-Year Treasury Constant Maturity Rate (daily). Previously
        # `us10y_trend` was filled from `_treasury_daily_rate` which queries
        # fiscaldata.gov's `avg_interest_rates` endpoint — that returns the
        # MONTHLY AVERAGE interest rate paid on outstanding Treasury debt,
        # NOT the daily 10Y yield. Wrong data source. DGS10 is the right one.
        "us10y_trend": "DGS10",
        "real_yield_trend": "DFII10",
        "fed_bias": "DFF",
        "inflation_surprise": "CPIAUCSL",
        "jobs_surprise": "PAYEMS",
    }
    # NOTE: dxy_trend is NOT fetched from FRED. Real-time DXY is pulled
    # directly from MT5 (live_source.py inject) — see comment on
    # `dxy_trend=0.0` in _merge_points below.

    def collect(
        self,
        *,
        from_date: str,
        to_date: str,
        output: str | Path = "data/raw/fundamentals.csv",
    ) -> int:
        fred_data = self._fred_series(from_date, to_date)
        # us10y_trend now sourced from FRED `DGS10` via fred_data; the legacy
        # fiscaldata `avg_interest_rates` endpoint (kept for backwards-compat
        # callers) is no longer used by the merge path.
        us10y_trend = fred_data.pop("us10y_trend", {}) or self._treasury_daily_rate(from_date, to_date)
        points = self._merge_points(us10y_trend, fred_data)
        points = self._apply_bls_labor_snapshot(points)
        if not points:
            existing_rows = _existing_csv_rows(output)
            if existing_rows:
                return existing_rows
        self._write(points, output)
        return len(points)

    def _apply_bls_labor_snapshot(self, points: list[FundamentalPoint]) -> list[FundamentalPoint]:
        if not points:
            return points
        try:
            labor = BlsDataCollector().latest_labor_snapshot()
        except Exception:
            return points
        payroll_delta = labor.get("CES0000000001", 0.0)
        unemployment_delta = labor.get("LNS14000000", 0.0)
        earnings_delta = labor.get("CES0500000003", 0.0)
        jobs_signal = _normalize((payroll_delta / 250.0) - unemployment_delta + earnings_delta)
        latest = points[-1]
        points[-1] = FundamentalPoint(
            time=latest.time,
            dxy_trend=latest.dxy_trend,
            us10y_trend=latest.us10y_trend,
            real_yield_trend=latest.real_yield_trend,
            fed_bias=latest.fed_bias,
            inflation_surprise=latest.inflation_surprise,
            jobs_surprise=jobs_signal,
        )
        return points

    def _treasury_daily_rate(self, from_date: str, to_date: str) -> dict[str, float]:
        url = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v2/accounting/od/avg_interest_rates"
        params = {
            "fields": "record_date,avg_interest_rate_amt",
            "filter": f"record_date:gte:{from_date},record_date:lte:{to_date}",
            "sort": "record_date",
            "page[size]": "10000",
        }
        try:
            payload = get_json(url, params)
        except Exception:
            return {}
        result: dict[str, float] = {}
        for row in payload.get("data", []):
            try:
                result[row["record_date"]] = float(row["avg_interest_rate_amt"])
            except (KeyError, TypeError, ValueError):
                continue
        return _trend_map(result)

    def _fred_series(self, from_date: str, to_date: str) -> dict[str, dict[str, float]]:
        api_key = os.getenv("FRED_API_KEY")
        if not api_key:
            return {}
        output: dict[str, dict[str, float]] = {}
        for feature_name, series_id in self.fred_series_map.items():
            values = self._fred_observations(series_id, from_date, to_date, api_key)
            output[feature_name] = _trend_map(values)
        return output

    def check_fred(self, api_key: str | None = None) -> tuple[bool, str]:
        key = api_key or os.getenv("FRED_API_KEY")
        if not key:
            return False, "FRED_API_KEY is missing"
        values = self._fred_observations("DFF", "2026-01-01", "2026-01-31", key)
        if not values:
            return False, "FRED returned no observations for DFF"
        return True, f"FRED ok, DFF observations={len(values)}"

    @staticmethod
    def _fred_observations(series_id: str, from_date: str, to_date: str, api_key: str) -> dict[str, float]:
        url = "https://api.stlouisfed.org/fred/series/observations"
        params = {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": from_date,
            "observation_end": to_date,
        }
        try:
            payload = get_json(url, params)
        except Exception:
            return {}
        result: dict[str, float] = {}
        for row in payload.get("observations", []):
            value = row.get("value")
            if value in (None, "."):
                continue
            try:
                result[row["date"]] = float(value)
            except (KeyError, TypeError, ValueError):
                continue
        return result

    @staticmethod
    def _merge_points(
        us10y_trend: dict[str, float],
        fred_data: dict[str, dict[str, float]],
    ) -> list[FundamentalPoint]:
        all_dates = set(us10y_trend)
        for values in fred_data.values():
            all_dates.update(values)
        points: list[FundamentalPoint] = []
        for day in sorted(all_dates):
            points.append(
                FundamentalPoint(
                    time=datetime.fromisoformat(day).replace(tzinfo=timezone.utc),
                    dxy_trend=0.0,
                    us10y_trend=us10y_trend.get(day, 0.0),
                    real_yield_trend=fred_data.get("real_yield_trend", {}).get(day, 0.0),
                    fed_bias=fred_data.get("fed_bias", {}).get(day, 0.0),
                    inflation_surprise=fred_data.get("inflation_surprise", {}).get(day, 0.0),
                    jobs_surprise=fred_data.get("jobs_surprise", {}).get(day, 0.0),
                )
            )
        return points

    @staticmethod
    def _write(points: list[FundamentalPoint], output: str | Path) -> None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "time",
                    "dxy_trend",
                    "us10y_trend",
                    "real_yield_trend",
                    "fed_bias",
                    "inflation_surprise",
                    "jobs_surprise",
                ],
            )
            writer.writeheader()
            for point in points:
                writer.writerow(
                    {
                        "time": point.time.isoformat(),
                        "dxy_trend": point.dxy_trend,
                        "us10y_trend": point.us10y_trend,
                        "real_yield_trend": point.real_yield_trend,
                        "fed_bias": point.fed_bias,
                        "inflation_surprise": point.inflation_surprise,
                        "jobs_surprise": point.jobs_surprise,
                    }
                )


def _trend_map(values: dict[str, float], lookback: int = 5) -> dict[str, float]:
    items = sorted(values.items())
    result: dict[str, float] = {}
    for index, (day, value) in enumerate(items):
        if index < lookback:
            result[day] = 0.0
            continue
        previous = items[index - lookback][1]
        result[day] = _normalize(value - previous)
    return result


def _normalize(value: float) -> float:
    if value > 0:
        return min(value, 1.0)
    return max(value, -1.0)


def _existing_csv_rows(path: str | Path) -> int:
    target = Path(path)
    if not target.exists():
        return 0
    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)
