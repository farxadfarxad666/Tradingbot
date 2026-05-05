from __future__ import annotations

import csv
import os
from pathlib import Path

from xauusd_system.data.http import get_json


class ExternalEconomicCalendarCollector:
    def collect(
        self,
        *,
        from_date: str,
        to_date: str,
        output: str | Path = "data/raw/economic_calendar.csv",
    ) -> int:
        rows = []
        rows.extend(self._trading_economics(from_date, to_date))
        rows.extend(self._fmp(from_date, to_date))
        rows = _dedupe(rows)
        if rows:
            self._write(rows, output)
        return len(rows)

    @staticmethod
    def _trading_economics(from_date: str, to_date: str) -> list[dict[str, str]]:
        key = os.getenv("TRADING_ECONOMICS_KEY")
        if not key:
            return []
        url = f"https://api.tradingeconomics.com/calendar/country/united%20states/{from_date}/{to_date}"
        try:
            payload = get_json(url, {"c": key}, timeout=45)
        except Exception:
            return []
        rows = []
        for item in payload if isinstance(payload, list) else []:
            event = str(item.get("Event") or item.get("event") or "")
            importance = str(item.get("Importance") or item.get("importance") or "").upper()
            rows.append(
                {
                    "time": str(item.get("Date") or item.get("date") or ""),
                    "currency": "USD",
                    "impact": _impact_from_importance(importance),
                    "event": event,
                    "actual": str(item.get("Actual") or item.get("actual") or ""),
                    "forecast": str(item.get("Forecast") or item.get("forecast") or ""),
                    "previous": str(item.get("Previous") or item.get("previous") or ""),
                    "source": "Trading Economics",
                }
            )
        return [row for row in rows if row["time"] and row["event"]]

    @staticmethod
    def _fmp(from_date: str, to_date: str) -> list[dict[str, str]]:
        key = os.getenv("FMP_API_KEY")
        if not key:
            return []
        url = "https://financialmodelingprep.com/stable/economic-calendar"
        try:
            payload = get_json(url, {"from": from_date, "to": to_date, "apikey": key}, timeout=45)
        except Exception:
            return []
        rows = []
        for item in payload if isinstance(payload, list) else []:
            country = str(item.get("country") or item.get("Country") or "")
            if country and country.upper() not in {"US", "USA", "UNITED STATES"}:
                continue
            rows.append(
                {
                    "time": str(item.get("date") or item.get("Date") or ""),
                    "currency": "USD",
                    "impact": _impact_from_importance(str(item.get("impact") or item.get("Impact") or "")),
                    "event": str(item.get("event") or item.get("Event") or ""),
                    "actual": str(item.get("actual") or item.get("Actual") or ""),
                    "forecast": str(item.get("estimate") or item.get("Forecast") or item.get("forecast") or ""),
                    "previous": str(item.get("previous") or item.get("Previous") or ""),
                    "source": "Financial Modeling Prep",
                }
            )
        return [row for row in rows if row["time"] and row["event"]]

    @staticmethod
    def _write(rows: list[dict[str, str]], output: str | Path) -> None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["time", "currency", "impact", "event", "actual", "forecast", "previous", "source"],
            )
            writer.writeheader()
            writer.writerows(rows)


def _dedupe(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_key = {(row["time"], row["event"], row["source"]): row for row in rows}
    return sorted(by_key.values(), key=lambda item: item["time"])


def _impact_from_importance(value: str) -> str:
    normalized = value.upper()
    if normalized in {"3", "HIGH", "HIGH IMPACT"}:
        return "HIGH"
    if normalized in {"2", "MEDIUM", "MODERATE"}:
        return "MEDIUM"
    if normalized in {"1", "LOW"}:
        return "LOW"
    return "MEDIUM"

