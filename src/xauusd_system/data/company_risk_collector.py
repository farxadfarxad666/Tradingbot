from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from xauusd_system.data.http import get_json


@dataclass(frozen=True)
class CompanyWatchItem:
    ticker: str
    cik: str
    weight_proxy: float


SP500_WATCHLIST = [
    CompanyWatchItem("AAPL", "0000320193", 1.0),
    CompanyWatchItem("MSFT", "0000789019", 1.0),
    CompanyWatchItem("NVDA", "0001045810", 1.0),
    CompanyWatchItem("AMZN", "0001018724", 0.8),
    CompanyWatchItem("GOOGL", "0001652044", 0.8),
    CompanyWatchItem("META", "0001326801", 0.7),
    CompanyWatchItem("TSLA", "0001318605", 0.6),
    CompanyWatchItem("BRK.B", "0001067983", 0.6),
    CompanyWatchItem("JPM", "0000019617", 0.5),
    CompanyWatchItem("LLY", "0000059478", 0.5),
]


RISK_FORMS = {"8-K", "10-Q", "10-K"}


class CompanyRiskCollector:
    def recent_sp500_risk_score(self, lookback_days: int = 7) -> tuple[float, list[str]]:
        cutoff = date.today() - timedelta(days=lookback_days)
        score = 0.0
        notes: list[str] = []
        for item in SP500_WATCHLIST:
            recent_forms = self._recent_forms(item.cik, cutoff)
            if not recent_forms:
                continue
            form_score = sum(1.0 for form in recent_forms if form in RISK_FORMS) * item.weight_proxy
            score += form_score
            notes.append(f"{item.ticker}:{','.join(recent_forms[:5])}")
        normalized = min(score / 10.0, 1.0)
        return normalized, notes

    @staticmethod
    def _recent_forms(cik: str, cutoff: date) -> list[str]:
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        payload = get_json(url, timeout=30)
        recent = payload.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        result: list[str] = []
        for form, filing_date in zip(forms, dates):
            try:
                day = date.fromisoformat(filing_date)
            except ValueError:
                continue
            if day < cutoff:
                break
            result.append(form)
        return result

