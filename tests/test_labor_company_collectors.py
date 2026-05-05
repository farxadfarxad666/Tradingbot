from __future__ import annotations

from datetime import date

from xauusd_system.data.company_risk_collector import CompanyRiskCollector
from xauusd_system.data.fundamental_collector import FundamentalDataCollector, FundamentalPoint


def test_fundamental_collector_applies_bls_jobs_signal(monkeypatch) -> None:
    class FakeBls:
        def latest_labor_snapshot(self):
            return {
                "CES0000000001": 100.0,
                "LNS14000000": -0.1,
                "CES0500000003": 0.05,
            }

    monkeypatch.setattr("xauusd_system.data.fundamental_collector.BlsDataCollector", FakeBls)
    collector = FundamentalDataCollector()
    point = FundamentalPoint(time=date(2026, 1, 1))  # type: ignore[arg-type]

    updated = collector._apply_bls_labor_snapshot([point])

    assert updated[-1].jobs_surprise > 0


def test_company_risk_score_uses_recent_forms(monkeypatch) -> None:
    def fake_recent_forms(cik, cutoff):
        return ["8-K", "10-Q"]

    monkeypatch.setattr(CompanyRiskCollector, "_recent_forms", staticmethod(fake_recent_forms))

    score, notes = CompanyRiskCollector().recent_sp500_risk_score(lookback_days=7)

    assert score > 0
    assert notes


def test_fundamental_collector_preserves_existing_csv_when_sources_empty(tmp_path, monkeypatch) -> None:
    output = tmp_path / "fundamentals.csv"
    output.write_text(
        "time,dxy_trend,us10y_trend,real_yield_trend,fed_bias,inflation_surprise,jobs_surprise\n"
        "2026-01-01T00:00:00+00:00,0,0,0,0,0,0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(FundamentalDataCollector, "_treasury_daily_rate", lambda self, from_date, to_date: {})
    monkeypatch.setattr(FundamentalDataCollector, "_fred_series", lambda self, from_date, to_date: {})

    rows = FundamentalDataCollector().collect(
        from_date="2026-01-01",
        to_date="2026-01-02",
        output=output,
    )

    assert rows == 1
    assert "2026-01-01T00:00:00+00:00" in output.read_text(encoding="utf-8")
