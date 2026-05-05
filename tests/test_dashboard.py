from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

from xauusd_system.config import AppConfig
from xauusd_system.dashboard import _price_data_coverage, _risk_dashboard
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.models import AccountState, Tick


def test_risk_dashboard_exposes_budget_positions_and_observed_spread() -> None:
    snapshot = replace(
        MockMarketData().snapshot(),
        tick=Tick(time=datetime(2026, 4, 29, 13, 0, tzinfo=timezone.utc), bid=4500.00, ask=4500.49),
    )
    account = AccountState(
        balance=1_000.0,
        equity=1_000.0,
        open_risk_amount=80.0,
        open_lot_size=0.1,
        open_positions=2,
        is_demo=True,
    )

    risk = _risk_dashboard(
        snapshot=snapshot,
        positions=[],
        decision_explanations=[
            {
                "id": 7,
                "action": "SELL",
                "risk_allowed": False,
                "risk_reason": "portfolio risk budget reached: open_risk=80.00 limit=100.00",
            }
        ],
        config=AppConfig(),
        account=account,
    )

    assert risk["balance"] == 1_000.0
    assert risk["equity"] == 1_000.0
    assert risk["open_risk"] == 80.0
    assert risk["risk_budget"] == 350.0
    assert risk["available_risk"] == 270.0
    assert risk["position_risk_budget_pcts"] == [4.0] * 10
    assert risk["next_position_risk_budget_pct"] == 4.0
    assert risk["micro_balance_mode"] is False
    assert risk["require_demo_account"] is True
    assert risk["require_protected_positions"] is True
    assert risk["block_high_impact_news"] is True
    assert risk["block_high_political_risk"] is True
    assert risk["atr_stop_multiplier"] == 1.5
    assert risk["take_profit_r_multiple"] == 1.8
    assert risk["max_lot_size"] == 0.05
    assert risk["open_positions"] == 2
    assert risk["max_positions"] == 10
    assert risk["open_lot_size"] == 0.1
    assert risk["max_total_open_lot_size"] == 0.5
    assert risk["available_lot_size"] == 0.4
    assert risk["spread_status"] == "observed_only"
    assert {item["horizon"]: item["ok"] for item in risk["spread_by_horizon"]} == {
        "SHORT": True,
        "LONG": True,
    }
    assert {item["horizon"]: item["enforced"] for item in risk["spread_by_horizon"]} == {
        "SHORT": False,
        "LONG": False,
    }
    assert {item["horizon"]: item["would_have_blocked"] for item in risk["spread_by_horizon"]} == {
        "SHORT": True,
        "LONG": True,
    }
    assert {item["horizon"]: item["max_spread_points"] for item in risk["spread_by_horizon"]} == {
        "SHORT": 30.0,
        "LONG": 40.0,
    }
    assert "portfolio risk budget reached" in risk["block_reason"]


def test_price_data_coverage_reports_backtest_date_range(tmp_path) -> None:
    prices = tmp_path / "prices.csv"
    prices.write_text(
        "time,open,high,low,close,tick_volume\n"
        "2026-01-01T00:00:00+00:00,1,2,1,2,100\n"
        "2026-01-01T00:15:00+00:00,2,3,2,3,101\n",
        encoding="utf-8",
    )

    coverage = _price_data_coverage(prices)

    assert coverage["price_rows"] == 2
    assert coverage["price_start"] == "2026-01-01T00:00:00+00:00"
    assert coverage["price_end"] == "2026-01-01T00:15:00+00:00"
    assert coverage["timeframe"] == "M15"
