from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

from xauusd_system.config import AppConfig
from xauusd_system.dashboard import _entry_conditions, _price_data_coverage, _risk_dashboard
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

    config = AppConfig(
        risk=replace(
            AppConfig().risk,
            live_min_signal_score=70.0,
            max_single_loss_usd=1500.0,
            max_losing_positions_per_day=2,
            require_profit_lab_promotion=True,
            profit_lab_max_age_hours=168,
        )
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
        config=config,
        account=account,
    )

    assert risk["balance"] == 1_000.0
    assert risk["equity"] == 1_000.0
    assert risk["open_risk"] == 80.0
    assert risk["risk_budget"] == 100.0
    assert risk["available_risk"] == 20.0
    assert risk["position_risk_budget_pcts"] == [2.0, 2.0, 1.5, 1.0, 1.0]
    assert risk["next_position_risk_budget_pct"] == 1.5
    assert risk["live_min_signal_score"] == 70.0
    assert risk["max_single_loss_usd"] == 1500.0
    assert risk["max_losing_positions_per_day"] == 2
    assert risk["require_profit_lab_promotion"] is True
    assert risk["profit_lab_max_age_hours"] == 168
    assert risk["micro_balance_mode"] is False
    assert risk["require_demo_account"] is False
    assert risk["require_protected_positions"] is True
    assert risk["block_high_impact_news"] is True
    assert risk["block_high_political_risk"] is True
    assert risk["atr_stop_multiplier"] == 1.5
    assert risk["take_profit_r_multiple"] == 1.8
    assert risk["max_lot_size"] == 0.02
    assert risk["open_positions"] == 2
    assert risk["max_positions"] == 5
    assert risk["open_lot_size"] == 0.1
    assert risk["max_total_open_lot_size"] == 0.05
    assert risk["available_lot_size"] == 0.0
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


def test_entry_conditions_expose_waiting_levels_and_status() -> None:
    snapshot = replace(
        MockMarketData().snapshot(),
        tick=Tick(time=datetime(2026, 5, 11, 12, 0, tzinfo=timezone.utc), bid=4670.0, ask=4670.5),
    )
    latest = {
        "id": 9,
        "action": "NO_TRADE",
        "score": -30.0,
        "risk_reason": "no trade signal: score=-30.0",
        "forecast": {"direction": "SELL", "threshold": 70.0},
        "horizon": {"horizon": "SHORT"},
        "agent_votes": [
            {
                "agent": "technical",
                "bias": "NEUTRAL",
                "confidence": 25,
                "reason": "mixed",
                "metadata": {
                    "support_m15": 4649.16,
                    "resistance_m15": 4680.28,
                    "previous_24_support_m15": 4647.99,
                    "previous_24_resistance_m15": 4680.28,
                    "ema50_h1": 4690.81,
                    "ema200_h1": 4662.46,
                    "rsi_m15": 50.0,
                    "atr_m15": 6.98,
                    "adx_h1": 62.0,
                },
            },
            {"agent": "gold_regime", "bias": "NEUTRAL", "confidence": 0, "reason": "mixed", "metadata": {}},
            {"agent": "model_ranked_indicator", "bias": "NEUTRAL", "confidence": 0, "reason": "none", "metadata": {}},
            {
                "agent": "rectangle_breakout",
                "bias": "NEUTRAL",
                "confidence": 0,
                "reason": "wide",
                "metadata": {
                    "compact": False,
                    "rectangle_high": 4680.28,
                    "rectangle_low": 4647.99,
                    "rectangle_width": 32.29,
                    "max_width": 20.95,
                },
            },
            {"agent": "fundamental", "bias": "SELL", "confidence": 35, "reason": "macro sell", "metadata": {}},
            {"agent": "political", "bias": "NEUTRAL", "confidence": 0, "reason": "normal", "metadata": {}},
        ],
    }

    entry = _entry_conditions(
        snapshot=snapshot,
        latest_explanation=latest,
        risk_dashboard={"available_risk": 100.0, "available_positions": 1, "available_lot_size": 0.02},
        config=AppConfig(),
    )

    assert entry["latest_action"] == "NO_TRADE"
    assert entry["levels"]["support_m15"] == 4649.16
    assert entry["levels"]["resistance_m15"] == 4680.28
    assert entry["setups"][0]["name"] == "BUY breakout"
    assert entry["setups"][0]["remaining_points"] > 0
    assert any(item["name"] == "score_threshold" and not item["passed"] for item in entry["conditions"])
    assert any(item["name"] == "risk_capacity" and item["passed"] for item in entry["conditions"])
