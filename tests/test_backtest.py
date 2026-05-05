from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from xauusd_system.config import AppConfig
from xauusd_system.models import Candle, TradingHorizon
from xauusd_system.research.backtest import (
    BacktestConfig,
    _size_trade,
    run_backtest,
    run_combined_backtest,
    save_backtest_outputs,
)


def _write_prices(path, count: int = 360) -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    price = 2000.0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", "open", "high", "low", "close", "tick_volume"])
        writer.writeheader()
        for index in range(count):
            price += 0.8
            writer.writerow(
                {
                    "time": (start + timedelta(minutes=15 * index)).isoformat(),
                    "open": price - 0.4,
                    "high": price + 1.8,
                    "low": price - 0.8,
                    "close": price,
                    "tick_volume": 100,
                }
            )


def _write_empty_csv(path, fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()


def test_backtest_runs_and_saves_outputs(tmp_path) -> None:
    prices = tmp_path / "prices.csv"
    fundamentals = tmp_path / "fundamentals.csv"
    politics = tmp_path / "political.csv"
    calendar = tmp_path / "calendar.csv"
    report_path = tmp_path / "report.json"
    trades_path = tmp_path / "trades.csv"
    _write_prices(prices)
    _write_empty_csv(
        fundamentals,
        ["time", "dxy_trend", "us10y_trend", "real_yield_trend", "fed_bias", "inflation_surprise", "jobs_surprise"],
    )
    _write_empty_csv(politics, ["time", "regime", "safe_haven_pressure", "note"])
    _write_empty_csv(calendar, ["time", "currency", "impact", "event", "actual", "forecast", "previous", "source"])

    report, trades = run_backtest(
        price_path=prices,
        fundamentals_path=fundamentals,
        political_path=politics,
        calendar_path=calendar,
        config=BacktestConfig(max_trades_per_month=2, cooldown_bars=1),
    )
    save_backtest_outputs(report, trades, report_path=report_path, trades_path=trades_path)

    assert report.trade_count <= 2
    assert report_path.exists()
    assert trades_path.exists()


def test_backtest_config_uses_live_risk_profile() -> None:
    app_config = AppConfig()
    live_short_risk, _ = app_config.risk.for_horizon("SHORT", app_config.symbol)
    live_long_risk, _ = app_config.risk.for_horizon("LONG", app_config.symbol)

    short_cfg = BacktestConfig.for_horizon(TradingHorizon.SHORT)
    long_cfg = BacktestConfig.for_horizon(TradingHorizon.LONG)

    assert short_cfg.risk_per_trade_pct == live_short_risk.risk_per_trade_pct == 4.0
    assert short_cfg.position_risk_budget_pcts == live_short_risk.position_risk_budget_pcts
    assert short_cfg.max_total_open_risk_pct == live_short_risk.max_total_open_risk_pct
    assert short_cfg.max_lot_size == live_short_risk.max_lot_size
    assert short_cfg.max_trades_per_day == live_short_risk.max_trades_per_day
    assert long_cfg.risk_per_trade_pct == live_long_risk.risk_per_trade_pct == 4.0


def test_backtest_sizing_matches_live_slot_budget_and_lot_cap() -> None:
    cfg = BacktestConfig.for_horizon(TradingHorizon.SHORT)

    capped_lot, capped_risk = _size_trade(cfg, 10_000.0, 10.0, open_positions=0)
    uncapped_lot, uncapped_risk = _size_trade(replace(cfg, max_lot_size=100.0), 10_000.0, 10.0, open_positions=0)

    assert capped_lot == cfg.max_lot_size
    assert capped_risk == 50.0
    assert uncapped_lot == 0.4
    assert uncapped_risk == 400.0


def test_backtest_news_blackout_blocks_entries(tmp_path) -> None:
    prices = tmp_path / "prices.csv"
    calendar = tmp_path / "calendar.csv"
    _write_prices(prices)
    with calendar.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["time", "currency", "impact", "event", "actual", "forecast", "previous", "source"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "time": datetime(2026, 1, 3, 2, 0, tzinfo=timezone.utc).isoformat(),
                "currency": "USD",
                "impact": "HIGH",
                "event": "FOMC",
                "actual": "",
                "forecast": "",
                "previous": "",
                "source": "test",
            }
        )

    report, _ = run_backtest(
        price_path=prices,
        calendar_path=calendar,
        config=BacktestConfig(max_trades_per_month=5, news_before_minutes=10_000, news_after_minutes=10_000),
    )

    assert report.blocked_counts["news_blackout"] > 0


def test_combined_backtest_respects_global_monthly_cap(tmp_path) -> None:
    prices = tmp_path / "prices.csv"
    calendar = tmp_path / "calendar.csv"
    _write_prices(prices, count=500)
    _write_empty_csv(calendar, ["time", "currency", "impact", "event", "actual", "forecast", "previous", "source"])

    report, trades = run_combined_backtest(
        price_path=prices,
        calendar_path=calendar,
        global_max_trades_per_day=5,
        global_max_trades_per_month=3,
        enabled_horizons={TradingHorizon.LONG},
    )

    assert report.trade_count <= 3
    assert sum(report.horizon_trade_counts.values()) == len(trades)
    assert set(report.horizon_trade_counts) <= {"LONG"}
