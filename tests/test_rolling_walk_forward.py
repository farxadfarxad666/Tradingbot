"""Rolling walk-forward (Claude audit 3.1).

Replaces the fixed 3-way split with N rolling out-of-sample windows and the
spec's green-light verdict. The live aggregator is parameter-free, so every
window is pure OOS — no grid search, no overfit surface.
"""
from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.models import Candle, TradingHorizon
from xauusd_system.research.backtest import (
    _shift_month,
    run_rolling_walk_forward,
    save_rolling_walk_forward_report,
)


def _write_candles(path: Path, n: int, *, start_dt: datetime) -> None:
    price = 2000.0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "open", "high", "low", "close", "tick_volume"])
        for i in range(n):
            price += 0.3 + 1.2 * math.sin(i / 9.0)
            o, c = price, price + 0.3
            writer.writerow(
                [
                    (start_dt + timedelta(minutes=15 * i)).isoformat(),
                    o,
                    max(o, c) + 1.0,
                    min(o, c) - 1.0,
                    c,
                    100,
                ]
            )


def test_shift_month_arithmetic() -> None:
    assert _shift_month("2024-01-01", 6) == "2024-07-01"
    assert _shift_month("2024-10-01", 6) == "2025-04-01"
    assert _shift_month("2024-01-31", 1) == "2024-02-28"  # day clamped


def test_rolling_walk_forward_schedule_and_aggregate(tmp_path: Path) -> None:
    price_csv = tmp_path / "prices.csv"
    # ~3 months of M15 from 2024-01-01.
    _write_candles(price_csv, 8640, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc))

    summary = run_rolling_walk_forward(
        price_path=price_csv,
        horizon=TradingHorizon.SHORT,
        anchor_test_start="2024-01-01",
        n_windows=2,
        test_months=1,
        step_months=1,
        signal_source="strict",  # fast path; schedule/aggregate logic is identical
    )

    assert summary["status"] == "rolling-walk-forward-ready"
    windows = summary["windows"]
    assert len(windows) == 2
    # Rolling schedule: window 2 starts one month after window 1.
    assert windows[0]["test"] == ["2024-01-01", "2024-02-01"]
    assert windows[1]["test"] == ["2024-02-01", "2024-03-01"]
    for w in windows:
        assert w["verdict"] in {"pass", "marginal", "fail"}
    agg = summary["aggregate"]
    assert agg["total_windows"] == 2
    assert 0 <= agg["positive_windows"] <= 2
    assert agg["green_light"] in {
        "all_positive_ftmo_simulation",
        "controlled_live_micro_pilot",
        "green_light_paper_trading",
        "close_experiment_seek_new_approach",
    }


def test_rolling_walk_forward_marks_parameter_free_for_live_aggregator(tmp_path: Path) -> None:
    price_csv = tmp_path / "prices.csv"
    _write_candles(price_csv, 200, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc))
    summary = run_rolling_walk_forward(
        price_path=price_csv,
        anchor_test_start="2024-01-01",
        n_windows=1,
        test_months=1,
        signal_source="live_aggregator",
    )
    assert summary["parameter_free"] is True
    assert summary["aggregate"]["param_stability_score"] is None


def test_save_rolling_report(tmp_path: Path) -> None:
    summary = {"status": "rolling-walk-forward-ready", "windows": [], "aggregate": {}}
    out = tmp_path / "wf.json"
    save_rolling_walk_forward_report(summary, out)
    assert out.exists()
    import json

    assert json.loads(out.read_text())["status"] == "rolling-walk-forward-ready"
