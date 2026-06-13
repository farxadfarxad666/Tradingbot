"""Historical crisis stress test (Claude audit 3.2)."""
from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.models import TradingHorizon
from xauusd_system.research.stress_test import (
    CRISIS_WINDOWS,
    run_stress_test,
    save_stress_test_report,
)


def _write_candles(path: Path, n: int, start: datetime) -> None:
    price = 2000.0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "open", "high", "low", "close", "tick_volume"])
        for i in range(n):
            price += 0.3 + 1.3 * math.sin(i / 8.0)
            o, c = price, price + 0.3
            writer.writerow([(start + timedelta(minutes=15 * i)).isoformat(), o, max(o, c) + 1, min(o, c) - 1, c, 100])


def test_crisis_windows_defined() -> None:
    ids = {w[0] for w in CRISIS_WINDOWS}
    assert "covid_flash_2020_03" in ids
    assert "yen_carry_unwind_2024_08" in ids
    assert len(CRISIS_WINDOWS) == 5


def test_out_of_range_windows_are_skipped(tmp_path: Path) -> None:
    price_csv = tmp_path / "p.csv"
    # Data from 2024-06 with warmup runway before the Aug yen-unwind window;
    # every other default crisis window is out of range.
    _write_candles(price_csv, 8000, datetime(2024, 6, 1, tzinfo=timezone.utc))
    summary = run_stress_test(
        price_path=price_csv, horizon=TradingHorizon.SHORT, signal_source="strict"
    )
    assert summary["status"] == "stress-test-ready"
    by_id = {c["crisis_id"]: c for c in summary["crises"]}
    assert by_id["covid_flash_2020_03"]["verdict"] == "skipped"
    # The yen window overlaps the data (with warmup) and should be evaluated.
    assert by_id["yen_carry_unwind_2024_08"]["verdict"] in {"pass", "fail"}


def test_custom_window_evaluates_and_reports_metrics(tmp_path: Path) -> None:
    price_csv = tmp_path / "p.csv"
    _write_candles(price_csv, 6000, datetime(2024, 1, 1, tzinfo=timezone.utc))
    summary = run_stress_test(
        price_path=price_csv,
        horizon=TradingHorizon.SHORT,
        signal_source="strict",
        windows=[("synthetic_q1_2024", "2024-01-01", "2024-02-15", "synthetic test window")],
    )
    assert summary["windows_evaluated"] == 1
    crisis = summary["crises"][0]
    assert crisis["crisis_id"] == "synthetic_q1_2024"
    assert "max_drawdown_pct" in crisis
    assert "spread_stats" in crisis
    assert crisis["verdict"] in {"pass", "fail"}
    assert summary["overall_verdict"] in {"pass", "fail"}


def test_save_stress_report(tmp_path: Path) -> None:
    out = tmp_path / "s.json"
    save_stress_test_report({"status": "stress-test-ready", "crises": []}, out)
    assert out.exists()
