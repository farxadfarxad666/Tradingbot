"""Swing ensemble — the monster brain v1 (library of validated bricks)."""
from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.models import Candle
from xauusd_system.research.swing_ensemble import (
    LIBRARY,
    current_signals,
    run_ensemble,
    walk_forward_ensemble,
)


def _uptrend_m15(days: int, *, start_dt: datetime, start: float = 1800.0) -> list[Candle]:
    out = []
    price = start
    n = days * 96
    for k in range(n):
        price += 0.12 + 0.05 * math.sin(k / 50.0)
        o = price
        c = price + 0.06
        out.append(Candle(time=start_dt + timedelta(minutes=15 * k), open=o, high=c + 0.5, low=o - 0.5, close=c, tick_volume=10))
    return out


def test_library_has_validated_bricks() -> None:
    names = {b.name for b in LIBRARY}
    assert names == {"daily_swing", "h4_swing", "h2_swing"}
    assert {b.timeframe_hours for b in LIBRARY} == {24, 4, 2}


def test_run_ensemble_combines_and_sorts() -> None:
    m15 = _uptrend_m15(75, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc))
    pairs = run_ensemble(m15)
    assert pairs, "a sustained uptrend should trigger bricks"
    names = {name for name, _ in pairs}
    assert names <= {"daily_swing", "h4_swing", "h2_swing"}
    times = [t.entry_time for _, t in pairs]
    assert times == sorted(times)


def test_current_signals_returns_brick_views() -> None:
    m15 = _uptrend_m15(75, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc))
    sigs = current_signals(m15)
    # In a clean uptrend at least one timeframe should read a fresh entry; each
    # entry is well-formed.
    for s in sigs:
        assert s["brick"] in {"daily_swing", "h4_swing", "h2_swing"}
        assert s["direction"] in {"BUY", "SELL"}
        assert "stop_loss" in s


def test_walk_forward_ensemble_structure(tmp_path: Path) -> None:
    m15 = _uptrend_m15(180, start_dt=datetime(2023, 1, 1, tzinfo=timezone.utc))
    csv_path = tmp_path / "p.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "open", "high", "low", "close", "tick_volume"])
        for c in m15:
            w.writerow([c.time.isoformat(), c.open, c.high, c.low, c.close, c.tick_volume])
    summary = walk_forward_ensemble(
        price_path=csv_path, windows=[("w1", "2023-03-01", "2023-06-01")]
    )
    assert summary["status"] == "swing-ensemble-walk-forward-ready"
    assert len(summary["windows"]) == 1
    assert "per_brick_net" in summary["windows"][0]
    agg = summary["aggregate"]
    assert agg["green_light"] in {
        "all_positive_ftmo_simulation", "controlled_live_micro_pilot",
        "green_light_paper_trading", "close_experiment_seek_new_approach",
    }
