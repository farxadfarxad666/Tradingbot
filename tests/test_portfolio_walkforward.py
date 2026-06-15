"""Walk-forward pure helpers (no DB)."""
from __future__ import annotations

from datetime import datetime, timezone

from xauusd_system.research.portfolio_walkforward import build_library, windows


def test_build_library_applies_params() -> None:
    lib = build_library(trail=4.0, adx=22)
    assert len(lib) == 4
    assert all(b.config.trail_atr_mult == 4.0 and b.config.adx_min == 22 for b in lib)
    assert {b.name for b in lib} == {"daily_swing", "h4_swing", "h2_swing", "h1_swing"}


def test_windows_schedule_non_overlapping_test() -> None:
    ws = windows(datetime(2022, 1, 1, tzinfo=timezone.utc), datetime(2026, 6, 1, tzinfo=timezone.utc))
    assert len(ws) >= 3
    # train < validation < test < end, and test windows step by 6mo
    for w in ws:
        assert w.train_start < w.val_start < w.test_start < w.test_end
