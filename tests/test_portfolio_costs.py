"""Swap cost R-multiple calc (no MT5)."""
from __future__ import annotations

from datetime import datetime, timezone

from xauusd_system.research.portfolio_costs import count_nights, swap_r

_BUY = "BUY"


def test_count_nights_triple_weekday() -> None:
    n = count_nights(datetime(2026, 1, 6), datetime(2026, 1, 8), roll3=3)
    assert n == 4


def test_count_nights_skips_weekend(tmp_path=None) -> None:
    n = count_nights(datetime(2026, 1, 5), datetime(2026, 1, 12), roll3=3)
    assert n == 7


def test_swap_r_points_mode() -> None:
    e = {"long": -90.0, "short": 10.0, "mode": 1, "point": 0.01, "tick_size": 0.01, "tick_value": 1.0, "roll3": 3}
    r = swap_r(e, _BUY, datetime(2026, 1, 5), datetime(2026, 1, 6), stop_dist=200.0)
    assert abs(r - (-0.0045)) < 1e-9


def test_swap_r_currency_mode() -> None:
    e = {"long": -4.0, "short": 0.0, "mode": 3, "point": 1.0, "tick_size": 1.0, "tick_value": 1.0, "roll3": 5}
    r = swap_r(e, _BUY, datetime(2026, 1, 5), datetime(2026, 1, 6), stop_dist=4000.0)
    assert abs(r - (-0.001)) < 1e-9


def test_swap_zero_when_no_swap() -> None:
    e = {"long": 0.0, "short": 0.0, "mode": 3, "point": 0.001, "tick_size": 0.001, "tick_value": 1.0, "roll3": 5}
    assert swap_r(e, _BUY, datetime(2026, 1, 5), datetime(2026, 1, 20), stop_dist=1.0) == 0.0
