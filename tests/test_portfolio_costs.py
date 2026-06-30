"""Swap cost R-multiple calc (no MT5)."""
from __future__ import annotations

from datetime import datetime, timezone

from xauusd_system.research.portfolio_costs import count_nights, swap_r

_BUY = "BUY"


def test_count_nights_triple_weekday() -> None:
    # Tue 2026-01-06 -> Thu 2026-01-08 crosses Wed (roll3=3 -> Wednesday): base 2 + 2 triple = 4
    n = count_nights(datetime(2026, 1, 6), datetime(2026, 1, 8), roll3=3)
    assert n == 4


def test_count_nights_skips_weekend(tmp_path=None) -> None:
    # audit M6: Mon 2026-01-05 -> next Mon 2026-01-12 must NOT charge Sat/Sun. Weekday
    # nights Tue,Wed(x3),Thu,Fri,Mon = 1+3+1+1+1 = 7 (the old model gave 9: 7 calendar +2).
    n = count_nights(datetime(2026, 1, 5), datetime(2026, 1, 12), roll3=3)
    assert n == 7


def test_swap_r_points_mode() -> None:
    e = {"long": -90.0, "short": 10.0, "mode": 1, "point": 0.01, "tick_size": 0.01, "tick_value": 1.0, "roll3": 3}
    # Mon->Tue = 1 night, no Wed: swap_r = -90 * 1 * 0.01 / 200 = -0.0045
    r = swap_r(e, _BUY, datetime(2026, 1, 5), datetime(2026, 1, 6), stop_dist=200.0)
    assert abs(r - (-0.0045)) < 1e-9


def test_swap_r_currency_mode() -> None:
    e = {"long": -4.0, "short": 0.0, "mode": 3, "point": 1.0, "tick_size": 1.0, "tick_value": 1.0, "roll3": 5}
    # 1 night, loss_per_lot = 4000/1*1 = 4000 -> swap_r = -4/4000 = -0.001
    r = swap_r(e, _BUY, datetime(2026, 1, 5), datetime(2026, 1, 6), stop_dist=4000.0)
    assert abs(r - (-0.001)) < 1e-9


def test_swap_zero_when_no_swap() -> None:
    e = {"long": 0.0, "short": 0.0, "mode": 3, "point": 0.001, "tick_size": 0.001, "tick_value": 1.0, "roll3": 5}
    assert swap_r(e, _BUY, datetime(2026, 1, 5), datetime(2026, 1, 20), stop_dist=1.0) == 0.0
