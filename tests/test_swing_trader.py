"""Swing paper trader — forward-validation engine (no MT5)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.models import Candle
from xauusd_system.research.swing_ensemble import LIBRARY
from xauusd_system.research.swing_trader import SwingPaperTrader

DAILY_BRICK = next(b for b in LIBRARY if b.name == "daily_swing")


def _m15(days: int, *, start_dt: datetime, start: float = 1800.0, step: float = 0.5, sign: int = 1) -> list[Candle]:
    out = []
    price = start
    for k in range(days * 96):
        price += sign * step
        o = price
        c = price + sign * step * 0.5
        hi = max(o, c) + 1.0
        lo = min(o, c) - 1.0
        out.append(Candle(time=start_dt + timedelta(minutes=15 * k), open=o, high=hi, low=lo, close=c, tick_volume=10))
    return out


def test_opens_on_fresh_entry(tmp_path: Path) -> None:
    m15 = _m15(75, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc))
    tr = SwingPaperTrader(bricks=[DAILY_BRICK], state_path=tmp_path / "s.json")
    st = tr.evaluate(m15)
    assert st["open_count"] >= 1
    assert st["open_positions"][0]["direction"] == "BUY"


def test_manages_and_closes_on_reversal(tmp_path: Path) -> None:
    up = _m15(75, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc))
    tr = SwingPaperTrader(bricks=[DAILY_BRICK], state_path=tmp_path / "s.json")
    tr.evaluate(up)  # opens long
    last = up[-1].time
    down = _m15(20, start_dt=last + timedelta(minutes=15), start=up[-1].close, step=4.0, sign=-1)
    st = tr.evaluate(up + down)  # sharp reversal -> trailing stop hit
    assert st["closed_count"] >= 1
    assert st["closed_count"] + st["open_count"] >= 1
    assert isinstance(st["realised_pnl"], float)


def test_state_persists_across_instances(tmp_path: Path) -> None:
    m15 = _m15(75, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc))
    path = tmp_path / "s.json"
    tr = SwingPaperTrader(bricks=[DAILY_BRICK], state_path=path)
    tr.evaluate(m15)
    open_count = len(tr.state.open_positions)
    assert path.exists()
    # A fresh instance resumes from disk.
    tr2 = SwingPaperTrader(bricks=[DAILY_BRICK], state_path=path)
    assert len(tr2.state.open_positions) == open_count
