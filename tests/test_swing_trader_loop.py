"""Swing-trader loop — paper forward run + risk sizing (no MT5 in tests)."""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.models import Candle
from xauusd_system.research.swing_ensemble import LIBRARY
from xauusd_system.research.swing_trader import SwingPaperTrader
from xauusd_system.research.swing_trader_loop import (
    FTMO_SAFE_BRICKS,
    build_trader,
    run_swing_once,
)

DAILY_BRICK = next(b for b in LIBRARY if b.name == "daily_swing")


def _uptrend_m15(days: int, *, start_dt: datetime, start: float = 1800.0, step: float = 0.5) -> list[Candle]:
    out = []
    price = start
    for k in range(days * 96):
        price += step + 0.05 * math.sin(k / 40.0)
        o = price
        c = price + step * 0.5
        out.append(Candle(time=start_dt + timedelta(minutes=15 * k), open=o, high=max(o, c) + 1, low=min(o, c) - 1, close=c, tick_volume=10))
    return out


def _write_csv(path: Path, candles: list[Candle]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "open", "high", "low", "close", "tick_volume"])
        for c in candles:
            w.writerow([c.time.isoformat(), c.open, c.high, c.low, c.close, c.tick_volume])


def test_ftmo_safe_bricks_are_daily_and_h4() -> None:
    assert {b.name for b in FTMO_SAFE_BRICKS} == {"daily_swing", "h4_swing"}


def test_paper_cycle_writes_status(tmp_path: Path) -> None:
    csv_path = tmp_path / "p.csv"
    _write_csv(csv_path, _uptrend_m15(75, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc)))
    trader = build_trader(ftmo_safe=True, risk_pct=0.01, balance=50_000.0, state_path=str(tmp_path / "state.json"))
    status_path = tmp_path / "status.json"
    st = run_swing_once(trader, price_path=csv_path, status_path=status_path, execution="paper")
    assert st["execution"] == "paper"
    assert "balance" in st and "open_count" in st
    assert status_path.exists()
    saved = json.loads(status_path.read_text())
    assert saved["status"] == "swing-paper-trader"


def test_risk_sizing_scales_lot_above_micro(tmp_path: Path) -> None:
    m15 = _uptrend_m15(75, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc))
    trader = SwingPaperTrader([DAILY_BRICK], risk_pct=0.01, balance=50_000.0, state_path=tmp_path / "s.json")
    trader.evaluate(m15)
    # A fresh long opened on a $50k account at 1% risk should be sized well above
    # the 0.01 micro lot.
    assert trader.state.open_positions, "expected an open position in the uptrend"
    pos = next(iter(trader.state.open_positions.values()))
    assert pos["lot_size"] > 0.01


def test_state_and_balance_persist(tmp_path: Path) -> None:
    m15 = _uptrend_m15(75, start_dt=datetime(2024, 1, 1, tzinfo=timezone.utc))
    path = tmp_path / "s.json"
    t1 = SwingPaperTrader([DAILY_BRICK], risk_pct=0.01, balance=50_000.0, state_path=path)
    t1.evaluate(m15)
    t2 = SwingPaperTrader([DAILY_BRICK], risk_pct=0.01, balance=50_000.0, state_path=path)
    assert t2.state.balance == t1.state.balance
    assert len(t2.state.open_positions) == len(t1.state.open_positions)
