"""Swing ensemble — the 'monster brain' v1: a library of walk-forward-
validated trend bricks run together across timeframes.

Each brick is the same trend-follower (daily_swing) on a different timeframe.
Both the daily and H4 bricks independently pass 5/6 walk-forward windows with
realistic costs; running them together adds frequency and catches swings of
different sizes while staying flat in chop (each brick has its own ADX gate).

This is the foundation the monster grows on: add a new brick to LIBRARY only
after it survives its own walk-forward. The regime gate is implicit today
(trend bricks only fire when ADX confirms a trend); a richer regime selector
slots in here once a non-trend brick (e.g. a validated range strategy) earns
its place.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from xauusd_system.models import Candle
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.daily_swing import (
    DailySwingConfig,
    SwingTrade,
    daily_swing_report,
    latest_entry_signal,
    resample_timeframe,
    run_daily_swing,
)


@dataclass(frozen=True)
class Brick:
    name: str
    timeframe_hours: int
    config: DailySwingConfig


# Validated library — each brick passed its own walk-forward with costs.
# daily/h4: 5/6 positive; h2: 4/6 (added for intensity — the lowest timeframe
# that still survives; M15 and the pullback archetype were mined and FAILED,
# so the library stays breakout-trend-follow only).
LIBRARY: list[Brick] = [
    Brick("daily_swing", 24, DailySwingConfig(breakout_lookback=20, trail_atr_mult=3.0, adx_min=20, both_directions=True)),
    Brick("h4_swing", 4, DailySwingConfig(breakout_lookback=20, trail_atr_mult=3.0, adx_min=22, both_directions=True)),
    Brick("h2_swing", 2, DailySwingConfig(breakout_lookback=20, trail_atr_mult=3.0, adx_min=25, both_directions=True)),
]


def run_ensemble(
    m15_candles: list[Candle],
    bricks: list[Brick] | None = None,
    *,
    from_date: str | None = None,
    to_date: str | None = None,
    seed: int = 42,
) -> list[tuple[str, SwingTrade]]:
    """Run every brick on its own timeframe; return (brick_name, trade) pairs
    sorted by entry time."""
    bricks = bricks if bricks is not None else LIBRARY
    out: list[tuple[str, SwingTrade]] = []
    for brick in bricks:
        tf = resample_timeframe(m15_candles, brick.timeframe_hours)
        for t in run_daily_swing(tf, brick.config, seed=seed, from_date=from_date, to_date=to_date):
            out.append((brick.name, t))
    out.sort(key=lambda bt: bt[1].entry_time)
    return out


def walk_forward_ensemble(
    *,
    price_path: str | Path,
    bricks: list[Brick] | None = None,
    windows: list[tuple[str, str, str]] | None = None,
    initial_balance: float = 10_000.0,
    seed: int = 42,
) -> dict:
    """Combined walk-forward of the ensemble: per-window aggregate report plus
    a per-brick net breakdown, with the spec green-light verdict."""
    bricks = bricks if bricks is not None else LIBRARY
    win = windows or [
        ("2023-04", "2023-04-01", "2023-10-01"), ("2023-10", "2023-10-01", "2024-04-01"),
        ("2024-04", "2024-04-01", "2024-10-01"), ("2024-10", "2024-10-01", "2025-04-01"),
        ("2025-04", "2025-04-01", "2025-10-01"), ("2025-10", "2025-10-01", "2026-04-01"),
    ]
    m15 = load_price_csv(price_path)
    rows: list[dict] = []
    positive = 0
    for name, a, b in win:
        pairs = run_ensemble(m15, bricks, from_date=a, to_date=b, seed=seed)
        trades = [t for _, t in pairs]
        rep = daily_swing_report(trades, initial_balance)
        per_brick = {
            brick.name: round(sum(t.pnl for n, t in pairs if n == brick.name), 2)
            for brick in bricks
        }
        if rep["net_pnl"] > 0:
            positive += 1
            verdict = "pass" if (rep["profit_factor"] == "inf" or float(rep["profit_factor"]) >= 1.1) else "marginal"
        else:
            verdict = "fail"
        rows.append({"window": [a, b], "label": name, "verdict": verdict, "per_brick_net": per_brick, **rep})

    total = len(win)
    if positive >= total and total > 0:
        green = "all_positive_ftmo_simulation"
    elif positive >= 5:
        green = "controlled_live_micro_pilot"
    elif positive >= 3:
        green = "green_light_paper_trading"
    else:
        green = "close_experiment_seek_new_approach"
    return {
        "status": "swing-ensemble-walk-forward-ready",
        "contract_version": "swing-ensemble.v1",
        "bricks": [{"name": br.name, "timeframe_hours": br.timeframe_hours} for br in bricks],
        "windows": rows,
        "aggregate": {
            "positive_windows": positive,
            "total_windows": total,
            "total_net_pnl": round(sum(float(r["net_pnl"]) for r in rows), 2),
            "total_trades": sum(int(r["trades"]) for r in rows),
            "green_light": green,
        },
    }


def current_signals(m15_candles: list[Candle], bricks: list[Brick] | None = None) -> list[dict]:
    """Live use: which bricks have a fresh entry on their latest closed bar.

    Returns one entry per triggering brick: {brick, timeframe_hours, ...signal}.
    The live layer decides position/risk; this is the ensemble's current view.
    """
    bricks = bricks if bricks is not None else LIBRARY
    signals: list[dict] = []
    for brick in bricks:
        tf = resample_timeframe(m15_candles, brick.timeframe_hours)
        sig = latest_entry_signal(tf, brick.config)
        if sig is not None:
            signals.append({"brick": brick.name, "timeframe_hours": brick.timeframe_hours, **sig})
    return signals


def save_ensemble_report(summary: dict, path: str | Path = "artifacts/swing_ensemble_walkforward.json") -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
