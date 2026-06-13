"""Live-signal backtest contract (Claude audit 2.1).

Verifies the backtest can run the REAL agents + SignalAggregator (not the
hardcoded _strict_signal), and that the reconstructed snapshot produces the
SAME signal the live engine would on that snapshot — fidelity by construction.
"""
from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dataclasses import replace

from xauusd_system.config import AppConfig
from xauusd_system.core.engine import TradingEngine
from xauusd_system.models import AccountState, Candle, TradingHorizon
from xauusd_system.research.backtest import BacktestConfig, run_backtest
from xauusd_system.research.live_signal_backtest import (
    LiveSignalEvaluator,
    resample_h1,
)


def _gen_candles(n: int, *, start: float = 2000.0, drift: float = 0.4) -> list[Candle]:
    """Deterministic gently-trending M15 series with a little wobble."""
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    candles: list[Candle] = []
    price = start
    for i in range(n):
        price += drift + 1.5 * math.sin(i / 7.0)
        o = price
        c = price + drift
        hi = max(o, c) + 1.0
        lo = min(o, c) - 1.0
        candles.append(
            Candle(
                time=t0 + timedelta(minutes=15 * i),
                open=o,
                high=hi,
                low=lo,
                close=c,
                tick_volume=100 + i % 5,
            )
        )
    return candles


def _evaluator(candles, horizon=TradingHorizon.SHORT) -> LiveSignalEvaluator:
    return LiveSignalEvaluator(
        symbol="GOLD",
        m15_candles=candles,
        fundamentals=[],
        politics=[],
        news_times=[],
        horizon=horizon,
        dynamic_weighting=False,
    )


def test_resample_h1_aggregates_four_m15_into_one_hour() -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc)
    m15 = [
        Candle(time=t0 + timedelta(minutes=15 * i), open=10 + i, high=20 + i, low=5 + i, close=12 + i, tick_volume=10)
        for i in range(4)
    ]
    h1 = resample_h1(m15)
    assert len(h1) == 1
    bar = h1[0]
    assert bar.time == t0
    assert bar.open == m15[0].open
    assert bar.close == m15[-1].close
    assert bar.high == max(c.high for c in m15)
    assert bar.low == min(c.low for c in m15)
    assert bar.tick_volume == 40


def test_snapshot_none_before_warmup_then_valid() -> None:
    candles = _gen_candles(1000)
    ev = _evaluator(candles)
    # Too early: not enough closed H1 history.
    assert ev.build_snapshot(candles, 50) is None
    # Late enough: a full snapshot with the warmup the agents require.
    snap = ev.build_snapshot(candles, 950)
    assert snap is not None
    assert len(snap.candles_h1) >= 210
    assert len(snap.candles_m15) >= 80
    assert snap.tick.time == candles[950].time


def test_no_intrabar_h1_leak() -> None:
    """The last H1 candle must be fully closed relative to the current M15 bar."""
    candles = _gen_candles(1000)
    ev = _evaluator(candles)
    idx = 950
    snap = ev.build_snapshot(candles, idx)
    assert snap is not None
    last_h1 = snap.candles_h1[-1]
    # H1 bucket starts at least one full hour before the current bar time.
    assert last_h1.time + timedelta(hours=1) <= candles[idx].time


def test_evaluate_returns_valid_action() -> None:
    candles = _gen_candles(1000)
    ev = _evaluator(candles)
    action, reason = ev.evaluate(candles, 950)
    assert action in {"BUY", "SELL", "NO_TRADE"}
    assert isinstance(reason, str) and reason


def test_backtest_signal_matches_live_engine_on_same_snapshot(monkeypatch) -> None:
    """Fidelity: the action the backtest evaluator emits equals the action the
    live TradingEngine produces from the SAME reconstructed snapshot."""
    import xauusd_system.core.engine as engine_module

    monkeypatch.setattr(engine_module, "is_forex_open", lambda _t: True)
    candles = _gen_candles(1200)
    horizon = TradingHorizon.SHORT
    ev = _evaluator(candles, horizon)

    # Engine with dynamic weighting OFF to match the evaluator's settings.
    base = AppConfig()
    config = replace(base, risk=replace(base.risk, dynamic_agent_weighting_enabled=False))
    engine = TradingEngine(config)
    account = AccountState(balance=10_000.0, equity=10_000.0)

    checked = 0
    for idx in range(900, 1200, 50):
        snap = ev.build_snapshot(candles, idx)
        if snap is None:
            continue
        bt_action, _ = ev.evaluate(candles, idx)
        engine_result = engine.evaluate_once(
            snap, account, enable_ai=False, trading_horizon=horizon
        )
        assert bt_action == engine_result.signal.action.value
        checked += 1
    assert checked >= 3


def test_run_backtest_live_aggregator_end_to_end(tmp_path: Path) -> None:
    candles = _gen_candles(1100)
    price_csv = tmp_path / "prices.csv"
    with price_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "open", "high", "low", "close", "tick_volume"])
        for c in candles:
            writer.writerow([c.time.isoformat(), c.open, c.high, c.low, c.close, c.tick_volume])

    cfg = BacktestConfig(horizon=TradingHorizon.SHORT, signal_source="live_aggregator")
    report, trades = run_backtest(price_path=price_csv, config=cfg)
    # The real aggregator ran end-to-end without error and produced a report.
    assert report is not None
    assert isinstance(trades, list)
