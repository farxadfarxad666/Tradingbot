"""Monte Carlo slippage wrapper (Claude audit 3.4).

Runs the backtest once (signal is deterministic) then resamples each trade's
slippage from the cost model to show how fragile the net result is to
slippage luck.
"""
from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dataclasses import replace

from xauusd_system.models import TradingHorizon
from xauusd_system.research.backtest import BacktestConfig, run_monte_carlo_slippage


def _write_candles(path: Path, n: int) -> None:
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    price = 2000.0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "open", "high", "low", "close", "tick_volume"])
        for i in range(n):
            price += 0.3 + 1.3 * math.sin(i / 8.0)
            o, c = price, price + 0.3
            writer.writerow([(t0 + timedelta(minutes=15 * i)).isoformat(), o, max(o, c) + 1, min(o, c) - 1, c, 100])


def test_monte_carlo_slippage_distribution(tmp_path: Path) -> None:
    price_csv = tmp_path / "p.csv"
    _write_candles(price_csv, 6000)
    cfg = BacktestConfig(horizon=TradingHorizon.SHORT, use_realistic_costs=True)
    result = run_monte_carlo_slippage(price_path=price_csv, config=cfg, n_iterations=200, seed=7)

    assert result["status"] == "monte-carlo-slippage-ready"
    assert result["iterations"] == 200
    net = result["net_pnl"]
    # Percentiles must be monotonically ordered.
    assert net["p5"] <= net["p25"] <= net["p50"] <= net["p75"] <= net["p95"]
    assert 0.0 <= net["prob_negative"] <= 1.0


def test_monte_carlo_skipped_without_realistic_costs(tmp_path: Path) -> None:
    price_csv = tmp_path / "p.csv"
    _write_candles(price_csv, 3000)
    cfg = BacktestConfig(horizon=TradingHorizon.SHORT, use_realistic_costs=False)
    result = run_monte_carlo_slippage(price_path=price_csv, config=cfg, n_iterations=50)
    assert result["status"] == "monte-carlo-slippage-skipped"


def test_monte_carlo_is_deterministic_for_seed(tmp_path: Path) -> None:
    price_csv = tmp_path / "p.csv"
    _write_candles(price_csv, 4000)
    cfg = BacktestConfig(horizon=TradingHorizon.SHORT, use_realistic_costs=True)
    a = run_monte_carlo_slippage(price_path=price_csv, config=cfg, n_iterations=100, seed=11)
    b = run_monte_carlo_slippage(price_path=price_csv, config=cfg, n_iterations=100, seed=11)
    assert a["net_pnl"] == b["net_pnl"]
