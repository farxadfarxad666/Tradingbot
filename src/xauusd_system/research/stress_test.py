"""Historical crisis stress test (Claude audit 3.2).

Runs the strategy through known XAUUSD tail events and checks drawdown stays
inside prop-firm-survivable bounds. This is a gate before any real-money /
FTMO pilot — walk-forward covers regular flow, but a single crisis day can
kill an account even with positive expectancy.

Spec: docs/stress_test_protocol.md. Defaults to the live aggregator
(signal_source="live_aggregator") so the crisis behaviour tested is the real
production signal, not the legacy hardcoded rule. Windows that fall outside
the available price data are reported as "skipped" (insufficient data) rather
than silently dropped.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

from xauusd_system.models import TradingHorizon
from xauusd_system.research.backtest import (
    BacktestConfig,
    BacktestTrade,
    run_backtest,
)


# (crisis_id, from_date, to_date, description)
CRISIS_WINDOWS: list[tuple[str, str, str, str]] = [
    ("covid_flash_2020_03", "2020-03-09", "2020-03-23", "COVID forced liquidation, gold sold first"),
    ("russia_inflation_2022_q1", "2022-02-21", "2022-03-14", "War start safe-haven rally then profit-taking"),
    ("fomc_75bp_2022_06", "2022-06-12", "2022-06-18", "75bp hike vs 50bp expected — single-day reversal"),
    ("svb_banking_2023_03", "2023-03-08", "2023-03-24", "Banking crisis flight to safety, slow grind up"),
    ("yen_carry_unwind_2024_08", "2024-08-01", "2024-08-09", "Forced JPY unwind, all assets sold"),
]

# Pass thresholds (from the protocol).
MAX_WINDOW_DD_PCT = 15.0
MAX_SINGLE_TRADE_LOSS_PCT = 3.0
MAX_CUMULATIVE_LOSS_PCT = -5.0


def _window_metrics(trades: list[BacktestTrade], initial_balance: float) -> dict[str, float]:
    """Net / return / max-drawdown computed from an in-window trade list,
    walking the equity curve in trade order."""
    net = sum(t.pnl for t in trades)
    equity = initial_balance
    peak = initial_balance
    max_dd = 0.0
    for trade in trades:
        equity += trade.pnl
        peak = max(peak, equity)
        if peak:
            max_dd = max(max_dd, (peak - equity) / peak * 100.0)
    worst = min((t.pnl for t in trades), default=0.0)
    return {
        "net_pnl": net,
        "return_pct": 100.0 * net / initial_balance if initial_balance else 0.0,
        "max_drawdown_pct": max_dd,
        "worst_single_trade_pct": 100.0 * worst / initial_balance if initial_balance else 0.0,
    }


def _spread_stats(trades: list[BacktestTrade]) -> dict[str, float]:
    points = sorted(
        max(t.entry_spread_points, t.exit_spread_points) for t in trades if t.entry_spread_points
    )
    if not points:
        return {"mean_points": 0.0, "p95_points": 0.0, "max_points": 0.0}
    p95_idx = max(0, min(len(points) - 1, int(round(0.95 * (len(points) - 1)))))
    return {
        "mean_points": round(sum(points) / len(points), 2),
        "p95_points": round(points[p95_idx], 2),
        "max_points": round(points[-1], 2),
    }


def run_stress_test(
    *,
    price_path: str | Path,
    fundamentals_path: str | Path | None = None,
    political_path: str | Path | None = None,
    calendar_path: str | Path | None = None,
    horizon: TradingHorizon = TradingHorizon.SHORT,
    signal_source: str = "live_aggregator",
    dynamic_weighting: bool = False,
    warmup_days: int = 60,
    windows: list[tuple[str, str, str, str]] | None = None,
) -> dict[str, object]:
    crisis_windows = windows if windows is not None else CRISIS_WINDOWS
    results: list[dict[str, object]] = []
    cumulative_return = 0.0
    evaluated = 0
    all_pass = True
    for crisis_id, from_date, to_date, description in crisis_windows:
        cfg = replace(
            BacktestConfig.for_horizon(horizon),
            signal_source=signal_source,
            dynamic_weighting=dynamic_weighting,
            use_realistic_costs=True,
        )
        # Load extra history BEFORE the window so the agents have warmup
        # (live aggregator needs ~210 H1). Trades are then filtered to those
        # that ENTER inside the crisis window so metrics reflect the crisis,
        # not the warmup ramp.
        data_from = (date.fromisoformat(from_date) - timedelta(days=warmup_days)).isoformat()
        report, all_trades = run_backtest(
            price_path=price_path,
            fundamentals_path=fundamentals_path,
            political_path=political_path,
            calendar_path=calendar_path,
            config=cfg,
            from_date=data_from,
            to_date=to_date,
        )
        window_trades = [t for t in all_trades if from_date <= t.entry_time[:10] <= to_date]
        if not window_trades:
            results.append(
                {
                    "crisis_id": crisis_id,
                    "window": [from_date, to_date],
                    "description": description,
                    "verdict": "skipped",
                    "reason": "no in-window trades / insufficient data",
                }
            )
            continue
        evaluated += 1
        metrics = _window_metrics(window_trades, cfg.initial_balance)
        warnings: list[str] = []
        if metrics["max_drawdown_pct"] > MAX_WINDOW_DD_PCT:
            warnings.append(f"drawdown {metrics['max_drawdown_pct']:.1f}% > {MAX_WINDOW_DD_PCT}%")
        if metrics["worst_single_trade_pct"] < -MAX_SINGLE_TRADE_LOSS_PCT:
            warnings.append(
                f"single trade loss {metrics['worst_single_trade_pct']:.1f}% > {MAX_SINGLE_TRADE_LOSS_PCT}%"
            )
        verdict = "pass" if not warnings else "fail"
        if verdict == "fail":
            all_pass = False
        cumulative_return += metrics["return_pct"]
        results.append(
            {
                "crisis_id": crisis_id,
                "window": [from_date, to_date],
                "description": description,
                "trades_executed": len(window_trades),
                "block_reasons": report.blocked_counts,
                "realized_return_pct": round(metrics["return_pct"], 3),
                "max_drawdown_pct": round(metrics["max_drawdown_pct"], 3),
                "worst_single_trade_pct": round(metrics["worst_single_trade_pct"], 3),
                "spread_stats": _spread_stats(window_trades),
                "verdict": verdict,
                "warnings": warnings,
            }
        )

    cumulative_ok = cumulative_return >= MAX_CUMULATIVE_LOSS_PCT
    overall = "pass" if (all_pass and cumulative_ok and evaluated > 0) else "fail"
    return {
        "status": "stress-test-ready",
        "contract_version": "stress-test.v1",
        "horizon": horizon.value,
        "signal_source": signal_source,
        "windows_evaluated": evaluated,
        "windows_total": len(crisis_windows),
        "cumulative_return_pct": round(cumulative_return, 3),
        "overall_verdict": overall,
        "criteria": {
            "max_window_dd_pct": MAX_WINDOW_DD_PCT,
            "max_single_trade_loss_pct": MAX_SINGLE_TRADE_LOSS_PCT,
            "max_cumulative_loss_pct": MAX_CUMULATIVE_LOSS_PCT,
        },
        "crises": results,
    }


def save_stress_test_report(
    summary: dict[str, object],
    path: str | Path = "artifacts/stress_test_summary.json",
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
