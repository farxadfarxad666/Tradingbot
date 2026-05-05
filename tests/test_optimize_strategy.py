from __future__ import annotations

from xauusd_system.research.backtest import BacktestReport
from xauusd_system.research.auto_optimizer import _evaluate_candidate
from xauusd_system.research.optimize_strategy import _accepted, _score


def _report(expectancy: float, trades: int = 40, drawdown: float = 5.0) -> BacktestReport:
    return BacktestReport(
        start_balance=10_000.0,
        end_balance=10_100.0,
        net_pnl=100.0,
        return_pct=1.0,
        max_drawdown_pct=drawdown,
        trade_count=trades,
        winning_trades=20,
        losing_trades=20,
        winrate_pct=50.0,
        expectancy_r=expectancy,
        average_trades_per_month=3.0,
        monthly_trade_counts={},
        horizon_trade_counts={},
        blocked_counts={},
        notes=[],
    )


def test_optimizer_accepts_only_train_and_validation_positive() -> None:
    assert _accepted(_report(0.1), _report(0.05, trades=12))
    assert not _accepted(_report(-0.1), _report(0.05, trades=12))
    assert not _accepted(_report(0.1), _report(-0.05, trades=12))
    assert not _accepted(_report(0.1), _report(0.05, trades=5))


def test_optimizer_score_penalizes_drawdown() -> None:
    low_drawdown = _score(_report(0.1), _report(0.1, trades=12), _report(0.1))
    high_drawdown = _score(_report(0.1, drawdown=14.0), _report(0.1, trades=12), _report(0.1))

    assert low_drawdown > high_drawdown


def test_auto_optimizer_scores_profitable_profile() -> None:
    profile = {
        "name": "test",
        "min_score": 90.0,
        "live_order_cooldown_seconds": 180,
        "live_order_reentry_points": 75.0,
        "breakeven_at_r": 0.45,
        "lock_at_r": 0.9,
        "trail_start_r": 1.1,
        "partial_close_at_r": 0.9,
        "partial_close_fraction": 0.5,
    }
    outcomes = [
        {"score": 95.0, "signed_result_points": 3.0, "direction_correct": True, "action": "SELL"},
        {"score": -92.0, "signed_result_points": 2.0, "direction_correct": True, "action": "SELL"},
        {"score": 97.0, "signed_result_points": -1.0, "direction_correct": False, "action": "SELL"},
        {"score": 91.0, "signed_result_points": 2.0, "direction_correct": True, "action": "SELL"},
        {"score": 96.0, "signed_result_points": 1.0, "direction_correct": True, "action": "SELL"},
    ]

    candidate = _evaluate_candidate(profile, outcomes)

    assert candidate.accepted
    assert candidate.sample_size == 5
    assert candidate.avg_signed_points > 0
