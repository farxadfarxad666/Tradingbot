"""Tests for H4 TP/R sensitivity analysis."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from xauusd_system.research.tp_r_analysis import (
    CANDIDATE_R_MULTIPLES,
    _extract_planned_risk,
    _interpret,
    _stats,
    build_tp_r_analysis,
)


def test_stats_empty() -> None:
    s = _stats([])
    assert s["count"] == 0
    assert s["median"] is None


def test_stats_basic() -> None:
    s = _stats([-1.0, -0.5, 0.5, 1.0, 1.5, 2.0])
    assert s["count"] == 6
    assert s["median"] == 0.75
    assert s["min"] == -1.0
    assert s["max"] == 2.0


def test_extract_planned_risk_prefers_risk_amount() -> None:
    """Preferred path: engine wrote risk_amount directly."""
    payload = {"risk": {"risk_amount": 250.0, "lot_size": 0.10, "stop_loss": 2390.0}}
    assert _extract_planned_risk(payload) == 250.0


def test_extract_planned_risk_fallback_from_execution_price() -> None:
    """Fallback: no risk_amount, reconstruct from lot × stop_distance × contract."""
    payload = {
        "risk": {"lot_size": 0.10, "stop_loss": 2390.0, "risk_amount": 0.0},
        "execution": {"filled_price": 2400.0},
    }
    # stop_distance = 10, lot 0.10, contract 100 → planned risk = $100
    assert _extract_planned_risk(payload) == pytest.approx(100.0)


def test_extract_planned_risk_missing_fields() -> None:
    assert _extract_planned_risk({}) is None
    assert _extract_planned_risk({"risk": {"lot_size": 0}}) is None
    assert _extract_planned_risk({"risk": {"lot_size": 0.1, "stop_loss": 0}}) is None


def test_extract_planned_risk_no_entry_price() -> None:
    payload = {"risk": {"lot_size": 0.10, "stop_loss": 2390.0, "risk_amount": 0.0}, "execution": {}}
    assert _extract_planned_risk(payload) is None


def test_build_tp_r_analysis_empty_journal(tmp_path) -> None:
    fake_journal = MagicMock()
    fake_journal.cost_benchmark_rows.return_value = []

    out_path = tmp_path / "tp_r_analysis.json"
    report = build_tp_r_analysis(journal=fake_journal, output_path=out_path)

    assert report["trade_count"] == 0
    assert report["realized_r_overall"]["count"] == 0
    assert "insufficient data" in report["interpretation"]
    assert out_path.exists()


def test_build_tp_r_analysis_with_synthetic_trades(tmp_path) -> None:
    """Three winning trades at +1.5R + two losses at -1R → median ~0.5R."""
    import json as _j

    def _mk_row(net_pnl: float, action: str, setup_id: str, sl_distance: float = 10.0) -> dict:
        return {
            "decision_id": 1,
            "action": action,
            "net_pnl": net_pnl,
            "pnl": net_pnl,
            "outcome": "win" if net_pnl > 0 else "loss",
            "payload_json": _j.dumps(
                {
                    "risk": {
                        "lot_size": 0.10,
                        "stop_loss": 2400.0 - sl_distance,
                        "risk_amount": 100.0,  # planned $100 risk per trade
                    },
                    "execution": {"filled_price": 2400.0},
                    "signal": {
                        "forecast": {
                            "setup_identity": {"setup_id": setup_id},
                        }
                    },
                }
            ),
        }

    # Planned risk per trade: 0.10 × 10 × 100 = $100. So +150 PnL → 1.5R, -100 → -1R.
    rows = [
        _mk_row(150.0, "BUY", "setup:test:alpha"),
        _mk_row(150.0, "BUY", "setup:test:alpha"),
        _mk_row(150.0, "SELL", "setup:test:alpha"),
        _mk_row(-100.0, "BUY", "setup:test:beta"),
        _mk_row(-100.0, "SELL", "setup:test:beta"),
    ]
    fake_journal = MagicMock()
    fake_journal.cost_benchmark_rows.return_value = rows

    out_path = tmp_path / "tp_r_analysis.json"
    report = build_tp_r_analysis(journal=fake_journal, output_path=out_path)

    assert report["trade_count"] == 5
    overall = report["realized_r_overall"]
    assert overall["count"] == 5
    assert overall["min"] == pytest.approx(-1.0)
    assert overall["max"] == pytest.approx(1.5)

    # tp_hit_rate at 1.2R: all 3 winners qualify → 100% of winners
    curve = {row["tp_r_multiple"]: row for row in report["tp_hit_rate_curve"]}
    assert curve[1.2]["hit_rate"] == pytest.approx(1.0)
    assert curve[1.2]["winners_at_or_above_r"] == 3
    assert curve[2.0]["hit_rate"] == pytest.approx(0.0)  # no winner reached 2.0R

    # Top setups: alpha (3 trades) before beta (2)
    setups = {row["setup_id"]: row for row in report["top_setups_by_sample"]}
    assert setups["setup:test:alpha"]["count"] == 3
    assert setups["setup:test:beta"]["count"] == 2

    # Output file written
    assert out_path.exists()
    written = _j.loads(out_path.read_text(encoding="utf-8"))
    assert written["trade_count"] == 5


def test_interpret_high_sl_bias() -> None:
    overall = {"median": 0.3}
    curve = [
        {"tp_r_multiple": 1.8, "hit_rate": 0.2},
    ]
    text = _interpret(overall, curve)
    assert "SL bias" in text
    assert "1.2-1.4" in text


def test_interpret_healthy_distribution() -> None:
    overall = {"median": 1.5}
    curve = [
        {"tp_r_multiple": 1.8, "hit_rate": 0.7},
    ]
    text = _interpret(overall, curve)
    assert "SL bias" not in text
