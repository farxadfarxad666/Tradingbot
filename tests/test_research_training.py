from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

from xauusd_system.models import Candle
from xauusd_system.research.dataset import TrainingExample
from xauusd_system.research.features import build_feature_row
from xauusd_system.research.forward_m1_lab import build_forward_m1_lab_report
from xauusd_system.research.labeling import label_future_return
from xauusd_system.research.profit_lab import evaluate_promotions
from xauusd_system.research.promotion_gate import build_promotion_gate_report
from xauusd_system.research.shadow_tracker import build_shadow_tracker_report
from xauusd_system.research.strategy_lab_v2 import build_strategy_lab_v2_report
from xauusd_system.research.strategy_miner import mine_strategy_candidates
from xauusd_system.research.training import build_training_profile


def _candles(count: int = 240) -> list[Candle]:
    start = datetime(2021, 4, 27, tzinfo=timezone.utc)
    rows: list[Candle] = []
    for index in range(count):
        close = 1800.0 + index * 0.5
        rows.append(
            Candle(
                time=start + timedelta(hours=index),
                open=close - 0.2,
                high=close + 1.0,
                low=close - 1.0,
                close=close,
                tick_volume=1000,
            )
        )
    return rows


def _m1_from(candles: list[Candle], minutes_per_bar: int = 60) -> list[Candle]:
    rows: list[Candle] = []
    for candle in candles:
        for minute in range(minutes_per_bar):
            close = candle.close + minute * 0.01
            rows.append(
                Candle(
                    time=candle.time + timedelta(minutes=minute),
                    open=close - 0.01,
                    high=close + 0.05,
                    low=close - 0.05,
                    close=close,
                    tick_volume=100,
                )
            )
    return rows


def test_feature_builder_creates_technical_macro_political_features() -> None:
    candles = _candles()

    features = build_feature_row(candles, 220, [], [])

    assert "ema50_distance" in features
    assert "real_yield_trend" in features
    assert "political_regime_score" in features


def test_label_future_return_marks_buy_move() -> None:
    label, future_return = label_future_return(_candles(), 200, horizon_bars=12, threshold=0.001)

    assert label == "BUY"
    assert future_return > 0


def test_training_profile_summarizes_examples() -> None:
    example = TrainingExample(
        time=datetime(2021, 4, 27, tzinfo=timezone.utc),
        features={"ema50_distance": 0.1, "dxy_trend": -0.2},
        label="BUY",
        future_return=0.01,
    )

    profile = build_training_profile([example], symbol="GOLD")

    assert profile.sample_count == 1
    assert profile.label_counts["BUY"] == 1
    assert profile.feature_means_by_label["BUY"]["dxy_trend"] == -0.2


def test_strategy_miner_ranks_rules_across_splits() -> None:
    candles = _candles(360)

    candidates = mine_strategy_candidates(candles, horizon_bars=8, step=2, cost_points=0.0)

    assert candidates
    assert candidates[0].score >= candidates[-1].score
    assert {item.family for item in candidates} & {"technical", "fundamental", "political", "combo"}
    assert candidates[0].train.sample_count > 0
    assert candidates[0].recommendation in {"candidate", "watch", "reject"}


def test_profit_lab_builds_trade_and_no_trade_verdicts() -> None:
    candles = _candles(900)
    candidates = mine_strategy_candidates(candles, horizon_bars=8, step=2, cost_points=0.0)
    windows = [("w1", candles[:300]), ("w2", candles[300:600]), ("w3", candles[600:])]

    promotions = evaluate_promotions(candles, candidates, windows, horizon_bars=8, step=2, cost_points=0.0, top_n=4)

    assert promotions
    assert promotions[0].promotion_verdict in {"promote", "shadow", "reject"}
    assert promotions[0].avg_window_winrate_pct >= 0.0
    assert promotions[0].tested_windows >= 1


def test_strategy_lab_v2_validates_mined_candidates_report_only() -> None:
    report = build_strategy_lab_v2_report(
        candles=_candles(420),
        output_path=None,
        top_n=1,
        stride_bars=4,
        min_forward_sample=1,
        min_profit_factor=0.0,
        min_avg_points=-999.0,
    )

    assert report["status"] == "strategy-lab-v2-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["data_coverage"]["strategy_miner_candidates_checked"] == 1
    assert report["candidates"]
    assert report["candidates"][0]["grid"]


def test_strategy_lab_v2_uses_m1_labels_when_available() -> None:
    candles = _candles(420)
    report = build_strategy_lab_v2_report(
        candles=candles,
        m1_candles=_m1_from(candles),
        output_path=None,
        top_n=1,
        stride_bars=16,
        min_forward_sample=1,
        min_profit_factor=0.0,
        min_avg_points=-999.0,
    )

    assert report["method"]["label_timeframe"] == "M1"
    assert report["method"]["m1_or_tick_data"] == "m1_csv"
    assert report["data_coverage"]["m1_candles"] > report["data_coverage"]["candles"]
    examples = report["candidates"][0]["grid"][0]["examples"]
    assert examples
    assert examples[0]["label_timeframe"] == "M1"


def test_strategy_lab_v2_excludes_entries_outside_m1_coverage() -> None:
    candles = _candles(420)
    report = build_strategy_lab_v2_report(
        candles=candles,
        m1_candles=_m1_from(candles[-20:]),
        output_path=None,
        top_n=1,
        stride_bars=16,
        min_forward_sample=1,
        min_profit_factor=0.0,
        min_avg_points=-999.0,
    )

    assert report["method"]["label_timeframe"] == "M1"
    assert report["data_coverage"]["m1_coverage_note"]
    examples = report["candidates"][0]["grid"][0]["examples"]
    assert all(item["label_timeframe"] == "M1" for item in examples)
    if examples:
        assert examples[0]["time"] >= candles[-20].time.isoformat()


def test_promotion_gate_marks_unproven_setups_not_live_allowed() -> None:
    strategy_lab = {
        "status": "strategy-lab-v2-ready",
        "generated_at": "2026-05-20T00:00:00Z",
        "method": {"m1_or_tick_data": "not_used"},
        "data_coverage": {"candles": 100},
        "candidates": [
            {
                "setup_id": "setup:v2:gold:buy:test",
                "rule_key": "test",
                "direction": "BUY",
                "description": "test setup",
                "promotion_verdict": "shadow",
                "promotion_rationale": "candidate passed strict report-only gate",
                "best_config": {"tp_points": 100, "sl_points": 100, "horizon_bars": 16},
                "grid": [
                    {
                        "splits": {
                            "train": {"matured_count": 100, "winrate_ex_ambiguous_pct": 62.0},
                            "validation": {"matured_count": 80, "winrate_ex_ambiguous_pct": 61.0},
                            "forward": {"matured_count": 60, "winrate_ex_ambiguous_pct": 60.5},
                        }
                    }
                ],
            }
        ],
    }

    report = build_promotion_gate_report(strategy_lab_report=strategy_lab, output_path=None)

    assert report["status"] == "promotion-gate-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["summary"]["shadow_count"] == 1
    assert report["summary"]["live_allowed_count"] == 0
    assert report["setups"][0]["promotion_allowed_live"] is False
    assert "m1_or_tick_validation_missing" in report["setups"][0]["warnings"]


def test_forward_m1_lab_ranks_without_promoting_live() -> None:
    report = build_forward_m1_lab_report(output_path=None, top_n=1)

    assert report["status"] == "forward-m1-lab-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["method"]["promotion_policy"] == "never promoted from forward-only report; candidate/watch only"
    assert "setups" in report


def test_shadow_tracker_labels_candidate_setup_decisions(tmp_path) -> None:
    journal_path = tmp_path / "journal.sqlite3"
    setup_id = "setup:v2:gold:buy:test"
    entry_time = datetime(2026, 5, 20, 8, 0, tzinfo=timezone.utc)
    with sqlite3.connect(journal_path) as conn:
        conn.execute(
            """
            CREATE TABLE decisions (
                id INTEGER PRIMARY KEY,
                created_at TEXT,
                source TEXT,
                symbol TEXT,
                price REAL,
                action TEXT,
                score REAL,
                confidence REAL,
                risk_allowed INTEGER,
                stop_loss REAL,
                take_profit REAL,
                payload_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO decisions (
                id, created_at, source, symbol, price, action, score, confidence,
                risk_allowed, stop_loss, take_profit, payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                1,
                entry_time.isoformat(),
                "test",
                "GOLD",
                1800.0,
                "BUY",
                91.0,
                0.82,
                1,
                1799.0,
                1801.0,
                json.dumps(
                    {
                        "signal": {
                            "forecast": {
                                "setup_identity": {
                                    "setup_id": setup_id,
                                }
                            }
                        },
                        "risk": {"stop_loss": 1799.0, "take_profit": 1801.0},
                    }
                ),
            ),
        )

    report = build_shadow_tracker_report(
        journal_path=journal_path,
        output_path=None,
        candidate_setups=[
            {
                "setup_id": setup_id,
                "status": "candidate",
                "direction": "BUY",
                "best_config": {"tp_points": 100, "sl_points": 100, "horizon_bars": 1},
            }
        ],
        m1_candles=[
            Candle(time=entry_time, open=1800.0, high=1800.1, low=1799.9, close=1800.0, tick_volume=100),
            Candle(time=entry_time + timedelta(minutes=1), open=1800.0, high=1801.2, low=1799.9, close=1801.0, tick_volume=100),
        ],
        limit=10,
    )

    assert report["status"] == "shadow-tracker-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["data_coverage"]["matched_decisions"] == 1
    assert report["summary"]["sample_count"] == 1
    assert report["summary"]["wins"] == 1
    assert report["by_setup"][0]["setup_id"] == setup_id
