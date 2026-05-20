from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

from xauusd_system.journal import TradeJournal
from xauusd_system.models import Candle
from xauusd_system.research.daily_replay import build_daily_replay_report
from xauusd_system.research.meta_filter import (
    MetaFilterFeatures,
    build_meta_filter_report,
    build_meta_filter_walk_forward_report,
    score_meta_candidate,
)
from xauusd_system.research.combo_veto_simulator import build_combo_veto_simulator_report
from xauusd_system.research.historical_replay import (
    build_historical_replay_grid_report,
    build_historical_replay_report,
    build_historical_replay_walk_forward_report,
)
from xauusd_system.research.mean_reversion_replay import build_mean_reversion_replay_report
from xauusd_system.research.realized_meta_filter import build_realized_meta_filter_report
from xauusd_system.research.score_calibration import build_score_calibration_report
from xauusd_system.research.state_overlay import build_state_overlay_report
from xauusd_system.research.triple_barrier_replay import label_triple_barrier
from xauusd_system.research.truth_dataset import build_truth_dataset


def _candles() -> list[Candle]:
    start = datetime(2026, 5, 19, 10, 0, tzinfo=timezone.utc)
    return [
        Candle(start + timedelta(minutes=15), 100.0, 100.4, 99.8, 100.1, 1000),
        Candle(start + timedelta(minutes=30), 100.1, 101.4, 99.7, 101.0, 1000),
        Candle(start + timedelta(minutes=45), 101.0, 101.2, 100.2, 100.8, 1000),
        Candle(start + timedelta(minutes=60), 100.8, 101.0, 100.1, 100.5, 1000),
    ]


def _meta_candles(count: int = 80) -> list[Candle]:
    start = datetime(2026, 5, 19, 9, 0, tzinfo=timezone.utc)
    rows: list[Candle] = []
    for index in range(count):
        close = 100.0 + index * 0.05
        rows.append(
            Candle(
                start + timedelta(minutes=15 * index),
                close - 0.1,
                close + 1.2,
                close - 0.2,
                close,
                1000,
            )
        )
    return rows


def _range_reversion_candles(count: int = 420) -> list[Candle]:
    start = datetime(2026, 5, 19, 0, 0, tzinfo=timezone.utc)
    rows: list[Candle] = []
    for index in range(count):
        phase = index % 24
        offset = 0.0
        if phase in {8, 9}:
            offset = -1.8
        elif phase in {10, 11}:
            offset = 1.0
        elif phase in {18, 19}:
            offset = 1.8
        elif phase in {20, 21}:
            offset = -1.0
        close = 100.0 + offset
        rows.append(
            Candle(
                start + timedelta(minutes=15 * index),
                close + 0.05,
                close + 0.18,
                close - 0.18,
                close,
                1000,
            )
        )
    return rows


def _insert_decision(
    conn: sqlite3.Connection,
    *,
    decision_id: int = 1,
    order_id: str = "order-1",
    created_at: str = "2026-05-19T10:00:10+00:00",
    action: str = "BUY",
    score: float = 80.0,
    confidence: float = 80.0,
    regime: str = "gold_bull_trend_soft",
) -> None:
    payload = {
        "signal": {
            "agent_decisions": [
                {
                    "agent": "technical",
                    "bias": action,
                    "confidence": 70,
                    "risk_level": "MEDIUM",
                    "reason": "test technical",
                    "metadata": {},
                },
                {
                    "agent": "gold_regime",
                    "bias": action,
                    "confidence": 64,
                    "risk_level": "MEDIUM",
                    "reason": "test regime",
                    "metadata": {"regime": regime},
                },
            ]
        },
        "risk": {"reason": "risk checks passed"},
    }
    conn.execute(
        """
        INSERT INTO decisions (
            id, created_at, source, symbol, price, spread, action, score,
            confidence, risk_level, risk_allowed, lot_size, stop_loss,
            take_profit, execution_accepted, execution_order_id,
            execution_message, payload_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            decision_id,
            created_at,
            "test",
            "GOLD",
            100.0,
            0.2,
            action,
            score,
            confidence,
            "MEDIUM",
            1,
            0.01,
            99.0,
            102.0,
            1,
            order_id,
            "order accepted",
            json.dumps(payload),
        ),
    )


def _insert_deal(
    conn: sqlite3.Connection,
    *,
    ticket: str,
    order_id: str,
    position_id: str,
    deal_time: str,
    action: str,
    entry: str,
    price: float,
    profit: float = 0.0,
    magic: int = 260427,
    comment: str = "xauusd-system",
) -> None:
    conn.execute(
        """
        INSERT INTO deal_events (
            ticket, synced_at, source, order_id, position_id, deal_time,
            symbol, action, entry, volume, price, profit, commission, swap,
            magic, comment, raw_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ticket,
            "2026-05-19T10:00:00+00:00",
            "test",
            order_id,
            position_id,
            deal_time,
            "GOLD",
            action,
            entry,
            0.01,
            price,
            profit,
            -0.1,
            0.0,
            magic,
            comment,
            "{}",
        ),
    )


def test_truth_dataset_excludes_manual_and_orphan_trades(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    with journal._connect() as conn:
        _insert_decision(conn)
        _insert_deal(
            conn,
            ticket="entry-linked",
            order_id="order-1",
            position_id="pos-1",
            deal_time="2026-05-19T10:15:00+00:00",
            action="BUY",
            entry="IN",
            price=100.0,
        )
        _insert_deal(
            conn,
            ticket="exit-linked",
            order_id="order-2",
            position_id="pos-1",
            deal_time="2026-05-19T11:00:00+00:00",
            action="SELL",
            entry="OUT",
            price=101.0,
            profit=10.0,
            magic=0,
            comment="[tp]",
        )
        _insert_deal(
            conn,
            ticket="entry-orphan",
            order_id="order-orphan",
            position_id="pos-orphan",
            deal_time="2026-05-19T10:15:00+00:00",
            action="BUY",
            entry="IN",
            price=100.0,
        )
        _insert_deal(
            conn,
            ticket="manual",
            order_id="order-manual",
            position_id="pos-manual",
            deal_time="2026-05-19T10:15:00+00:00",
            action="BUY",
            entry="IN",
            price=100.0,
            magic=260427,
            comment="manual",
        )
        conn.commit()

    report = build_truth_dataset(
        journal_path=journal.path,
        candles=_candles(),
        output_path=None,
        require_linked_decision=True,
    )

    assert report["data_coverage"]["trade_count"] == 1
    assert report["skipped_counts"]["orphan_entry"] == 1
    row = report["rows"][0]
    assert row["source_decision_id"] == 1
    assert row["link_method"] == "order_id"
    assert row["exit_reason"] == "take_profit"
    assert row["net_pnl"] == 9.8
    assert row["regime"] == "gold_bull_trend_soft"
    assert row["session"] == "london"
    assert row["mfe_points"] == 140.0
    assert row["mae_points"] == 30.0
    assert [item["agent"] for item in row["agent_votes"]] == ["technical", "gold_regime"]


def test_triple_barrier_labels_win_loss_timeout_and_ambiguous() -> None:
    entry_time = datetime(2026, 5, 19, 10, 0, tzinfo=timezone.utc)
    win = label_triple_barrier(
        _candles(),
        entry_time=entry_time,
        action="BUY",
        entry_price=100.0,
        stop_loss=99.0,
        take_profit=101.0,
        horizon_bars=3,
    )
    ambiguous = label_triple_barrier(
        _candles(),
        entry_time=entry_time,
        action="BUY",
        entry_price=100.0,
        stop_loss=99.8,
        take_profit=101.0,
        horizon_bars=3,
    )
    timeout = label_triple_barrier(
        _candles(),
        entry_time=entry_time,
        action="SELL",
        entry_price=100.0,
        stop_loss=102.0,
        take_profit=98.0,
        horizon_bars=2,
    )

    assert win.outcome == "win"
    assert win.exit_price == 101.0
    assert ambiguous.outcome == "ambiguous"
    assert ambiguous.exit_price is None
    assert timeout.outcome == "timeout"


def test_daily_replay_deduplicates_repeated_agent_votes_per_candle(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    with journal._connect() as conn:
        _insert_decision(conn, decision_id=1, order_id="order-1")
        _insert_decision(conn, decision_id=2, order_id="order-2")
        conn.commit()

    report = build_daily_replay_report(
        day="2026-05-19",
        journal_path=journal.path,
        candles=_candles(),
        output_path=None,
        horizon_bars=3,
        tp_points=100,
        sl_points=100,
        min_confidence=50,
    )

    assert report["data_coverage"]["journal_decisions"] == 2
    dedup = {row["agent"]: row for row in report["agent_summary"]}
    raw = {row["agent"]: row for row in report["raw_loop_summary"]}
    assert dedup["technical"]["total"] == 1
    assert dedup["technical"]["wins"] == 1
    assert raw["technical"]["total"] == 2


def test_meta_filter_takes_clean_aligned_signal_and_skips_mixed() -> None:
    clean = MetaFilterFeatures(
        agent="technical",
        action="BUY",
        confidence=80,
        agreement_count=2,
        conflict_count=0,
        gold_regime="gold_bull_trend_soft",
        gold_regime_bias="BUY",
        gold_regime_confidence=64,
        session="overlap",
        atr_percentile=50,
        support_distance_points=120,
        resistance_distance_points=140,
        news_state="none",
        spread_points=25,
    )
    mixed = MetaFilterFeatures(
        agent="technical",
        action="BUY",
        confidence=55,
        agreement_count=0,
        conflict_count=1,
        gold_regime="gold_mixed_reclaim_soft",
        gold_regime_bias="NEUTRAL",
        gold_regime_confidence=0,
        session="rollover",
        atr_percentile=90,
        support_distance_points=20,
        resistance_distance_points=25,
        news_state="soon",
        spread_points=60,
    )

    assert score_meta_candidate(clean).decision == "TAKE"
    skipped = score_meta_candidate(mixed)
    assert skipped.decision == "SKIP"
    assert any("mixed_or_weak_gold_regime" in reason for reason in skipped.reasons)


def test_meta_filter_report_keeps_ambiguous_out_of_winrate_and_rejects_low_sample(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    with journal._connect() as conn:
        _insert_decision(conn, decision_id=1, order_id="order-1", created_at="2026-05-19T10:00:10+00:00")
        conn.commit()

    report = build_meta_filter_report(
        day="2026-05-19",
        journal_path=journal.path,
        candles=_candles(),
        output_path=None,
        horizon_bars=3,
        tp_points=100,
        sl_points=20,
        min_confidence=50,
        take_threshold=0.0,
        min_promotion_sample=80,
    )

    assert report["promotion_verdict"] == "reject"
    assert "sample too small" in report["promotion_rationale"]
    assert report["baseline"]["ambiguous"] >= 1
    assert report["baseline"]["wins"] == 0
    assert report["baseline"]["winrate_ex_ambiguous_pct"] is None


def test_meta_filter_report_builds_baseline_and_filtered_metrics(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    with journal._connect() as conn:
        _insert_decision(conn, decision_id=1, order_id="order-1", created_at="2026-05-19T10:00:10+00:00")
        _insert_decision(conn, decision_id=2, order_id="order-2", created_at="2026-05-19T10:15:10+00:00")
        conn.commit()

    report = build_meta_filter_report(
        day="2026-05-19",
        journal_path=journal.path,
        candles=_meta_candles(),
        output_path=None,
        horizon_bars=8,
        tp_points=80,
        sl_points=80,
        min_confidence=50,
        take_threshold=0.60,
    )

    assert report["status"] == "meta-filter-ready"
    assert report["data_coverage"]["candidate_votes"] >= 2
    assert "baseline" in report
    assert "filtered" in report
    assert report["method"]["live_integration"] == "disabled"


def test_meta_filter_walk_forward_reports_period_failures(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    with journal._connect() as conn:
        _insert_decision(conn, decision_id=1, order_id="order-1", created_at="2026-05-19T10:00:10+00:00")
        conn.commit()

    report = build_meta_filter_walk_forward_report(
        journal_path=journal.path,
        candles=_meta_candles(),
        output_path=None,
        periods={"forward": ("2026-05-19T00:00:00+00:00", "2026-05-20T00:00:00+00:00")},
        horizon_bars=8,
        min_promotion_sample=80,
    )

    assert report["status"] == "meta-filter-walk-forward-ready"
    assert report["promotion_verdict"] == "reject"
    assert "forward" in report["periods"]
    assert report["method"]["live_integration"] == "disabled"


def test_historical_replay_builds_report_only_proxy_samples() -> None:
    report = build_historical_replay_report(
        candles=_meta_candles(340),
        output_path=None,
        warmup_bars=220,
        horizon_bars=8,
        tp_points=80,
        sl_points=80,
        min_promotion_sample=20,
    )

    assert report["status"] == "historical-replay-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["method"]["candidate_source"] == "synthetic_proxy_votes_from_closed_candles"
    assert report["data_coverage"]["candidate_votes"] > 0
    assert "baseline" in report
    assert "filtered" in report
    assert report["examples"][0]["agent"] == "historical_technical_proxy"


def test_historical_replay_walk_forward_stays_report_only() -> None:
    report = build_historical_replay_walk_forward_report(
        candles=_meta_candles(340),
        output_path=None,
        periods={"forward": ("2026-05-19T00:00:00+00:00", "2026-05-23T00:00:00+00:00")},
        warmup_bars=220,
        horizon_bars=8,
        tp_points=80,
        sl_points=80,
        min_promotion_sample=20,
    )

    assert report["status"] == "historical-replay-walk-forward-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert "forward" in report["periods"]


def test_historical_replay_grid_is_report_only_and_filters_context() -> None:
    report = build_historical_replay_grid_report(
        candles=_meta_candles(360),
        output_path=None,
        periods={"forward": ("2026-05-19T00:00:00+00:00", "2026-05-24T00:00:00+00:00")},
        tp_points_grid=(80.0,),
        sl_points_grid=(80.0,),
        horizon_bars_grid=(8,),
        session_profiles={"active": ("london", "overlap", "new_york")},
        regime_profiles={"clean": ("gold_bull_trend", "gold_bear_trend")},
        warmup_bars=220,
        stride_bars=2,
        min_promotion_sample=10,
    )

    assert report["status"] == "historical-replay-grid-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["data_coverage"]["candidate_count"] == 1
    candidate = report["all_candidates"][0]
    assert candidate["session_profile"] == "active"
    assert candidate["regime_profile"] == "clean"
    assert "forward" in candidate["period_summary"]


def test_realized_meta_filter_uses_trade_outcomes_not_triple_barrier(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    with journal._connect() as conn:
        _insert_decision(conn, decision_id=1, order_id="order-1", created_at="2026-05-19T10:00:10+00:00")
        _insert_deal(
            conn,
            ticket="entry-linked",
            order_id="order-1",
            position_id="pos-1",
            deal_time="2026-05-19T10:15:00+00:00",
            action="BUY",
            entry="IN",
            price=100.0,
        )
        _insert_deal(
            conn,
            ticket="exit-linked",
            order_id="order-exit",
            position_id="pos-1",
            deal_time="2026-05-19T10:45:00+00:00",
            action="SELL",
            entry="OUT",
            price=101.0,
            profit=10.0,
            magic=0,
            comment="[tp]",
        )
        conn.commit()
    journal.sync_trade_outcomes_from_deals(symbol="GOLD")

    report = build_realized_meta_filter_report(
        journal_path=journal.path,
        output_path=None,
        min_promotion_sample=1,
        target_winrate_pct=60,
    )

    assert report["status"] == "realized-meta-filter-ready"
    assert report["method"]["source"] == "trade_outcomes joined to decisions.payload_json"
    assert report["method"]["live_integration"] == "disabled"
    assert report["data_coverage"]["source_trades"] == 1
    assert report["baseline"]["net_pnl"] == 19.6


def test_score_calibration_reports_score_vs_realized_pnl(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    with journal._connect() as conn:
        _insert_decision(conn, decision_id=1, order_id="order-1", created_at="2026-05-19T10:00:10+00:00")
        _insert_decision(conn, decision_id=2, order_id="order-2", created_at="2026-05-19T11:00:10+00:00")
        _insert_deal(
            conn,
            ticket="entry-1",
            order_id="order-1",
            position_id="pos-1",
            deal_time="2026-05-19T10:15:00+00:00",
            action="BUY",
            entry="IN",
            price=100.0,
        )
        _insert_deal(
            conn,
            ticket="exit-1",
            order_id="order-exit-1",
            position_id="pos-1",
            deal_time="2026-05-19T10:45:00+00:00",
            action="SELL",
            entry="OUT",
            price=101.0,
            profit=10.0,
            magic=0,
            comment="[tp]",
        )
        _insert_deal(
            conn,
            ticket="entry-2",
            order_id="order-2",
            position_id="pos-2",
            deal_time="2026-05-19T11:15:00+00:00",
            action="BUY",
            entry="IN",
            price=101.0,
        )
        _insert_deal(
            conn,
            ticket="exit-2",
            order_id="order-exit-2",
            position_id="pos-2",
            deal_time="2026-05-19T11:45:00+00:00",
            action="SELL",
            entry="OUT",
            price=100.0,
            profit=-5.0,
            magic=0,
            comment="[sl]",
        )
        conn.commit()
    journal.sync_trade_outcomes_from_deals(symbol="GOLD")

    report = build_score_calibration_report(
        journal_path=journal.path,
        output_path=None,
        min_isotonic_sample=10,
    )

    assert report["status"] == "score-calibration-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["data_coverage"]["trade_outcomes"] == 2
    assert report["data_coverage"]["labeled_non_breakeven"] == 2
    assert report["brier"]["score_probability"] is not None
    assert report["score_buckets"]
    assert report["calibration_curve"]
    assert report["isotonic"]["available"] is False


def test_combo_veto_simulator_is_report_only_and_uses_train_split(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    samples = [
        (1, "2026-05-19T10:00:10+00:00", "SELL", 95.0, "gold_bear_trend_strong", -10.0),
        (2, "2026-05-19T10:15:10+00:00", "SELL", 95.0, "gold_bear_trend_strong", -12.0),
        (3, "2026-05-19T12:00:10+00:00", "BUY", 75.0, "gold_bull_trend_soft", 20.0),
        (4, "2026-05-19T10:30:10+00:00", "SELL", 95.0, "gold_bear_trend_strong", -8.0),
        (5, "2026-05-19T12:30:10+00:00", "BUY", 75.0, "gold_bull_trend_soft", 15.0),
    ]
    with journal._connect() as conn:
        for decision_id, created_at, action, score, regime, profit in samples:
            order_id = f"order-{decision_id}"
            position_id = f"pos-{decision_id}"
            _insert_decision(
                conn,
                decision_id=decision_id,
                order_id=order_id,
                created_at=created_at,
                action=action,
                score=score,
                regime=regime,
            )
            _insert_deal(
                conn,
                ticket=f"entry-{decision_id}",
                order_id=order_id,
                position_id=position_id,
                deal_time=created_at.replace(":10+00:00", ":20+00:00"),
                action=action,
                entry="IN",
                price=100.0,
            )
            _insert_deal(
                conn,
                ticket=f"exit-{decision_id}",
                order_id=f"exit-{decision_id}",
                position_id=position_id,
                deal_time=created_at.replace(":10+00:00", ":50+00:00"),
                action="BUY" if action == "SELL" else "SELL",
                entry="OUT",
                price=99.0 if profit > 0 else 101.0,
                profit=profit,
                magic=0,
                comment="[tp]" if profit > 0 else "[sl]",
            )
        conn.commit()
    journal.sync_trade_outcomes_from_deals(symbol="GOLD")

    report = build_combo_veto_simulator_report(
        journal_path=journal.path,
        output_path=None,
        min_combo_sample=2,
        bad_winrate_pct=45.0,
        train_fraction=0.6,
    )

    assert report["status"] == "combo-veto-simulator-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["data_coverage"]["trade_outcomes"] == 5
    assert report["candidate_vetoes"]
    assert report["candidate_vetoes"][0]["combo"]["session"] == "london"
    assert report["candidate_vetoes"][0]["combo"]["action"] == "SELL"
    assert report["candidate_vetoes"][0]["combo"]["score_bucket"] == "90+"
    assert report["simulation"]["top_1"]["all"]["after_veto"]["net_pnl"] > report["baseline"]["all"]["net_pnl"]


def test_mean_reversion_replay_reports_vwap_zscore_candidates() -> None:
    report = build_mean_reversion_replay_report(
        candles=_range_reversion_candles(),
        output_path=None,
        warmup_bars=120,
        stride_bars=1,
        cooldown_bars=2,
        horizon_bars=8,
        tp_points=60,
        sl_points=80,
        z_window=40,
        entry_z=1.5,
        vwap_sigma=1.0,
        min_session_bars=4,
        min_promotion_sample=5,
    )

    assert report["status"] == "mean-reversion-replay-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["data_coverage"]["candidate_votes"] > 0
    assert "baseline" in report
    assert report["by_action"]
    assert report["by_session"]
    assert report["parameter_sweep"]


def test_state_overlay_reports_regime_performance_without_live_integration() -> None:
    report = build_state_overlay_report(
        candles=_meta_candles(360),
        output_path=None,
        warmup_bars=220,
        stride_bars=2,
        horizon_bars=8,
        tp_points=80,
        sl_points=80,
        min_state_sample=10,
    )

    assert report["status"] == "state-overlay-ready"
    assert report["method"]["live_integration"] == "disabled"
    assert report["data_coverage"]["candidate_votes"] > 0
    assert report["state_counts"]
    assert report["transition_matrix"]
    assert report["by_state"]
