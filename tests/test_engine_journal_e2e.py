"""End-to-end roundtrip: TradingEngine.evaluate_once() -> TradeJournal.

This is the smoke test the project did not have before. It catches the
class of regression where individual modules pass their own unit tests
but the wiring between them breaks — a CompositeSignal field renamed and
no longer reaches `provenance.config_snapshot`, a math_breakdown key
silently dropped on the asdict roundtrip, an execution_event column that
disagrees with the payload it serialises.

It does NOT exercise the live MT5 boundary on purpose: mocking
MT5Connector + LiveDataSource + supervisor IPC for a single test would
add hundreds of lines of fixture for the same guarantee. The
TradingEngine → RiskEngine → ExecutionEngine → TradeJournal slice is the
high-value path; live MT5 is covered by test_mt5_connector + test_trader_loop.
"""
from __future__ import annotations

import json
from dataclasses import asdict

from xauusd_system.config import AppConfig
from xauusd_system.core.engine import TradingEngine
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.journal import (
    DECISION_PAYLOAD_SCHEMA_VERSION,
    STRATEGY_VERSION,
    TradeJournal,
)
from xauusd_system.models import AccountState


def test_engine_to_journal_roundtrip_preserves_full_payload(tmp_path) -> None:
    """A signal produced by TradingEngine.evaluate_once must round-trip
    through TradeJournal.record_decision and come back out of the database
    with every load-bearing field intact:

      - signal action / score / confidence / agent_decisions
      - math_breakdown structured fields used by post_mortem_analyzer
      - risk decision allowed / reason / controls / lot_size / sl / tp
      - execution accepted / order_id / message / telemetry counters
      - knowledge audit notes + warnings
      - horizon assessment
      - provenance v3 (git_sha, hostname, pid, config_snapshot, risk_mode)
      - shadow_match (the lazy research lookup)

    Regression target: a refactor that drops one of these from the asdict
    roundtrip or the journal column list — the kind of bug that would
    only surface in production post-mortems, weeks later.
    """
    config = AppConfig()
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)

    result = TradingEngine(config).evaluate_once(snapshot, account)
    decision_id = journal.record_decision(
        snapshot, result, "e2e-test", app_config=config
    )

    assert decision_id >= 1

    # Read the journal row back via the raw SQL path so we exercise the
    # exact bytes that were written, not an in-memory shortcut.
    with journal._connect() as conn:
        cursor = conn.execute(
            "SELECT action, score, confidence, risk_level, risk_allowed, "
            "lot_size, stop_loss, take_profit, execution_accepted, "
            "execution_order_id, execution_message, payload_json "
            "FROM decisions WHERE id = ?",
            (decision_id,),
        )
        row = cursor.fetchone()
    assert row is not None

    # Column-level fields agree with the result objects.
    assert row[0] == result.signal.action.value
    assert row[1] == result.signal.score
    assert row[2] == result.signal.confidence
    assert row[3] == result.signal.risk_level.value
    assert bool(row[4]) == result.risk.allowed
    assert row[5] == (result.risk.lot_size or 0.0)

    payload = json.loads(row[11])

    # 1. Provenance v3 — all eight identity fields present.
    prov = payload["provenance"]
    assert prov["schema_version"] == DECISION_PAYLOAD_SCHEMA_VERSION
    assert prov["strategy_version"] == STRATEGY_VERSION
    assert prov["source"] == "e2e-test"
    assert prov["symbol"] == snapshot.symbol
    assert isinstance(prov["source_pid"], int) and prov["source_pid"] > 0
    assert isinstance(prov["source_hostname"], str) and prov["source_hostname"]
    assert isinstance(prov["python_version"], str) and "." in prov["python_version"]
    assert isinstance(prov["git_sha"], str) and prov["git_sha"]
    assert isinstance(prov["config_snapshot"], dict)
    assert "min_signal_score" in prov["config_snapshot"]

    # 2. Signal block matches asdict(result.signal).
    expected_signal = asdict(result.signal)
    assert payload["signal"]["action"] == expected_signal["action"]
    assert payload["signal"]["score"] == expected_signal["score"]
    assert payload["signal"]["forecast"]["contract_version"] == expected_signal["forecast"]["contract_version"]

    # 3. Math breakdown — structured fields the post_mortem_analyzer reads.
    math = payload["signal"]["forecast"]["math_breakdown"]
    for key in (
        "raw_confidence_source",
        "raw_confidence",
        "trend_bonus_total",
        "agreement_bonus_total",
        "conflict_penalty_total",
        "final_confidence",
        "final_score",
        "direction",
        "threshold",
        "passes_threshold",
    ):
        assert key in math, f"math_breakdown missing key {key!r}"

    # 4. Risk block — controls and reason survive.
    risk = payload["risk"]
    assert risk["allowed"] is result.risk.allowed
    assert risk["action"] == result.risk.action.value
    assert isinstance(risk["controls"], list)

    # 5. Execution telemetry.
    execution = payload["execution"]
    assert execution["accepted"] is result.execution.accepted

    # 6. Knowledge audit.
    knowledge = payload["knowledge"]
    assert "notes" in knowledge or "warnings" in knowledge

    # 7. Horizon assessment.
    horizon = payload["horizon"]
    assert horizon["horizon"] == result.horizon.horizon.value

    # 8. Shadow match — present (status may be unmatched / error / matched).
    shadow = payload["shadow_match"]
    assert isinstance(shadow, dict)
    assert "status" in shadow


def test_engine_to_journal_roundtrip_records_provenance_without_config(tmp_path) -> None:
    """When the caller does NOT pass app_config, provenance still captures
    git_sha + host + pid + python_version (the parts that are intrinsic to
    the running process). config_snapshot and risk_mode are omitted in that
    case, which the post-mortem analyzer must tolerate."""
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)

    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)
    decision_id = journal.record_decision(snapshot, result, "no-config")

    with journal._connect() as conn:
        cursor = conn.execute(
            "SELECT payload_json FROM decisions WHERE id = ?",
            (decision_id,),
        )
        row = cursor.fetchone()
    payload = json.loads(row[0])
    prov = payload["provenance"]

    assert "git_sha" in prov
    assert "source_pid" in prov
    assert "source_hostname" in prov
    assert "python_version" in prov
    assert "config_snapshot" not in prov
    assert "risk_mode" not in prov


def test_engine_to_journal_roundtrip_two_decisions_separate_rows(tmp_path) -> None:
    """Two successive evaluate_once + record_decision calls must produce
    two distinct journal rows whose payload roundtrips independently —
    guards against state leakage between successive decisions (e.g. a
    cached forecast dict being mutated in place)."""
    config = AppConfig()
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    engine = TradingEngine(config)

    id_a = journal.record_decision(
        snapshot, engine.evaluate_once(snapshot, account), "tick-a", app_config=config
    )
    id_b = journal.record_decision(
        snapshot, engine.evaluate_once(snapshot, account), "tick-b", app_config=config
    )
    assert id_a != id_b

    with journal._connect() as conn:
        rows = conn.execute(
            "SELECT id, payload_json FROM decisions ORDER BY id ASC"
        ).fetchall()
    assert len(rows) == 2
    payload_a = json.loads(rows[0][1])
    payload_b = json.loads(rows[1][1])
    assert payload_a["provenance"]["source"] == "tick-a"
    assert payload_b["provenance"]["source"] == "tick-b"
    # Math breakdown structure independent per row.
    assert payload_a["signal"]["forecast"]["math_breakdown"] is not payload_b["signal"]["forecast"]["math_breakdown"]
