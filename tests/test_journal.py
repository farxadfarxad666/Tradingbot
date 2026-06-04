from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from xauusd_system.config import AppConfig
from xauusd_system.core.engine import TradingEngine
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.journal import TradeJournal
from xauusd_system.models import AccountState, AgentDecision, Bias, ExecutionResult, RiskDecision, RiskLevel, TradeAction


def test_trade_journal_records_decision(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)

    journal_id = journal.record_decision(snapshot, result, "test")
    latest = journal.latest()

    assert journal_id >= 1
    assert latest[0]["symbol"] == snapshot.symbol
    assert latest[0]["source"] == "test"

    explain = journal.latest_explanations()
    assert explain[0]["id"] == journal_id
    assert "agent_votes" in explain[0]
    assert "risk_reason" in explain[0]
    assert explain[0]["forecast"]["contract_version"] == "signal-contract.v1"
    identity = explain[0]["forecast"]["setup_identity"]
    assert identity["contract_version"] == "setup-identity.v1"
    assert identity["setup_id"].startswith("setup:v1:gold:")
    assert identity["evidence_id"].startswith("evd_")
    assert "agent_cluster_summary" in identity
    assert explain[0]["provenance"]["schema_version"] == "decision-payload.v3"
    assert explain[0]["provenance"]["source"] == "test"


def test_trade_journal_summarizes_session_blocks(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    base = TradingEngine(AppConfig()).evaluate_once(snapshot, account)
    result = replace(
        base,
        risk=RiskDecision(
            allowed=False,
            action=TradeAction.SELL,
            reason="session gate blocked SELL at UTC hour 18",
            controls=["session_blocked: sell_hour_18_utc"],
        ),
        execution=ExecutionResult(False, None, "no approved trade request"),
    )

    decision_id = journal.record_decision(snapshot, result, "test")
    summary = journal.session_block_summary(now=datetime.now(timezone.utc))

    assert summary["counts"] == {"1d": 1, "7d": 1, "30d": 1}
    assert summary["blocked_by_reason"] == {"sell_hour_18_utc": 1}
    assert summary["latest"]["id"] == decision_id
    assert summary["latest"]["controls"] == ["session_blocked: sell_hour_18_utc"]


def test_trade_journal_records_execution_telemetry(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)
    result = replace(
        result,
        execution=ExecutionResult(
            accepted=True,
            order_id="728-test",
            message="order accepted",
            requested_price=2300.10,
            filled_price=2300.15,
            slippage=0.05,
            latency_ms=123,
            spread_at_send=0.5,
            order_check_retcode=0,
            order_send_retcode=10009,
            order_check_comment="Done",
            order_send_comment="Request executed",
        ),
    )

    journal_id = journal.record_decision(snapshot, result, "test")
    latest = journal.latest(include_payload=True)
    analytics = journal.execution_analytics()
    explain = journal.latest_explanations()

    assert latest[0]["id"] == journal_id
    assert latest[0]["requested_price"] == 2300.10
    assert latest[0]["filled_price"] == 2300.15
    assert latest[0]["slippage"] == 0.05
    assert latest[0]["latency_ms"] == 123
    assert latest[0]["spread_at_send"] == 0.5
    assert latest[0]["order_check_retcode"] == 0
    assert latest[0]["order_send_retcode"] == 10009
    assert latest[0]["execution_message"] == "order accepted"
    assert analytics["accepted"] == 1
    assert analytics["avg_slippage"] == 0.05
    assert analytics["order_send_retcode_counts"] == {"10009": 1}
    assert analytics["items"][0]["execution_message"] == "order accepted"
    assert explain[0]["execution"]["message"] == "order accepted"
    assert explain[0]["execution"]["filled_price"] == 2300.15


def test_trade_journal_exposes_rejected_execution_message(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)
    result = replace(
        result,
        execution=ExecutionResult(
            accepted=False,
            order_id=None,
            message="order_send exception: RuntimeError: timeout",
            requested_price=2300.10,
            latency_ms=50,
            spread_at_send=0.5,
            order_check_retcode=0,
            order_check_comment="Done",
        ),
    )

    journal.record_decision(snapshot, result, "test")
    analytics = journal.execution_analytics()

    assert analytics["rejected"] == 1
    assert analytics["items"][0]["execution_message"] == "order_send exception: RuntimeError: timeout"


def test_trade_journal_includes_planned_order_exception_without_mt5_telemetry(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)
    result = replace(
        result,
        risk=RiskDecision(
            allowed=True,
            action=TradeAction.BUY,
            reason="risk checks passed",
            lot_size=0.01,
            stop_loss=2295.0,
            take_profit=2310.0,
            risk_amount=5.0,
        ),
        execution=ExecutionResult(
            accepted=False,
            order_id=None,
            message="mt5 execution exception: RuntimeError: MT5 initialize failed",
        ),
    )

    journal.record_decision(snapshot, result, "test")
    analytics = journal.execution_analytics()

    assert analytics["total"] == 1
    assert analytics["missing_telemetry"] == 1
    assert analytics["items"][0]["execution_message"] == "mt5 execution exception: RuntimeError: MT5 initialize failed"


def test_trade_journal_execution_analytics_includes_execution_events(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")

    event_id = journal.record_execution_event(
        source="position-manager",
        symbol="GOLD",
        action="close",
        lot_size=0.01,
        execution_accepted=True,
        execution_order_id="9001",
        execution_message="ticket=1 close accepted",
        requested_price=2301.0,
        filled_price=2300.9,
        slippage=0.1,
        latency_ms=20,
        spread_at_send=0.5,
        order_send_retcode=10009,
        order_send_comment="Request executed",
    )
    analytics = journal.execution_analytics()

    assert event_id >= 1
    assert analytics["total"] == 1
    assert analytics["items"][0]["record_type"] == "execution_event"
    assert analytics["items"][0]["source"] == "position-manager"
    assert analytics["items"][0]["execution_order_id"] == "9001"


def test_trade_journal_records_outcomes(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)

    journal_id = journal.record_decision(snapshot, result, "test")
    outcome_id = journal.record_outcome(
        decision_id=journal_id,
        horizon_minutes=15,
        evaluated_at=datetime.now(timezone.utc),
        price_after=snapshot.tick.mid + 1.0,
        move_points=1.0,
        direction_correct=None,
    )
    outcomes = journal.latest_outcomes()

    assert outcome_id >= 1
    assert outcomes[0]["decision_id"] == journal_id
    assert outcomes[0]["horizon_minutes"] == 15

    stats = journal.forward_stats()
    assert stats[0]["label"] == "15m"
    assert stats[0]["total"] == 1
    assert stats[0]["directional_total"] == 0


def test_trade_journal_analytics_groups_blocks_outcomes_spread_horizon_and_score(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    base = TradingEngine(AppConfig()).evaluate_once(snapshot, account)
    blocked = replace(
        base,
        risk=RiskDecision(
            allowed=False,
            action=TradeAction.NO_TRADE,
            reason="max open positions reached",
        ),
        execution=ExecutionResult(False, None, "no approved trade request"),
    )
    accepted = replace(
        base,
        signal=replace(
            base.signal,
            action=TradeAction.SELL,
            score=-80.0,
            agent_decisions=[
                AgentDecision(
                    agent="technical",
                    symbol=snapshot.symbol,
                    bias=Bias.SELL,
                    confidence=80,
                    risk_level=RiskLevel.MEDIUM,
                    reason="test sell",
                    valid_until=snapshot.tick.time + timedelta(minutes=15),
                )
            ],
        ),
        risk=RiskDecision(
            allowed=True,
            action=TradeAction.SELL,
            reason="risk checks passed",
            lot_size=0.01,
            stop_loss=snapshot.tick.bid + 5.0,
            take_profit=snapshot.tick.bid - 5.0,
            risk_amount=5.0,
        ),
        execution=ExecutionResult(
            True,
            "order-1",
            "order accepted",
            requested_price=snapshot.tick.bid,
            filled_price=snapshot.tick.bid,
            spread_at_send=snapshot.tick.spread,
        ),
    )

    blocked_id = journal.record_decision(snapshot, blocked, "test")
    accepted_id = journal.record_decision(snapshot, accepted, "test")
    journal.record_outcome(
        decision_id=accepted_id,
        horizon_minutes=15,
        evaluated_at=datetime.now(timezone.utc),
        price_after=snapshot.tick.mid - 2.0,
        move_points=-2.0,
        direction_correct=True,
    )

    analytics = journal.journal_analytics()

    assert analytics["decision_count"] == 2
    assert analytics["blocked_count"] == 1
    assert analytics["accepted_trade_count"] == 1
    assert analytics["executed_directional_outcome_count"] == 1
    assert analytics["block_reasons"][0]["category"] == "max open positions"
    assert analytics["block_reasons"][0]["latest_id"] == blocked_id
    assert analytics["profit_loss"]["wins"] == 1
    assert analytics["executed_trade_quality"]["wins"] == 1
    assert analytics["signal_quality"]["wins"] == 1
    assert analytics["agent_scorecard"][0]["agent"] == "technical"
    assert analytics["agent_scorecard"][0]["bias"] == "SELL"
    assert analytics["agent_scorecard"][0]["wins"] == 1
    assert analytics["agent_scorecard"][0]["final_action_agree"] == 1
    assert analytics["agent_scorecard"][0]["final_action_agreement_pct"] == 100.0
    assert analytics["spread_win_loss"][0]["outcome"] == "win"
    assert analytics["horizon_performance"][0]["horizon"] == "LONG"
    assert analytics["score_performance"]
    assert analytics["deal_analytics"]["total"] == 0

    report = journal.signal_quality_report()
    assert report["accepted_trade_count"] == 1
    assert report["best_signal_horizons"][0]["horizon"] == "LONG"
    assert report["best_signal_actions"][0]["action"] == "SELL"


def test_trade_journal_records_mt5_deal_events(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    now = datetime.now(timezone.utc)
    journal.record_deal_event(
        source="test",
        ticket="deal-entry",
        order_id="order-entry",
        position_id="pos-1",
        deal_time=now,
        symbol="GOLD",
        action="BUY",
        entry="IN",
        volume=0.01,
        price=2295.0,
        profit=0.0,
        commission=0.0,
        swap=0.0,
        magic=260427,
        comment="xauusd-system",
    )
    event_id = journal.record_deal_event(
        source="test",
        ticket="deal-1",
        order_id="order-1",
        position_id="pos-1",
        deal_time=now + timedelta(minutes=5),
        symbol="GOLD",
        action="SELL",
        entry="OUT",
        volume=0.01,
        price=2300.0,
        profit=4.0,
        commission=-0.5,
        swap=0.0,
        magic=260427,
        comment="closed",
    )

    analytics = journal.deal_analytics()

    assert event_id >= 1
    assert analytics["total"] == 2
    assert analytics["net_pnl"] == 3.5
    assert analytics["wins"] == 1
    assert analytics["items"][0]["ticket"] == "deal-1"


def test_deal_analytics_defaults_to_bot_only_and_keeps_sl_exit_by_position(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    now = datetime.now(timezone.utc)
    journal.record_deal_event(
        source="test",
        ticket="bot-entry",
        order_id="order-bot",
        position_id="pos-bot",
        deal_time=now,
        symbol="GOLD",
        action="SELL",
        entry="IN",
        volume=0.01,
        price=2300.0,
        profit=0.0,
        commission=0.0,
        swap=0.0,
        magic=260427,
        comment="xauusd-system",
    )
    journal.record_deal_event(
        source="test",
        ticket="bot-sl-exit",
        order_id="order-exit",
        position_id="pos-bot",
        deal_time=now + timedelta(minutes=5),
        symbol="GOLD",
        action="BUY",
        entry="OUT",
        volume=0.01,
        price=2305.0,
        profit=-5.0,
        commission=0.0,
        swap=0.0,
        magic=0,
        comment="[sl 2305.00]",
    )
    journal.record_deal_event(
        source="test",
        ticket="manual-exit",
        order_id="order-manual",
        position_id="pos-manual",
        deal_time=now + timedelta(minutes=10),
        symbol="GOLD",
        action="BUY",
        entry="OUT",
        volume=0.01,
        price=2310.0,
        profit=-20.0,
        commission=0.0,
        swap=0.0,
        magic=0,
        comment="",
    )

    bot = journal.deal_analytics()
    all_deals = journal.deal_analytics(bot_only=False)

    assert bot["bot_only"] is True
    assert bot["total"] == 2
    assert bot["skipped_manual"] == 1
    assert bot["net_pnl"] == -5.0
    assert all_deals["total"] == 3
    assert all_deals["net_pnl"] == -25.0


def test_deal_analytics_current_only_uses_latest_mt5_sync_marker(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    now = datetime.now(timezone.utc)
    journal.record_deal_event(
        source="mt5-history-deals",
        ticket="old-entry",
        order_id="old-order",
        position_id="old-pos",
        deal_time=now,
        symbol="GOLD",
        action="BUY",
        entry="IN",
        volume=0.01,
        price=2300.0,
        profit=0.0,
        magic=260427,
        comment="xauusd-system",
        last_seen_sync_at="2026-05-18T00:00:00+00:00",
    )
    journal.record_deal_event(
        source="mt5-history-deals",
        ticket="old-exit",
        order_id="old-exit-order",
        position_id="old-pos",
        deal_time=now + timedelta(minutes=5),
        symbol="GOLD",
        action="SELL",
        entry="OUT",
        volume=0.01,
        price=2290.0,
        profit=-10.0,
        magic=0,
        comment="[sl]",
        last_seen_sync_at="2026-05-18T00:00:00+00:00",
    )
    journal.record_deal_event(
        source="mt5-history-deals",
        ticket="new-entry",
        order_id="new-order",
        position_id="new-pos",
        deal_time=now + timedelta(minutes=10),
        symbol="GOLD",
        action="SELL",
        entry="IN",
        volume=0.01,
        price=2300.0,
        profit=0.0,
        magic=260427,
        comment="xauusd-system",
        last_seen_sync_at="2026-05-19T00:00:00+00:00",
    )
    journal.record_deal_event(
        source="mt5-history-deals",
        ticket="new-exit",
        order_id="new-exit-order",
        position_id="new-pos",
        deal_time=now + timedelta(minutes=15),
        symbol="GOLD",
        action="BUY",
        entry="OUT",
        volume=0.01,
        price=2290.0,
        profit=8.0,
        magic=0,
        comment="[tp]",
        last_seen_sync_at="2026-05-19T00:00:00+00:00",
    )

    all_deals = journal.deal_analytics(current_only=False)
    current = journal.deal_analytics(current_only=True)

    assert all_deals["total"] == 4
    assert all_deals["net_pnl"] == -2.0
    assert current["total"] == 2
    assert current["net_pnl"] == 8.0
    assert current["latest_sync_seen_at"] == "2026-05-19T00:00:00+00:00"
    assert current["stale_deal_events"] == 2
    assert current["stale_net_pnl"] == -10.0


def test_deal_analytics_requires_strict_bot_entry_identity(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    now = datetime.now(timezone.utc)
    journal.record_deal_event(
        source="test",
        ticket="same-magic-manual-entry",
        order_id="order-manual-magic",
        position_id="pos-manual-magic",
        deal_time=now,
        symbol="GOLD",
        action="BUY",
        entry="IN",
        volume=0.01,
        price=2300.0,
        profit=0.0,
        magic=260427,
        comment="manual same magic",
    )
    journal.record_deal_event(
        source="test",
        ticket="comment-only-entry",
        order_id="order-comment-only",
        position_id="pos-comment-only",
        deal_time=now,
        symbol="GOLD",
        action="BUY",
        entry="IN",
        volume=0.01,
        price=2300.0,
        profit=0.0,
        magic=0,
        comment="xauusd copied",
    )
    journal.record_deal_event(
        source="test",
        ticket="strict-entry",
        order_id="order-strict",
        position_id="pos-strict",
        deal_time=now,
        symbol="GOLD",
        action="BUY",
        entry="IN",
        volume=0.01,
        price=2300.0,
        profit=0.0,
        magic=260427,
        comment="xauusd-system",
    )

    analytics = journal.deal_analytics()

    assert analytics["total"] == 1
    assert analytics["items"][0]["ticket"] == "strict-entry"


def test_broker_reconciliation_separates_matched_and_orphan_bot_entries(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    base = TradingEngine(AppConfig()).evaluate_once(snapshot, AccountState(balance=10_000.0, equity=10_000.0))
    accepted = replace(
        base,
        signal=replace(base.signal, action=TradeAction.BUY, score=90.0),
        risk=RiskDecision(
            allowed=True,
            action=TradeAction.BUY,
            reason="risk checks passed",
            lot_size=0.01,
            stop_loss=snapshot.tick.ask - 5.0,
            take_profit=snapshot.tick.ask + 5.0,
            risk_amount=5.0,
        ),
        execution=ExecutionResult(True, "order-linked", "order accepted"),
    )
    journal.record_decision(snapshot, accepted, "test")
    now = datetime.now(timezone.utc)
    for ticket, order_id, position_id, profit in (
        ("linked-entry", "order-linked", "pos-linked", 0.0),
        ("linked-exit", "exit-linked", "pos-linked", 12.0),
        ("orphan-entry", "order-orphan", "pos-orphan", 0.0),
        ("orphan-exit", "exit-orphan", "pos-orphan", -20.0),
    ):
        journal.record_deal_event(
            source="test",
            ticket=ticket,
            order_id=order_id,
            position_id=position_id,
            deal_time=now,
            symbol="GOLD",
            action="BUY" if "entry" in ticket else "SELL",
            entry="IN" if "entry" in ticket else "OUT",
            volume=0.01,
            price=2300.0,
            profit=profit,
            magic=260427 if "entry" in ticket else 0,
            comment="xauusd-system" if "entry" in ticket else "[tp/sl]",
        )

    report = journal.broker_reconciliation()

    assert report["accepted_decisions"] == 1
    assert report["strict_bot_entries"] == 2
    assert report["matched_decision_positions"] == 1
    assert report["orphan_entry_count"] == 1
    assert report["matched_decision_pnl"] == 12.0
    assert report["orphan_pnl"] == -20.0
    assert report["net_pnl"] == -8.0


def test_broker_reconciliation_can_filter_by_instance_id(tmp_path) -> None:
    db = tmp_path / "journal.sqlite3"
    snapshot = MockMarketData().snapshot()
    base = TradingEngine(AppConfig()).evaluate_once(snapshot, AccountState(balance=10_000.0, equity=10_000.0))
    accepted_a = replace(
        base,
        signal=replace(base.signal, action=TradeAction.BUY, score=90.0),
        risk=RiskDecision(allowed=True, action=TradeAction.BUY, reason="risk checks passed"),
        execution=ExecutionResult(True, "order-a", "order accepted"),
    )
    accepted_b = replace(
        base,
        signal=replace(base.signal, action=TradeAction.BUY, score=90.0),
        risk=RiskDecision(allowed=True, action=TradeAction.BUY, reason="risk checks passed"),
        execution=ExecutionResult(True, "order-b", "order accepted"),
    )
    journal_a = TradeJournal(db, instance_id="vm-a")
    journal_b = TradeJournal(db, instance_id="vm-b")
    journal_a.record_decision(snapshot, accepted_a, "test")
    journal_b.record_decision(snapshot, accepted_b, "test")
    now = datetime.now(timezone.utc)
    journal_a.record_deal_event(
        source="test",
        ticket="a-entry",
        order_id="order-a",
        position_id="pos-a",
        deal_time=now,
        symbol="GOLD",
        action="BUY",
        entry="IN",
        volume=0.01,
        price=2300.0,
        profit=0.0,
        magic=260427,
        comment="xauusd-system",
    )
    journal_b.record_deal_event(
        source="test",
        ticket="b-entry",
        order_id="order-b",
        position_id="pos-b",
        deal_time=now,
        symbol="GOLD",
        action="BUY",
        entry="IN",
        volume=0.01,
        price=2300.0,
        profit=0.0,
        magic=260427,
        comment="xauusd-system",
    )

    all_report = journal_a.broker_reconciliation()
    a_report = journal_a.broker_reconciliation(instance_id="vm-a")
    b_report = journal_a.broker_reconciliation(instance_id="vm-b")

    assert all_report["strict_bot_entries"] == 2
    assert a_report["accepted_decisions"] == 1
    assert a_report["strict_bot_entries"] == 1
    assert a_report["matched_decision_positions"] == 1
    assert b_report["accepted_decisions"] == 1
    assert b_report["strict_bot_entries"] == 1


def test_trade_journal_syncs_closed_trade_outcomes_to_decisions(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    base = TradingEngine(AppConfig()).evaluate_once(snapshot, AccountState(balance=10_000.0, equity=10_000.0))
    accepted = replace(
        base,
        signal=replace(base.signal, action=TradeAction.BUY, score=90.0),
        risk=RiskDecision(
            allowed=True,
            action=TradeAction.BUY,
            reason="risk checks passed",
            lot_size=0.01,
            stop_loss=snapshot.tick.ask - 5.0,
            take_profit=snapshot.tick.ask + 5.0,
            risk_amount=5.0,
        ),
        execution=ExecutionResult(True, "order-linked", "order accepted"),
    )
    decision_id = journal.record_decision(snapshot, accepted, "test")
    now = datetime.now(timezone.utc)
    for ticket, order_id, position_id, entry, profit, commission, comment in (
        ("linked-entry", "order-linked", "pos-linked", "IN", 0.0, -0.1, "xauusd-system"),
        ("linked-exit", "exit-linked", "pos-linked", "OUT", 12.0, -0.2, "[tp]"),
        ("orphan-entry", "order-orphan", "pos-orphan", "IN", 0.0, -0.1, "xauusd-system"),
        ("orphan-exit", "exit-orphan", "pos-orphan", "OUT", -20.0, -0.2, "[sl]"),
        ("open-entry", "order-open", "pos-open", "IN", 0.0, -0.1, "xauusd-system"),
    ):
        journal.record_deal_event(
            source="test",
            ticket=ticket,
            order_id=order_id,
            position_id=position_id,
            deal_time=now,
            symbol="GOLD",
            action="BUY" if entry == "IN" else "SELL",
            entry=entry,
            volume=0.01,
            price=2300.0,
            profit=profit,
            commission=commission,
            magic=260427 if entry == "IN" else 0,
            comment=comment,
        )

    sync = journal.sync_trade_outcomes_from_deals(symbol="GOLD")
    analytics = journal.trade_outcome_analytics(symbol="GOLD")

    assert sync["linked_closed_positions"] == 1
    assert sync["orphan_entries"] == 2
    assert sync["open_positions"] == 0
    assert analytics["total"] == 1
    assert analytics["wins"] == 1
    item = analytics["items"][0]
    assert item["decision_id"] == decision_id
    assert item["position_id"] == "pos-linked"
    assert item["entry_order_id"] == "order-linked"
    assert item["net_pnl"] == 11.7
    assert item["exit_reason"] == "take_profit"


def test_broker_reconciliation_current_only_ignores_stale_sync_positions(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    now = datetime.now(timezone.utc)
    for ticket, position_id, profit, marker in (
        ("old-entry", "old-pos", 0.0, "2026-05-18T00:00:00+00:00"),
        ("old-exit", "old-pos", -20.0, "2026-05-18T00:00:00+00:00"),
        ("new-entry", "new-pos", 0.0, "2026-05-19T00:00:00+00:00"),
        ("new-exit", "new-pos", 5.0, "2026-05-19T00:00:00+00:00"),
    ):
        journal.record_deal_event(
            source="mt5-history-deals",
            ticket=ticket,
            order_id=f"{ticket}-order",
            position_id=position_id,
            deal_time=now,
            symbol="GOLD",
            action="BUY" if "entry" in ticket else "SELL",
            entry="IN" if "entry" in ticket else "OUT",
            volume=0.01,
            price=2300.0,
            profit=profit,
            magic=260427 if "entry" in ticket else 0,
            comment="xauusd-system" if "entry" in ticket else "[tp/sl]",
            last_seen_sync_at=marker,
        )

    report = journal.broker_reconciliation(current_only=True)

    assert report["current_only"] is True
    assert report["strict_bot_entries"] == 1
    assert report["net_pnl"] == 5.0
    assert report["stale_deal_events"] == 2


def test_daily_report_keeps_bot_exit_when_entry_was_previous_day(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    entry_time = datetime(2026, 5, 10, 23, 55, tzinfo=timezone.utc)
    exit_time = datetime(2026, 5, 11, 0, 5, tzinfo=timezone.utc)
    journal.record_deal_event(
        source="test",
        ticket="bot-entry-prev-day",
        order_id="order-bot",
        position_id="overnight-bot",
        deal_time=entry_time,
        symbol="GOLD",
        action="SELL",
        entry="IN",
        volume=0.01,
        price=2300.0,
        profit=0.0,
        commission=0.0,
        swap=0.0,
        magic=260427,
        comment="xauusd-system",
    )
    journal.record_deal_event(
        source="test",
        ticket="bot-exit-next-day",
        order_id="order-exit",
        position_id="overnight-bot",
        deal_time=exit_time,
        symbol="GOLD",
        action="BUY",
        entry="OUT",
        volume=0.01,
        price=2290.0,
        profit=10.0,
        commission=0.0,
        swap=0.0,
        magic=0,
        comment="[tp 2290.00]",
    )

    report = journal.daily_report("2026-05-11")

    assert report["realized_pnl"] == 10.0
    assert report["closed_deals"] == 1
    assert report["skipped_manual_deals"] == 0


def test_trade_journal_finds_pending_outcomes(tmp_path) -> None:
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)

    journal.record_decision(snapshot, result, "test")
    pending = journal.pending_outcomes(
        horizon_minutes=15,
        now=datetime.now(timezone.utc) + timedelta(minutes=16),
    )

    assert len(pending) == 1


def test_trade_journal_records_full_provenance(tmp_path) -> None:
    """Every decision must be fully reconstructible: which code version, on
    which host/pid, with which runtime risk config, in which horizon.
    Without this, post-mortem on a losing trade has to guess which gates
    were active."""
    import json
    import os

    from xauusd_system.journal import DECISION_PAYLOAD_SCHEMA_VERSION, STRATEGY_VERSION

    journal = TradeJournal(tmp_path / "journal.sqlite3")
    config = AppConfig()
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(config).evaluate_once(snapshot, account)

    journal.record_decision(snapshot, result, "test", app_config=config)

    with journal._connect() as conn:
        cursor = conn.execute("SELECT payload_json FROM decisions ORDER BY id DESC LIMIT 1")
        row = cursor.fetchone()
    payload = json.loads(row[0])
    prov = payload["provenance"]

    assert prov["schema_version"] == DECISION_PAYLOAD_SCHEMA_VERSION
    assert prov["strategy_version"] == STRATEGY_VERSION
    assert prov["source"] == "test"
    assert prov["symbol"] == snapshot.symbol
    assert prov["source_pid"] == os.getpid()
    assert isinstance(prov["source_hostname"], str) and prov["source_hostname"]
    assert isinstance(prov["python_version"], str) and "." in prov["python_version"]
    assert isinstance(prov["git_sha"], str) and prov["git_sha"]
    assert isinstance(prov["config_snapshot"], dict)
    # config_snapshot is the full RiskConfig — key fields must round-trip.
    assert "min_signal_score" in prov["config_snapshot"]
    assert "max_open_positions" in prov["config_snapshot"]
    assert prov["risk_mode"] in {"safe", "normal", "berserk", "custom"}


def test_trade_journal_sqlite_warning_only_once_per_process(tmp_path, capsys, monkeypatch) -> None:
    """SQLite-backend warning must fire exactly once per process so it is
    visible at startup but doesn't spam each TradeJournal instantiation."""
    import xauusd_system.journal as journal_module

    monkeypatch.setattr(journal_module, "_SQLITE_PRODUCTION_WARNING_EMITTED", False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    TradeJournal(tmp_path / "a.sqlite3")
    TradeJournal(tmp_path / "b.sqlite3")
    TradeJournal(tmp_path / "c.sqlite3")

    captured = capsys.readouterr()
    assert captured.err.count("WARNING five concurrent writers") == 1


def test_trade_journal_provenance_without_app_config(tmp_path) -> None:
    """When no app_config is supplied, provenance still captures
    process / code metadata — config_snapshot and risk_mode are omitted."""
    import json

    journal = TradeJournal(tmp_path / "journal.sqlite3")
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)

    journal.record_decision(snapshot, result, "test")  # no app_config

    with journal._connect() as conn:
        cursor = conn.execute("SELECT payload_json FROM decisions ORDER BY id DESC LIMIT 1")
        row = cursor.fetchone()
    payload = json.loads(row[0])
    prov = payload["provenance"]

    assert prov["source_pid"] > 0
    assert prov["source_hostname"]
    assert "config_snapshot" not in prov
    assert "risk_mode" not in prov
