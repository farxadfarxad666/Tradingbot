from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from xauusd_system.config import AppConfig
from xauusd_system.models import AccountState
from xauusd_system.trader_loop import AutonomousTraderLoop, TraderLoopConfig, _OrderSendLock


def test_order_send_lock_blocks_second_sender_and_releases(tmp_path) -> None:
    path = tmp_path / "order_send.lock"
    first = _OrderSendLock(path, stale_seconds=30)
    second = _OrderSendLock(path, stale_seconds=30)

    assert first.acquire() is True
    assert second.acquire() is False

    first.release()
    assert second.acquire() is True
    second.release()


def test_order_send_lock_reclaims_stale_lock(tmp_path) -> None:
    path = tmp_path / "order_send.lock"
    path.write_text(
        json.dumps({"pid": 123, "created_at": (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()}),
        encoding="utf-8",
    )

    lock = _OrderSendLock(path, stale_seconds=30)

    assert lock.acquire() is True
    lock.release()


def test_live_safety_blocks_dangerous_real_account_risk(monkeypatch) -> None:
    alerts = []
    monkeypatch.setattr("xauusd_system.trader_loop.append_runtime_alert", lambda *args, **kwargs: alerts.append((args, kwargs)))
    config = AppConfig(
        risk=replace(
            AppConfig().risk,
            require_demo_account=False,
            risk_per_trade_pct=10.0,
            max_daily_loss_pct=50.0,
        )
    )
    loop = AutonomousTraderLoop(app_config=config, loop_config=TraderLoopConfig())

    result = loop._hard_risk_cap_guard(AccountState(balance=1000.0, equity=1000.0, is_demo=False))

    assert result is not None
    assert result.accepted is False
    assert "live safety guard" in result.message
    assert alerts


def test_live_quality_gate_blocks_negative_broker_reconciliation(monkeypatch) -> None:
    alerts = []
    monkeypatch.setattr("xauusd_system.trader_loop.append_runtime_alert", lambda *args, **kwargs: alerts.append((args, kwargs)))
    loop = AutonomousTraderLoop(loop_config=TraderLoopConfig(min_live_quality_sample=3))

    class FakeJournal:
        def broker_reconciliation(self):
            return {
                "orphan_entry_count": 0,
                "closed_positions": 5,
                "winrate_closed_pct": 20.0,
                "avg_closed_pnl": -2.5,
            }

    loop.journal = FakeJournal()

    result = loop._live_quality_guard()

    assert result is not None
    assert result.accepted is False
    assert "broker live quality gate blocked order" in result.message
    assert alerts


def test_live_quality_gate_blocks_orphan_broker_entries(monkeypatch) -> None:
    alerts = []
    monkeypatch.setattr("xauusd_system.trader_loop.append_runtime_alert", lambda *args, **kwargs: alerts.append((args, kwargs)))
    loop = AutonomousTraderLoop(loop_config=TraderLoopConfig(min_live_quality_sample=3))

    class FakeJournal:
        def broker_reconciliation(self):
            return {"orphan_entry_count": 2, "orphan_pnl": -50.0, "closed_positions": 5}

    loop.journal = FakeJournal()

    result = loop._live_quality_guard()

    assert result is not None
    assert result.accepted is False
    assert "strict bot entries have no journal decision" in result.message
    assert alerts
