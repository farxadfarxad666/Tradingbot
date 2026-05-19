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
        def broker_reconciliation(self, **kwargs):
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


def test_live_quality_gate_blocks_recent_orphan_broker_entries(monkeypatch) -> None:
    """Block when RECENT orphans (within live_orphan_window_hours) exist."""
    from datetime import datetime, timezone
    alerts = []
    monkeypatch.setattr("xauusd_system.trader_loop.append_runtime_alert", lambda *args, **kwargs: alerts.append((args, kwargs)))
    loop = AutonomousTraderLoop(loop_config=TraderLoopConfig(min_live_quality_sample=3))

    now_iso = datetime.now(timezone.utc).isoformat()

    class FakeJournal:
        def broker_reconciliation(self, **kwargs):
            return {
                "orphan_entry_count": 2,
                "orphan_pnl": -50.0,
                "closed_positions": 5,
                "recent_orphan_entries": [
                    {"position_id": "111", "order_id": "o1", "opened_at": now_iso, "pnl": -25.0},
                    {"position_id": "222", "order_id": "o2", "opened_at": now_iso, "pnl": -25.0},
                ],
            }

    loop.journal = FakeJournal()

    result = loop._live_quality_guard()

    assert result is not None
    assert result.accepted is False
    assert "strict bot entries in last" in result.message
    assert alerts


def test_live_quality_gate_ignores_historical_orphans(monkeypatch) -> None:
    """Historical orphans (older than window_hours) don't block live."""
    from datetime import datetime, timedelta, timezone
    alerts = []
    monkeypatch.setattr("xauusd_system.trader_loop.append_runtime_alert", lambda *args, **kwargs: alerts.append((args, kwargs)))
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(min_live_quality_sample=3, live_orphan_window_hours=24)
    )

    old_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()

    class FakeJournal:
        def broker_reconciliation(self, **kwargs):
            return {
                "orphan_entry_count": 52,  # historical noise from old runs
                "orphan_pnl": -655.0,
                "closed_positions": 5,
                "recent_orphan_entries": [
                    {"position_id": "111", "order_id": "o1", "opened_at": old_iso, "pnl": -25.0},
                    {"position_id": "222", "order_id": "o2", "opened_at": old_iso, "pnl": -25.0},
                ],
                "winrate_closed_pct": 60.0,
                "avg_closed_pnl": 5.0,
            }

    loop.journal = FakeJournal()

    result = loop._live_quality_guard()

    # Historical orphans ignored; no other quality issues → no block
    assert result is None
