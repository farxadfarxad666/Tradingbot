from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from xauusd_system.config import AppConfig
from xauusd_system.core.engine import TradingEngine
from xauusd_system.data.mock_market import MockMarketData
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


def test_order_send_lock_release_does_not_delete_new_owner(tmp_path) -> None:
    path = tmp_path / "order_send.lock"
    first = _OrderSendLock(path, stale_seconds=1)
    second = _OrderSendLock(path, stale_seconds=1)

    assert first.acquire() is True
    stale_payload = json.loads(path.read_text(encoding="utf-8"))
    stale_payload["created_at"] = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    path.write_text(json.dumps(stale_payload), encoding="utf-8")
    assert second.acquire() is True

    first.release()
    assert path.exists()

    second.release()
    assert not path.exists()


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


def test_profit_lab_veto_disabled_by_default() -> None:
    """When require_profit_lab_promotion=False (default), no veto fires."""
    loop = AutonomousTraderLoop()
    assert loop.app_config.risk.require_profit_lab_promotion is False
    assert loop._profit_lab_promotion_guard() is None


def test_profit_lab_veto_blocks_when_no_promoted_candidates(tmp_path, monkeypatch) -> None:
    """When the artifact has promote_count=0, the gate must reject live entries."""
    artifact_dir = tmp_path.resolve() / "artifacts"
    artifact_dir.mkdir()
    artifact = artifact_dir / "profit_lab.json"
    artifact.write_text(
        json.dumps({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "promote_count": 0,
            "tested_candidate_count": 40,
            "global_candidate_count": 258,
        }),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: None,
    )
    config = AppConfig(
        risk=replace(
            AppConfig().risk,
            require_profit_lab_promotion=True,
            profit_lab_max_age_hours=0,  # ignore freshness for this test
        ),
    )
    loop = AutonomousTraderLoop(app_config=config)
    result = loop._profit_lab_promotion_guard()
    assert result is not None
    assert result.accepted is False
    assert "profit lab veto" in result.message
    assert "0 promoted candidates" in result.message


def test_profit_lab_veto_allows_when_promoted_candidates_exist(tmp_path, monkeypatch) -> None:
    """promote_count >= 1 means the gate passes."""
    artifact_dir = tmp_path.resolve() / "artifacts"
    artifact_dir.mkdir()
    artifact = artifact_dir / "profit_lab.json"
    artifact.write_text(
        json.dumps({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "promote_count": 2,
            "tested_candidate_count": 40,
        }),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    config = AppConfig(
        risk=replace(
            AppConfig().risk,
            require_profit_lab_promotion=True,
            profit_lab_max_age_hours=0,
        ),
    )
    loop = AutonomousTraderLoop(app_config=config)
    assert loop._profit_lab_promotion_guard() is None


def test_profit_lab_veto_blocks_when_artifact_missing(tmp_path, monkeypatch) -> None:
    """If artifact is missing, fail closed (no proof = no live)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: None,
    )
    config = AppConfig(
        risk=replace(
            AppConfig().risk,
            require_profit_lab_promotion=True,
        ),
    )
    loop = AutonomousTraderLoop(app_config=config)
    result = loop._profit_lab_promotion_guard()
    assert result is not None
    assert "missing" in result.message


def test_status_verdict_returns_blockers_when_supervisor_missing(tmp_path, monkeypatch) -> None:
    """Smoke test for /status/verdict — no supervisor file ⇒ at least one blocker."""
    monkeypatch.chdir(tmp_path)
    # Reload server module under a clean cwd so its module-level paths point here
    import importlib
    import xauusd_system.api.server as server_mod
    importlib.reload(server_mod)
    verdict = server_mod.status_verdict()
    assert verdict["can_open_live_orders_now"] is False
    assert any("supervisor" in b for b in verdict["blockers"])
    assert "summary" in verdict
    assert "active_caps" in verdict


def test_profit_lab_veto_blocks_when_stale_report(tmp_path, monkeypatch) -> None:
    """Artifact older than profit_lab_max_age_hours must fail the gate."""
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    artifact = artifact_dir / "profit_lab.json"
    stale_ts = (datetime.now(timezone.utc) - timedelta(hours=200)).isoformat()
    artifact.write_text(
        json.dumps({
            "generated_at": stale_ts,
            "promote_count": 5,
        }),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: None,
    )
    config = AppConfig(
        risk=replace(
            AppConfig().risk,
            require_profit_lab_promotion=True,
            profit_lab_max_age_hours=168,
        ),
    )
    loop = AutonomousTraderLoop(app_config=config)
    result = loop._profit_lab_promotion_guard()
    assert result is not None
    assert "stale" in result.message


def test_promotion_audit_records_shadow_setup_without_enforcing(tmp_path, monkeypatch) -> None:
    """Runtime decisions keep promotion evidence even when live enforcement is off."""
    monkeypatch.chdir(tmp_path)
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)
    setup_id = result.signal.forecast["setup_identity"]["setup_id"]
    artifact_dir = tmp_path.resolve() / "artifacts"
    artifact_dir.mkdir()
    (artifact_dir / "promotion_gate.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "contract_version": "promotion-gate.v1",
                "summary": {"shadow_count": 1, "live_allowed_count": 0},
                "setups": [
                    {
                        "setup_id": setup_id,
                        "status": "shadow",
                        "promotion_allowed_live": False,
                        "risk_tier": "shadow_only_no_live_risk",
                        "rationale": "strict pass, needs shadow outcomes",
                        "blockers": [],
                        "warnings": ["shadow_live_outcomes_missing"],
                        "strategy_lab_verdict": "shadow",
                        "strategy_lab_rationale": "candidate passed strict report-only gate",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    audited = AutonomousTraderLoop()._with_promotion_audit(result)
    audit = audited.signal.forecast["promotion_audit"]

    assert audit["enforced"] is False
    assert audit["setup_id"] == setup_id
    assert audit["status"] == "shadow"
    assert audit["promotion_allowed_live"] is False
    assert audit["warnings"] == ["shadow_live_outcomes_missing"]
    assert audit["artifact"]["status"] == "loaded"


def test_promotion_audit_records_missing_artifact(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    snapshot = MockMarketData().snapshot()
    account = AccountState(balance=10_000.0, equity=10_000.0)
    result = TradingEngine(AppConfig()).evaluate_once(snapshot, account)

    audited = AutonomousTraderLoop()._with_promotion_audit(result)
    audit = audited.signal.forecast["promotion_audit"]

    assert audit["status"] == "missing"
    assert audit["artifact"]["exists"] is False
    assert "promotion_gate.json missing" in audit["rationale"]


def test_trader_loop_writes_heartbeat_on_success_path(tmp_path) -> None:
    """trader_loop._write_heartbeat must produce a valid status file the
    supervisor watchdog can read to detect a hung-but-pid-alive trader.
    """
    status_path = tmp_path / "trader_long_status.json"
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(status_path=str(status_path)),
    )

    loop._write_heartbeat(
        last_decision_id=42,
        last_action="SELL",
        last_signal_score=-81.5,
        last_risk_allowed=False,
        last_execution_accepted=False,
    )

    assert status_path.exists()
    payload = json.loads(status_path.read_text(encoding="utf-8"))
    assert payload["pid"] > 0
    assert payload["symbol"] == "GOLD"
    assert payload["horizon"] == "LONG"
    assert payload["last_decision_id"] == 42
    assert payload["last_action"] == "SELL"
    assert payload["last_signal_score"] == -81.5
    assert payload["last_risk_allowed"] is False
    assert payload["last_execution_accepted"] is False
    assert payload["last_error"] is None
    assert payload["run_count"] == 1
    # updated_at is a valid ISO-8601 timestamp.
    assert "T" in payload["updated_at"]
    assert payload["updated_at"].endswith("+00:00")


def test_trader_loop_writes_heartbeat_with_last_error(tmp_path) -> None:
    """Failure-path heartbeat must record the error so supervisor can detect
    a crash-looping trader without it being silently restarted forever."""
    status_path = tmp_path / "trader_short_status.json"
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(status_path=str(status_path)),
    )

    loop._write_heartbeat(last_error="RuntimeError: MT5 hung")

    payload = json.loads(status_path.read_text(encoding="utf-8"))
    assert payload["last_error"] == "RuntimeError: MT5 hung"
    assert payload["last_decision_id"] is None


def test_trader_loop_skips_heartbeat_when_status_path_empty(tmp_path) -> None:
    """An empty status_path disables heartbeat writes so unit/integration
    tests can instantiate the loop without producing runtime files."""
    loop = AutonomousTraderLoop(loop_config=TraderLoopConfig(status_path=""))

    loop._write_heartbeat(last_decision_id=1, last_action="BUY")

    assert list(tmp_path.iterdir()) == []


def test_trader_loop_emits_autotrading_alert_on_transition(monkeypatch) -> None:
    """First tick that observes AutoTrading off must fire a runtime alert.
    Without this the operator only discovers the off-state on the next
    order_send rejection — which during quiet periods could be hours."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    account_off = AccountState(balance=10_000.0, equity=10_000.0, terminal_trade_allowed=False)

    loop._monitor_terminal_trade_allowed(account_off)

    assert len(alerts) == 1
    args, kwargs = alerts[0]
    assert args[0] == "autotrading_disabled"
    assert "AutoTrading is disabled" in args[1]
    assert kwargs["severity"] == "warning"


def test_trader_loop_autotrading_alert_not_duplicated_each_tick(monkeypatch) -> None:
    """Once AutoTrading is observed off, the alert must not re-fire on every
    subsequent tick — only on transitions or after a 1h cooldown."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    off = AccountState(balance=10_000.0, equity=10_000.0, terminal_trade_allowed=False)

    loop._monitor_terminal_trade_allowed(off)
    loop._monitor_terminal_trade_allowed(off)
    loop._monitor_terminal_trade_allowed(off)

    assert len(alerts) == 1


def test_trader_loop_emits_restoration_alert(monkeypatch) -> None:
    """When AutoTrading flips back to on, surface an info alert so the
    operator sees the system can trade again."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    off = AccountState(balance=10_000.0, equity=10_000.0, terminal_trade_allowed=False)
    on = AccountState(balance=10_000.0, equity=10_000.0, terminal_trade_allowed=True)

    loop._monitor_terminal_trade_allowed(off)
    loop._monitor_terminal_trade_allowed(on)

    assert len(alerts) == 2
    assert alerts[0][0][0] == "autotrading_disabled"
    assert alerts[1][0][0] == "autotrading_restored"
    assert alerts[1][1]["severity"] == "info"


def test_trader_loop_no_alert_when_autotrading_always_on(monkeypatch) -> None:
    """Steady-state on must produce zero alerts."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    on = AccountState(balance=10_000.0, equity=10_000.0, terminal_trade_allowed=True)

    loop._monitor_terminal_trade_allowed(on)
    loop._monitor_terminal_trade_allowed(on)

    assert alerts == []


def test_trader_loop_alerts_on_bot_position_unprotected(monkeypatch) -> None:
    """A bot-owned position that lost its SL (manual remove, MT5 modify
    failure, etc.) is excluded from _is_bot_managed_position and becomes
    invisible to risk + emergency-close. Surface a runtime alert so the
    operator can restore the SL or close the position before it bleeds."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    account = AccountState(balance=10_000.0, equity=10_000.0, bot_positions_unprotected=2)

    loop._monitor_bot_positions_unprotected(account)

    assert len(alerts) == 1
    args, kwargs = alerts[0]
    assert args[0] == "bot_position_unprotected"
    assert "2 bot-owned position" in args[1]
    assert kwargs["severity"] == "warning"
    assert kwargs["count"] == 2


def test_trader_loop_bot_orphan_alert_not_spammed(monkeypatch) -> None:
    """Persistent unprotected count must not re-alert on every tick."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    account = AccountState(balance=10_000.0, equity=10_000.0, bot_positions_unprotected=1)

    loop._monitor_bot_positions_unprotected(account)
    loop._monitor_bot_positions_unprotected(account)
    loop._monitor_bot_positions_unprotected(account)

    assert len(alerts) == 1


def test_trader_loop_bot_orphan_re_alerts_on_count_change(monkeypatch) -> None:
    """When the count changes (e.g. another position lost its SL), re-alert
    so the operator sees the new scope."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()

    loop._monitor_bot_positions_unprotected(
        AccountState(balance=10_000.0, equity=10_000.0, bot_positions_unprotected=1)
    )
    loop._monitor_bot_positions_unprotected(
        AccountState(balance=10_000.0, equity=10_000.0, bot_positions_unprotected=3)
    )

    assert len(alerts) == 2
    assert alerts[1][1]["count"] == 3


def test_trader_loop_bot_orphan_restoration_alert(monkeypatch) -> None:
    """When the unprotected count returns to zero, emit an info alert."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()

    loop._monitor_bot_positions_unprotected(
        AccountState(balance=10_000.0, equity=10_000.0, bot_positions_unprotected=2)
    )
    loop._monitor_bot_positions_unprotected(
        AccountState(balance=10_000.0, equity=10_000.0, bot_positions_unprotected=0)
    )

    assert len(alerts) == 2
    assert alerts[1][0][0] == "bot_position_protection_restored"
    assert alerts[1][1]["severity"] == "info"


def test_trader_loop_no_orphan_alert_when_zero(monkeypatch) -> None:
    """Steady-state zero must produce no alerts."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()

    loop._monitor_bot_positions_unprotected(
        AccountState(balance=10_000.0, equity=10_000.0, bot_positions_unprotected=0)
    )
    loop._monitor_bot_positions_unprotected(
        AccountState(balance=10_000.0, equity=10_000.0, bot_positions_unprotected=0)
    )

    assert alerts == []


def _ai_decision(provider: str) -> dict:
    """Build a minimal AgentDecision-like object for the AI monitor test."""
    from types import SimpleNamespace
    return SimpleNamespace(agent="ai_technical", metadata={"provider": provider})


def _result_with_ai(providers: list[str]):
    """Build a minimal EngineResult-like object with the given AI providers."""
    from types import SimpleNamespace
    decisions = [_ai_decision(p) for p in providers]
    return SimpleNamespace(signal=SimpleNamespace(agent_decisions=decisions))


def test_trader_loop_alerts_when_ai_failure_rate_exceeds_threshold(monkeypatch) -> None:
    """When >30% of AI provider tags in the 1h window are error/mock and
    we have at least 10 samples, fire a degraded alert. This protects
    against the silent NEUTRAL fallback when OpenAI is rate-limited."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(
            enable_ai=True,
            ai_failure_rate_alert_pct=30.0,
            ai_failure_rate_min_samples=4,
        )
    )

    # 3 success + 3 error in the same tick → 50% failure, exceeds 30%.
    loop._monitor_ai_provider_health(_result_with_ai(["openai", "openai", "openai"]))
    loop._monitor_ai_provider_health(_result_with_ai(["error", "error", "mock"]))

    assert len(alerts) == 1
    args, kwargs = alerts[0]
    assert args[0] == "ai_provider_degraded"
    assert kwargs["failure_pct"] >= 30.0
    assert kwargs["samples"] == 6


def test_trader_loop_no_ai_alert_below_min_samples(monkeypatch) -> None:
    """A burst of failures shorter than min_samples must not trigger early."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(
            enable_ai=True,
            ai_failure_rate_alert_pct=30.0,
            ai_failure_rate_min_samples=20,
        )
    )

    # 100% failure but only 3 samples — should not alert yet.
    loop._monitor_ai_provider_health(_result_with_ai(["error", "error", "error"]))

    assert alerts == []


def test_trader_loop_no_ai_alert_when_disabled(monkeypatch) -> None:
    """When enable_ai=False, the monitor is a no-op even with failures."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop(loop_config=TraderLoopConfig(enable_ai=False))

    for _ in range(20):
        loop._monitor_ai_provider_health(_result_with_ai(["error", "error", "error"]))

    assert alerts == []


def test_trader_loop_ai_alert_not_spammed_in_same_window(monkeypatch) -> None:
    """Repeated ticks within the degradation window must not re-fire."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(
            enable_ai=True,
            ai_failure_rate_alert_pct=30.0,
            ai_failure_rate_min_samples=3,
        )
    )

    for _ in range(5):
        loop._monitor_ai_provider_health(_result_with_ai(["error", "error", "error"]))

    assert len(alerts) == 1


def test_trader_loop_alerts_immediately_on_mock_provider_fallback(monkeypatch) -> None:
    """Even a single AI agent downgrading to MockLLMProvider must fire an
    alert on the first observation — the rolling 30% threshold misses
    a steady startup-time fallback because the rate never spikes."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(enable_ai=True, ai_failure_rate_min_samples=100),
    )

    loop._monitor_ai_provider_health(_result_with_ai(["openai", "openai", "mock"]))

    kinds = [args[0] for args, _ in alerts]
    assert "ai_provider_mock_fallback" in kinds
    payload = next(a for a in alerts if a[0][0] == "ai_provider_mock_fallback")
    assert "ai_technical" in payload[1]["agents"]


def test_trader_loop_mock_provider_alert_fires_once_per_process(monkeypatch) -> None:
    """Subsequent ticks with the same mock state must not re-alert."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(enable_ai=True, ai_failure_rate_min_samples=100),
    )

    for _ in range(5):
        loop._monitor_ai_provider_health(_result_with_ai(["mock", "mock", "mock"]))

    mock_alerts = [a for a in alerts if a[0][0] == "ai_provider_mock_fallback"]
    assert len(mock_alerts) == 1


def test_trader_loop_account_read_failure_alert_on_first_exception(monkeypatch) -> None:
    """_account_state's exception handler returned a safe default AccountState
    silently, which masked AutoTrading-off and bot-orphan detection. Emit a
    runtime alert on the first failure transition so the operator knows the
    MT5 connection is gone before discovering it via a missed-trade post-mortem."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )

    class _BrokenReader:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("MT5 not connected")

        def __enter__(self):  # pragma: no cover - never reached
            return self

        def __exit__(self, *args):  # pragma: no cover - never reached
            return None

    monkeypatch.setattr("xauusd_system.trader_loop.MT5AccountReader", _BrokenReader)
    loop = AutonomousTraderLoop()

    state = loop._account_state()

    # The fallback state still arrives (so callers can keep running) but the
    # alert must fire so the silent-mask is no longer silent.
    assert state.balance > 0
    failure_alerts = [a for a in alerts if a[0][0] == "mt5_account_read_failed"]
    assert len(failure_alerts) == 1
    assert failure_alerts[0][1]["error_type"] == "RuntimeError"
    assert failure_alerts[0][1]["consecutive_failures"] == 1


def test_trader_loop_account_read_failure_not_spammed(monkeypatch) -> None:
    """Subsequent failures within the 1h cooldown must not re-alert, but the
    consecutive failure counter still advances so a post-mortem can size the
    outage."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )

    class _BrokenReader:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("still down")

        def __enter__(self):  # pragma: no cover
            return self

        def __exit__(self, *args):  # pragma: no cover
            return None

    monkeypatch.setattr("xauusd_system.trader_loop.MT5AccountReader", _BrokenReader)
    loop = AutonomousTraderLoop()

    for _ in range(4):
        loop._account_state()

    failure_alerts = [a for a in alerts if a[0][0] == "mt5_account_read_failed"]
    assert len(failure_alerts) == 1
    assert loop._account_read_failure_count == 4


def test_trader_loop_account_read_recovery_alert(monkeypatch) -> None:
    """When a successful read follows a failure, emit a one-shot recovery
    alert so the operator knows the connection is back."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )

    state_counter = {"call": 0}

    class _FlakyReader:
        def __init__(self, *args, **kwargs):
            state_counter["call"] += 1
            if state_counter["call"] == 1:
                raise RuntimeError("transient")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def account_state(self):
            return AccountState(balance=5000.0, equity=5000.0)

    monkeypatch.setattr("xauusd_system.trader_loop.MT5AccountReader", _FlakyReader)
    loop = AutonomousTraderLoop()

    loop._account_state()  # fails -> alert
    loop._account_state()  # succeeds -> recovery alert

    kinds = [args[0] for args, _ in alerts]
    assert "mt5_account_read_failed" in kinds
    assert "mt5_account_read_recovered" in kinds


def test_trader_loop_no_mock_alert_when_all_openai(monkeypatch) -> None:
    """Steady-state openai across all agents must not fire mock-fallback alert."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(enable_ai=True),
    )

    loop._monitor_ai_provider_health(_result_with_ai(["openai", "openai", "openai"]))

    mock_alerts = [a for a in alerts if a[0][0] == "ai_provider_mock_fallback"]
    assert mock_alerts == []


def test_trader_loop_ai_recovery_alert(monkeypatch) -> None:
    """When failure rate drops below threshold/2 after a degraded period,
    fire a recovery alert so the operator sees the system is healthy again."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(
            enable_ai=True,
            ai_failure_rate_alert_pct=30.0,
            ai_failure_rate_min_samples=3,
        )
    )

    # 100% failure for 4 ticks (12 samples) → degraded.
    for _ in range(4):
        loop._monitor_ai_provider_health(_result_with_ai(["error", "error", "error"]))
    # Then 100 successes — failure_pct drops to 12/112 = 10.7% < 15% (threshold/2).
    for _ in range(100):
        loop._monitor_ai_provider_health(_result_with_ai(["openai", "openai", "openai"]))

    kinds = [args[0] for args, _ in alerts]
    assert "ai_provider_degraded" in kinds
    assert "ai_provider_recovered" in kinds


def test_check_per_job_staleness_emits_advisory_alert(monkeypatch) -> None:
    """A non-critical monitor job (fundamentals, political_news, political)
    that hasn't run in > 3 × its scheduled interval emits an advisory alert
    but does NOT block live execution. Without this, a silently broken
    advisory job leaves ok=True forever and the bot trades on cached data."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    now = datetime.now(timezone.utc)
    schedule = {"fundamentals_seconds": 3600}
    jobs = {
        "fundamentals": {
            "last_run": (now - timedelta(hours=4)).isoformat(),
            "ok": True,
        }
    }

    stale_critical = loop._check_per_job_staleness(jobs, schedule)

    assert stale_critical == []  # fundamentals is advisory, not critical
    assert len(alerts) == 1
    args, kwargs = alerts[0]
    assert args[0] == "monitor_job_stale_advisory"
    assert "fundamentals" in args[1]
    assert kwargs["severity"] == "info"
    assert kwargs["critical"] is False


def test_check_per_job_staleness_returns_critical_jobs_for_blocking(monkeypatch) -> None:
    """A critical monitor job (prices, calendar, db_import) that goes stale
    must be returned so the caller can block live execution."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    now = datetime.now(timezone.utc)
    schedule = {"calendar_seconds": 300}
    jobs = {
        "calendar": {
            "last_run": (now - timedelta(hours=2)).isoformat(),
            "ok": True,
        }
    }

    stale_critical = loop._check_per_job_staleness(jobs, schedule)

    assert "calendar" in stale_critical
    assert len(alerts) == 1
    args, kwargs = alerts[0]
    assert args[0] == "monitor_job_stale_critical"
    assert kwargs["severity"] == "warning"
    assert kwargs["critical"] is True


def test_check_per_job_staleness_fresh_jobs_silent(monkeypatch) -> None:
    """Jobs running within tolerance produce no alerts and no blocks."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    now = datetime.now(timezone.utc)
    schedule = {"fundamentals_seconds": 3600, "calendar_seconds": 300}
    jobs = {
        "fundamentals": {
            "last_run": (now - timedelta(minutes=30)).isoformat(),
            "ok": True,
        },
        "calendar": {
            "last_run": (now - timedelta(seconds=120)).isoformat(),
            "ok": True,
        },
    }

    stale_critical = loop._check_per_job_staleness(jobs, schedule)

    assert stale_critical == []
    assert alerts == []


def test_check_per_job_staleness_recovery_alert(monkeypatch) -> None:
    """When a previously-stale job becomes fresh again, emit a recovery alert
    so the operator knows the situation is resolved."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    now = datetime.now(timezone.utc)
    schedule = {"fundamentals_seconds": 3600}

    # Step 1: stale
    loop._check_per_job_staleness(
        {"fundamentals": {"last_run": (now - timedelta(hours=4)).isoformat(), "ok": True}},
        schedule,
    )
    # Step 2: fresh again
    loop._check_per_job_staleness(
        {"fundamentals": {"last_run": (now - timedelta(minutes=10)).isoformat(), "ok": True}},
        schedule,
    )

    kinds = [args[0] for args, _ in alerts]
    assert "monitor_job_stale_advisory" in kinds
    assert "monitor_job_recovered" in kinds


def test_check_per_job_staleness_no_double_alert(monkeypatch) -> None:
    """A persistently stale job must not re-alert on every poll."""
    alerts: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        "xauusd_system.trader_loop.append_runtime_alert",
        lambda *args, **kwargs: alerts.append((args, kwargs)),
    )
    loop = AutonomousTraderLoop()
    now = datetime.now(timezone.utc)
    schedule = {"fundamentals_seconds": 3600}
    jobs = {
        "fundamentals": {
            "last_run": (now - timedelta(hours=4)).isoformat(),
            "ok": True,
        }
    }

    for _ in range(5):
        loop._check_per_job_staleness(jobs, schedule)

    assert len(alerts) == 1


def test_trader_loop_heartbeat_is_atomic(tmp_path) -> None:
    """Heartbeat write must use temp + rename so supervisor never observes a
    half-written file. Verify no .tmp file is left behind after a write."""
    status_path = tmp_path / "trader_long_status.json"
    loop = AutonomousTraderLoop(
        loop_config=TraderLoopConfig(status_path=str(status_path)),
    )

    loop._write_heartbeat(last_decision_id=10)
    loop._write_heartbeat(last_decision_id=11)
    loop._write_heartbeat(last_decision_id=12)

    leftovers = [p.name for p in tmp_path.iterdir() if p.name != status_path.name]
    assert leftovers == []
    payload = json.loads(status_path.read_text(encoding="utf-8"))
    assert payload["last_decision_id"] == 12
    assert payload["run_count"] == 3
