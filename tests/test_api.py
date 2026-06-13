from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from xauusd_system.api import server
from xauusd_system.api.server import app
from xauusd_system.ai.provider import LLMResult
from xauusd_system.config import AppConfig, load_runtime_app_config, save_runtime_app_config
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.journal import TradeJournal
from xauusd_system.models import PoliticalRegime, PoliticalState


client = TestClient(app)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _workspace_tmp(name: str) -> Path:
    path = Path("data/runtime/test_api") / f"{name}-{uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_business_agents_endpoints_and_ui() -> None:
    manifest = client.get("/agents/business")
    keys = client.get("/agents/keys")
    corrections = client.get("/agents/business/corrections")
    dev_prompts = client.get("/agents/business/dev-prompts")
    backlog = client.get("/agents/business/backlog")
    ui = client.get("/ui/agents")
    corrections_ui = client.get("/ui/agents/corrections")
    dev_prompts_ui = client.get("/ui/agents/dev-prompts")
    backlog_ui = client.get("/ui/agents/backlog")

    assert manifest.status_code == 200
    body = manifest.json()
    assert body["agent_count"] == 7
    assert "agent.research.pattern_miner.v1" in body["keys"]
    assert body["agents"][0]["key"]
    assert keys.status_code == 200
    assert keys.json()["status"] == "key-ready"
    assert corrections.status_code == 200
    assert corrections.json()["risk_strategy"]["spread_policy"] == "observability_only_not_trade_gate"
    assert dev_prompts.status_code == 200
    assert dev_prompts.json()["status"] == "development-prompts-ready"
    assert dev_prompts.json()["prompt_count"] >= 7
    assert "prompt" in dev_prompts.json()["prompts"][0]
    assert backlog.status_code == 200
    assert backlog.json()["status"] == "supervisor-backlog-ready"
    assert "items" in backlog.json()
    assert ui.status_code == 200
    assert "Business Agent Keys" in ui.text
    assert corrections_ui.status_code == 200
    assert "Business Corrections" in corrections_ui.text
    assert dev_prompts_ui.status_code == 200
    assert "Development Prompts" in dev_prompts_ui.text
    assert backlog_ui.status_code == 200
    assert "Supervisor Backlog" in backlog_ui.text


def test_journal_analytics_endpoint_and_ui(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(server, "_journal", TradeJournal(tmp_path / "journal.sqlite3"))
    monkeypatch.setattr(
        server,
        "build_mean_reversion_replay_report",
        lambda: {"status": "mean-reversion-replay-ready", "method": {"live_integration": "disabled"}},
    )
    monkeypatch.setattr(
        server,
        "build_agent_cluster_correlation_report",
        lambda **_: {"status": "agent-cluster-correlation-ready", "method": {"live_integration": "disabled"}},
    )
    monkeypatch.setattr(
        server,
        "build_strategy_lab_v2_report",
        lambda **_: {"status": "strategy-lab-v2-ready", "method": {"live_integration": "disabled"}},
    )
    monkeypatch.setattr(
        server,
        "build_promotion_gate_report",
        lambda **_: {"status": "promotion-gate-ready", "method": {"live_integration": "disabled"}},
    )
    monkeypatch.setattr(
        server,
        "build_forward_m1_lab_report",
        lambda **_: {"status": "forward-m1-lab-ready", "method": {"live_integration": "disabled"}},
    )
    monkeypatch.setattr(
        server,
        "build_shadow_tracker_report",
        lambda **_: {"status": "shadow-tracker-ready", "method": {"live_integration": "disabled"}},
    )

    response = client.get("/journal-analytics")
    ui = client.get("/ui/journal-analytics")
    deals = client.get("/deals/analytics")
    validation = client.get("/validation/live-vs-backtest")
    validation_ui = client.get("/ui/validation")
    mixed = client.get("/research/mixed-regime-report")
    indicators = client.get("/research/indicator-discovery")
    indicators_ui = client.get("/ui/research/indicator-discovery")
    strategy_miner = client.get("/research/strategy-miner")
    strategy_miner_ui = client.get("/ui/research/strategy-miner")
    agent_cluster = client.get("/research/agent-cluster-correlation")
    strategy_lab_v2 = client.get("/research/strategy-lab-v2")
    promotion_gate = client.get("/research/promotion-gate")
    forward_m1 = client.get("/research/forward-m1-lab")
    shadow_tracker = client.get("/research/shadow-tracker")
    mean_reversion = client.get("/research/mean-reversion-replay")
    profit_lab = client.get("/research/profit-lab")
    profit_lab_ui = client.get("/ui/research/profit-lab")

    assert response.status_code == 200
    body = response.json()
    assert "block_reasons" in body
    assert "profit_loss" in body
    assert "executed_trade_quality" in body
    assert "signal_quality" in body
    assert "agent_scorecard" in body
    assert "spread_win_loss" in body
    assert "horizon_performance" in body
    assert "score_performance" in body
    assert deals.status_code == 200
    assert "net_pnl" in deals.json()
    assert validation.status_code == 200
    assert validation.json()["status"] == "live-vs-backtest-ready"
    assert validation_ui.status_code == 200
    assert "Live vs Backtest" in validation_ui.text
    assert mixed.status_code == 200
    assert mixed.json()["status"] == "mixed-regime-report-ready"
    assert indicators.status_code == 200
    assert indicators.json()["status"] == "indicator-discovery-ready"
    assert indicators.json()["live_integrations"][0]["agent"] == "model_ranked_indicator"
    assert indicators_ui.status_code == 200
    assert "Indicator Discovery" in indicators_ui.text
    assert "Live integrations" in indicators_ui.text
    assert strategy_miner.status_code == 200
    assert strategy_miner.json()["status"] == "strategy-miner-ready"
    assert "top_candidates" in strategy_miner.json()
    assert agent_cluster.status_code == 200
    assert agent_cluster.json()["status"] == "agent-cluster-correlation-ready"
    assert agent_cluster.json()["method"]["live_integration"] == "disabled"
    assert strategy_lab_v2.status_code == 200
    assert strategy_lab_v2.json()["status"] == "strategy-lab-v2-ready"
    assert strategy_lab_v2.json()["method"]["live_integration"] == "disabled"
    assert promotion_gate.status_code == 200
    assert promotion_gate.json()["status"] == "promotion-gate-ready"
    assert promotion_gate.json()["method"]["live_integration"] == "disabled"
    assert forward_m1.status_code == 200
    assert forward_m1.json()["status"] == "forward-m1-lab-ready"
    assert forward_m1.json()["method"]["live_integration"] == "disabled"
    assert shadow_tracker.status_code == 200
    assert shadow_tracker.json()["status"] == "shadow-tracker-ready"
    assert shadow_tracker.json()["method"]["live_integration"] == "disabled"
    assert strategy_miner_ui.status_code == 200
    assert "Strategy Miner" in strategy_miner_ui.text
    assert "Self-development Queue" in strategy_miner_ui.text
    assert mean_reversion.status_code == 200
    assert mean_reversion.json()["status"] == "mean-reversion-replay-ready"
    assert mean_reversion.json()["method"]["live_integration"] == "disabled"
    assert profit_lab.status_code == 200
    assert profit_lab.json()["status"] == "profit-lab-ready"
    assert "no_trade_gates" in profit_lab.json()
    assert profit_lab_ui.status_code == 200
    assert "Profit Lab" in profit_lab_ui.text
    assert "NO_TRADE Gates" in profit_lab_ui.text
    assert ui.status_code == 200
    assert "Journal Analytics" in ui.text


def test_analyze_endpoint_returns_signal_and_risk() -> None:
    response = client.post("/analyze", json={"symbol": "GOLD", "record_journal": False})

    assert response.status_code == 200
    body = response.json()
    assert body["symbol"] == "GOLD"
    assert "signal" in body
    assert body["horizon"]["horizon"] == "LONG"
    assert "risk" in body
    assert "knowledge" in body
    assert "execution" in body
    agents = [item["agent"] for item in body["signal"]["agent_decisions"]]
    assert "model_ranked_indicator" in agents
    assert "structure_fibonacci" in agents
    assert "ai_technical" in agents
    assert "ai_fundamental" in agents
    assert "ai_macro_political" in agents


def test_all_ai_agents_can_be_enabled_with_context(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = client.post(
        "/analyze",
        json={
            "symbol": "GOLD",
            "enable_ai": True,
            "record_journal": False,
            "ai_context": "Middle East escalation and new sanctions increase safe-haven demand.",
        },
    )

    assert response.status_code == 200
    body = response.json()
    decisions = {item["agent"]: item for item in body["signal"]["agent_decisions"]}
    assert decisions["ai_technical"]["confidence"] > 0
    assert decisions["ai_fundamental"]["confidence"] > 0
    assert decisions["ai_macro_political"]["bias"] == "BUY"
    assert decisions["ai_macro_political"]["metadata"]["provider"] == "mock"


def test_api_adds_memory_context_to_ai_provider(monkeypatch, tmp_path) -> None:
    captured: list[str] = []

    class CapturingProvider:
        def complete_json(self, instructions: str, input_text: str) -> LLMResult:
            captured.append(input_text)
            return LLMResult(
                text='{"bias":"NEUTRAL","confidence":5,"risk_level":"LOW","reason":"captured"}',
                provider="test",
                model="test-model",
            )

    monkeypatch.setattr(server, "_journal", TradeJournal(tmp_path / "journal.sqlite3"))
    monkeypatch.setattr("xauusd_system.core.engine.build_llm_provider", lambda use_openai=False: CapturingProvider())

    response = client.post(
        "/analyze",
        json={
            "symbol": "GOLD",
            "enable_ai": True,
            "record_journal": False,
            "ai_context": "manual context",
        },
    )

    assert response.status_code == 200
    assert captured
    assert "manual context" in captured[0]
    assert "AI memory context" in captured[0]
    assert "journal_memory=decisions:" in captured[0]


def test_single_ai_category_can_be_enabled(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = client.post(
        "/analyze",
        json={
            "symbol": "GOLD",
            "enable_ai_fundamental": True,
            "record_journal": False,
            "ai_fundamental_context": "Dovish Fed repricing and lower real yields support gold.",
        },
    )

    assert response.status_code == 200
    decisions = {item["agent"]: item for item in response.json()["signal"]["agent_decisions"]}
    assert decisions["ai_technical"]["reason"] == "AI agent disabled"
    assert decisions["ai_fundamental"]["confidence"] > 0
    assert decisions["ai_macro_political"]["reason"] == "AI agent disabled"


def test_extreme_political_override_controls_trading_risk() -> None:
    override = client.post(
        "/political-override",
        json={
            "regime": "EXTREME",
            "safe_haven_pressure": 0.9,
            "note": "test event",
        },
    )
    assert override.status_code == 200

    response = client.post("/analyze", json={"symbol": "GOLD", "record_journal": False})
    assert response.status_code == 200
    body = response.json()
    assert body["signal"]["action"] in {"BUY", "SELL", "NO_TRADE"}
    if body["signal"]["action"] != "NO_TRADE":
        if body["risk"]["allowed"]:
            assert body["risk"]["controls"]
        else:
            assert "risk budget too small" in body["risk"]["reason"]

    client.post(
        "/political-override",
        json={"regime": "NORMAL", "safe_haven_pressure": 0.0, "note": "reset"},
    )


def test_api_cannot_enable_live_trading() -> None:
    response = client.post("/risk-config", json={"live_trading_enabled": True})

    assert response.status_code == 400


def test_risk_config_endpoint_updates_live_runtime_risk(monkeypatch) -> None:
    saved = []
    monkeypatch.setattr(server, "_config", AppConfig())
    monkeypatch.setattr(server, "save_runtime_app_config", lambda config, **kwargs: saved.append((config, kwargs)))

    response = client.post(
        "/risk-config",
        json={
            "risk_per_trade_pct": 4.0,
            "slot_risk_pct": 4.0,
            "max_total_open_risk_pct": 35.0,
            "max_open_positions": 10,
            "max_trades_per_day": 0,
            "max_trades_per_month": 0,
            "max_total_open_lot_size": 0.5,
            "max_lot_size": 0.02,
            "max_daily_loss_pct": 50.0,
            "max_floating_loss_pct": 25.0,
            "min_signal_score": 55.0,
            "atr_stop_multiplier": 1.6,
            "take_profit_r_multiple": 2.0,
            "micro_balance_mode": True,
            "micro_balance_stop_distance": 3.0,
            "reduce_lot_on_high_political_risk": 0.75,
            "block_high_impact_news": False,
            "block_high_political_risk": False,
            "require_protected_positions": True,
            "require_demo_account": False,
        },
    )

    assert response.status_code == 200
    risk = response.json()["risk"]
    assert risk["risk_per_trade_pct"] == 4.0
    assert risk["position_risk_budget_pcts"] == [4.0] * 10
    assert risk["max_total_open_risk_pct"] == 35.0
    assert risk["max_daily_loss_pct"] == 50.0
    assert risk["max_floating_loss_pct"] == 25.0
    assert risk["max_trades_per_day"] == 0
    assert risk["max_trades_per_month"] == 0
    assert risk["max_lot_size"] == 0.02
    assert risk["atr_stop_multiplier"] == 1.6
    assert risk["take_profit_r_multiple"] == 2.0
    assert risk["micro_balance_mode"] is True
    assert risk["micro_balance_stop_distance"] == 3.0
    assert risk["reduce_lot_on_high_political_risk"] == 0.75
    assert risk["block_high_impact_news"] is False
    assert risk["block_high_political_risk"] is False
    assert risk["require_protected_positions"] is True
    assert risk["require_demo_account"] is False
    assert saved
    assert saved[0][1]["risk_mode"] == "custom"


def test_risk_mode_endpoint_applies_named_profile(monkeypatch) -> None:
    saved = []
    alerts = []
    monkeypatch.setattr(server, "_config", AppConfig())
    monkeypatch.setattr(server, "save_runtime_app_config", lambda config, **kwargs: saved.append((config, kwargs)))
    monkeypatch.setattr(server, "append_runtime_alert", lambda *args, **kwargs: alerts.append((args, kwargs)))

    response = client.post("/risk-mode", json={"mode": "berserk"})

    assert response.status_code == 200
    body = response.json()
    assert body["risk_mode"] == "berserk"
    assert body["risk"]["risk_per_trade_pct"] == 2.0
    assert body["risk"]["max_daily_loss_pct"] == 8.0
    assert body["risk"]["min_signal_score"] == 90.0
    assert saved[0][1]["risk_mode"] == "berserk"
    assert alerts

    response = client.post("/risk-mode", json={"mode": "safe"})
    assert response.status_code == 200
    assert response.json()["risk_mode"] == "safe"
    assert response.json()["risk"]["risk_per_trade_pct"] == 0.5


def test_balance_risk_policy_endpoint_applies_account_sized_profile(monkeypatch) -> None:
    saved = []
    alerts = []
    monkeypatch.setattr(server, "_config", AppConfig())
    monkeypatch.setattr(server, "save_runtime_app_config", lambda config, **kwargs: saved.append((config, kwargs)))
    monkeypatch.setattr(server, "append_runtime_alert", lambda *args, **kwargs: alerts.append((args, kwargs)))

    response = client.post("/risk-balance-policy", json={"balance": 200000, "mode": "berserk"})

    assert response.status_code == 200
    body = response.json()
    assert body["balance"] == 200000
    assert body["mode"] == "berserk"
    assert body["risk"]["max_lot_size"] == 1.0
    assert body["risk"]["max_total_open_lot_size"] == 3.0
    assert body["risk"]["max_trades_per_day"] == 0
    assert body["risk"]["max_trades_per_month"] == 0
    assert saved[0][1]["risk_mode"] == "balance_200000_berserk"
    assert alerts


def test_balance_risk_policy_catalog_endpoint_lists_supported_balances(monkeypatch) -> None:
    monkeypatch.setattr(server, "_config", AppConfig())

    response = client.get("/risk-balance-policies")

    assert response.status_code == 200
    balances = {item["balance"] for item in response.json()["policies"]}
    assert balances == {200, 1000, 100000, 200000}


def test_risk_modes_endpoint_lists_active_profile(monkeypatch) -> None:
    monkeypatch.setattr(server, "_config", AppConfig())

    response = client.get("/risk-modes")

    assert response.status_code == 200
    body = response.json()
    assert body["active"] == "berserk"
    # Presets restored: safe/normal plus editable berserk.
    assert {item["name"] for item in body["modes"]} == {"safe", "normal", "berserk"}


def test_runtime_risk_config_does_not_override_live_trading_flag(tmp_path) -> None:
    path = tmp_path / "risk_config.json"
    live_config = AppConfig(risk=server.replace(AppConfig().risk, live_trading_enabled=True))

    save_runtime_app_config(live_config, path)
    saved_payload = json.loads(path.read_text(encoding="utf-8"))
    loaded = load_runtime_app_config(live_config, path)

    assert "live_trading_enabled" not in saved_payload["risk"]
    assert loaded.risk.live_trading_enabled is True


def test_risk_check_uses_request_account_risk_state(monkeypatch) -> None:
    # Exercises the portfolio risk-budget gate, which needs a tradeable signal.
    # Disable dynamic agent weighting so the mock signal does not collapse to
    # NO_TRADE off the current agent_performance artifact (sub-50% agents).
    from dataclasses import replace

    base = AppConfig()
    config = replace(base, risk=replace(base.risk, dynamic_agent_weighting_enabled=False))
    monkeypatch.setattr(server, "_config", config)

    response = client.post(
        "/risk-check",
        json={
            "symbol": "GOLD",
            "record_journal": False,
            "balance": 10_000.0,
            "equity": 10_000.0,
            "open_risk_amount": 3_500.0,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["signal_action"] != "NO_TRADE"
    assert body["risk"]["allowed"] is False
    assert "portfolio risk budget reached" in body["risk"]["reason"]


def test_risk_check_uses_request_protection_and_account_type_is_not_a_gate(monkeypatch) -> None:
    # This test exercises the SL/TP protection gate, not signal weighting.
    # Disable dynamic agent weighting so the assertion does not depend on
    # whatever agent_performance artifact happens to be on disk (with it on,
    # the mock signal collapses to NO_TRADE and the risk reason changes).
    from dataclasses import replace

    base = AppConfig()
    config = replace(base, risk=replace(base.risk, dynamic_agent_weighting_enabled=False))
    monkeypatch.setattr(server, "_config", config)

    unprotected = client.post(
        "/risk-check",
        json={
            "symbol": "GOLD",
            "record_journal": False,
            "open_positions": 1,
            "positions_without_sl_tp": 1,
        },
    )
    non_demo = client.post(
        "/risk-check",
        json={"symbol": "GOLD", "record_journal": False, "is_demo": False},
    )

    assert unprotected.status_code == 200
    assert unprotected.json()["risk"]["reason"] == "open position without SL/TP protection"
    assert non_demo.status_code == 200
    assert non_demo.json()["risk"]["allowed"] is True


def test_live_data_analysis_keeps_live_political_state(monkeypatch) -> None:
    class FakeLiveDataSource:
        def __init__(self, config):
            self.config = config

        def snapshot(self, symbol):
            snapshot = MockMarketData().snapshot(symbol=symbol)
            return server.replace(
                snapshot,
                political=PoliticalState(
                    regime=PoliticalRegime.HIGH,
                    safe_haven_pressure=0.8,
                    manual_note="fresh live political state",
                ),
            )

    monkeypatch.setattr(server, "_political_state", None)
    monkeypatch.setattr(server, "LiveDataSource", FakeLiveDataSource)

    response = client.post(
        "/analyze",
        json={"symbol": "GOLD", "use_live_data": True, "record_journal": False},
    )

    assert response.status_code == 200
    decisions = {item["agent"]: item for item in response.json()["signal"]["agent_decisions"]}
    assert decisions["political"]["metadata"]["regime"] == "HIGH"
    assert decisions["political"]["metadata"]["safe_haven_pressure"] == 0.8


def test_trader_brain_decide_endpoint() -> None:
    response = client.post(
        "/trader/decide",
        json={
            "symbol": "GOLD",
            "enable_ai": True,
            "record_journal": False,
            "ai_context": "Middle East escalation increases demand for safe-haven assets.",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["brain"] == "TraderBrain"
    assert body["api_mode"] == "paper"
    assert body["effective_order_mode"] == "paper"
    assert body["mode"] == "paper"
    assert body["horizon"]["horizon"] == "LONG"
    assert "decision" in body
    assert "risk_allowed" in body
    assert "knowledge" in body
    assert "execution" in body


def test_short_horizon_can_be_selected() -> None:
    response = client.post(
        "/trader/decide",
        json={"symbol": "GOLD", "trading_horizon": "SHORT", "record_journal": False},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["horizon"]["horizon"] == "SHORT"
    assert "SHORT mode" in " ".join(body["horizon"]["notes"])


def test_journal_latest_endpoint() -> None:
    response = client.get("/journal/latest?limit=5")

    assert response.status_code == 200
    assert "items" in response.json()


def test_daily_report_endpoint() -> None:
    response = client.get("/daily-report")

    assert response.status_code == 200
    body = response.json()
    assert "realized_pnl" in body
    assert "entry_reasons" in body


def test_execution_analytics_endpoint() -> None:
    response = client.get("/execution-analytics?limit=5")

    assert response.status_code == 200
    body = response.json()
    assert "items" in body
    assert "avg_slippage" in body
    assert "order_send_retcode_counts" in body


def test_execution_analytics_ui() -> None:
    response = client.get("/ui/execution")

    assert response.status_code == 200
    assert "Execution Analytics" in response.text
    assert "/execution-analytics" in response.text


def test_dashboard_ui_includes_risk_dashboard() -> None:
    response = client.get("/ui")

    assert response.status_code == 200
    assert "Риск и лимиты" in response.text
    assert "Почему сейчас не торгует" in response.text
    assert "Agent Scorecard" in response.text
    assert "Mixed Regime Research" in response.text
    assert "Indicator Discovery" in response.text
    assert "Live PnL / Risk / Next action" in response.text
    assert "Daily report" in response.text
    assert "Entry Conditions" in response.text
    assert "Runtime Alerts" in response.text
    assert "applyRiskMode" in response.text
    assert "applyBalanceRiskPolicy" in response.text
    assert "Balance presets" in response.text
    assert "renderRiskDashboard" in response.text
    assert "renderEntryConditions" in response.text


def test_dashboard_endpoint_exposes_explainability(monkeypatch) -> None:
    monkeypatch.setattr(
        server,
        "build_dashboard",
        lambda symbol: {
            "symbol": symbol,
            "decision_explanations": [{"id": 1, "risk_reason": "no trade signal: score=0.0"}],
            "risk_dashboard": {"block_reason": "no trade signal: score=0.0"},
            "forward_stats": [{"label": "15m", "total": 2}],
            "strategy_status": {"approved_horizons": ["LONG", "SHORT"], "research_only_horizons": ["DAY"]},
        },
    )

    response = client.get("/dashboard?symbol=GOLD")

    assert response.status_code == 200
    body = response.json()
    assert body["decision_explanations"][0]["id"] == 1
    assert body["risk_dashboard"]["block_reason"] == "no trade signal: score=0.0"
    assert body["forward_stats"][0]["label"] == "15m"
    assert body["strategy_status"]["research_only_horizons"] == ["DAY"]


def test_entry_conditions_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(
        server,
        "build_dashboard",
        lambda symbol: {
            "entry_conditions": {
                "symbol": symbol,
                "levels": {"support_m15": 4649.16, "resistance_m15": 4680.28},
                "conditions": [{"name": "score_threshold", "passed": False}],
                "setups": [{"name": "BUY breakout", "trigger": 4680.28}],
            }
        },
    )

    response = client.get("/entry-conditions?symbol=GOLD")

    assert response.status_code == 200
    body = response.json()
    assert body["symbol"] == "GOLD"
    assert body["levels"]["support_m15"] == 4649.16
    assert body["conditions"][0]["name"] == "score_threshold"


def test_entry_conditions_ui() -> None:
    response = client.get("/ui/entry-conditions")

    assert response.status_code == 200
    assert "GOLD Entry Conditions" in response.text
    assert "/entry-conditions" in response.text


def test_calendar_upcoming_endpoint() -> None:
    response = client.get("/calendar/upcoming?hours=48&currency=USD&impact=HIGH")

    assert response.status_code == 200
    assert "items" in response.json()


def test_calendar_import_endpoint() -> None:
    response = client.post(
        "/calendar/import",
        json={
            "events": [
                {
                    "time": "2026-05-08T12:30:00+00:00",
                    "currency": "USD",
                    "impact": "HIGH",
                    "event": "Nonfarm Payrolls",
                    "forecast": "125K",
                    "previous": "228K",
                    "source": "test frontend",
                }
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["imported"] == 1


def test_data_monitor_status_endpoint_reads_status_file(monkeypatch) -> None:
    tmp_path = _workspace_tmp("monitor-status")
    status_path = tmp_path / "monitor_status.json"
    status_path.write_text(
        json.dumps({"updated_at": _now_iso(), "jobs": {"db_import": {"ok": True}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(server, "MONITOR_STATUS_PATH", status_path)
    monkeypatch.setattr(server, "SUPERVISOR_STATUS_PATH", tmp_path / "missing_supervisor_status.json")

    response = client.get("/data-monitor/status")

    assert response.status_code == 200
    body = response.json()
    assert body["running"] is True
    assert body["jobs"]["db_import"]["ok"] is True


def test_status_endpoint_exposes_supervisor_live_execution(monkeypatch) -> None:
    tmp_path = _workspace_tmp("status-demo-live")
    status_path = tmp_path / "supervisor_status.json"
    status_path.write_text(
        json.dumps(
            {
                "updated_at": _now_iso(),
                "config": {"demo_live": True},
                "services": {
                    "api": {"running": True, "pid": 9},
                    "trader_long": {"running": True, "pid": 10},
                    "trader_short": {"running": True, "pid": 11},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(server, "SUPERVISOR_STATUS_PATH", status_path)
    monkeypatch.setattr(server, "_pid_is_running", lambda pid: pid in {9, 10, 11})
    monkeypatch.setattr(server, "_config", AppConfig(risk=server.replace(AppConfig().risk, require_demo_account=True)))

    response = client.get("/status")

    assert response.status_code == 200
    body = response.json()
    assert body["api_mode"] == "paper"
    assert body["supervisor_mode"] == "real_live"
    assert body["effective_order_mode"] == "real_mt5"
    assert body["mode"] == "real_mt5"
    assert body["api_live_trading_enabled"] is False
    assert body["supervisor_demo_live"] is True
    assert body["supervisor_live_execution"] is True
    assert body["effective_live_order_enabled"] is True
    assert body["live_orders_enabled"] is True
    assert body["real_account_allowed"] is True
    assert set(body["trader_services"]) == {"trader_long", "trader_short"}


def test_status_endpoint_labels_real_mt5_when_real_account_allowed(monkeypatch) -> None:
    tmp_path = _workspace_tmp("status-real-live")
    status_path = tmp_path / "supervisor_status.json"
    status_path.write_text(
        json.dumps(
            {
                "updated_at": _now_iso(),
                "config": {"demo_live": True},
                "services": {
                    "api": {"running": True, "pid": 9},
                    "trader_long": {"running": True, "pid": 10},
                    "trader_short": {"running": True, "pid": 11},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(server, "SUPERVISOR_STATUS_PATH", status_path)
    monkeypatch.setattr(server, "_pid_is_running", lambda pid: pid in {9, 10, 11})
    monkeypatch.setattr(server, "_config", AppConfig(risk=server.replace(AppConfig().risk, require_demo_account=False)))

    response = client.get("/status")

    assert response.status_code == 200
    body = response.json()
    assert body["supervisor_mode"] == "real_live"
    assert body["effective_order_mode"] == "real_mt5"
    assert body["mode"] == "real_mt5"
    assert body["live_orders_enabled"] is True
    assert body["real_account_allowed"] is True


def test_supervisor_status_endpoint_reads_status_file(monkeypatch) -> None:
    tmp_path = _workspace_tmp("supervisor-status")
    status_path = tmp_path / "supervisor_status.json"
    status_path.write_text(
        json.dumps(
            {
                "updated_at": _now_iso(),
                "services": {
                    "api": {"running": True, "pid": 20},
                    "data_monitor": {"running": True, "pid": 21},
                    "trader_long": {"running": True, "pid": 22},
                    "trader_short": {"running": True, "pid": 23},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(server, "SUPERVISOR_STATUS_PATH", status_path)
    monkeypatch.setattr(server, "_pid_is_running", lambda pid: pid in {20, 21, 22, 23})

    response = client.get("/supervisor/status")

    assert response.status_code == 200
    assert response.json()["running"] is True


def test_supervisor_status_endpoint_marks_stale_file_not_running(monkeypatch) -> None:
    tmp_path = _workspace_tmp("supervisor-stale")
    status_path = tmp_path / "supervisor_status.json"
    status_path.write_text(
        json.dumps(
            {
                "updated_at": "2026-04-27T00:00:00+00:00",
                "services": {
                    "api": {"running": True, "pid": 30},
                    "data_monitor": {"running": True, "pid": 31},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(server, "SUPERVISOR_STATUS_PATH", status_path)
    monkeypatch.setattr(server, "_pid_is_running", lambda pid: True)

    response = client.get("/supervisor/status")

    assert response.status_code == 200
    body = response.json()
    assert body["running"] is False
    assert body["fresh"] is False
