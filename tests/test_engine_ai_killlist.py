"""Per-agent AI kill list (Claude audit 0.2).

ai_technical and ai_macro_political scored ~44% directional hit rate with
negative net move over 30 days — anti-signal we were paying gpt-5.4 for.
RiskConfig.disabled_ai_agents disables them by default: the engine must set
agent.enabled=False so no provider call is made and the decision carries
provider="disabled" (zero weight), while ai_fundamental still runs.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

from xauusd_system.config import AppConfig
from xauusd_system.core import engine as engine_module
from xauusd_system.core.engine import TradingEngine
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.models import AccountState, TradingHorizon


def _run(config: AppConfig, monkeypatch) -> dict[str, str]:
    # Force "market open" so the weekend skip does not mask the kill-list.
    monkeypatch.setattr(engine_module, "is_forex_open", lambda _t: True)
    market = MockMarketData()
    snapshot = market.snapshot(symbol="GOLD")
    account = AccountState(balance=10_000.0, equity=10_000.0)
    eng = TradingEngine(config)
    result = eng.evaluate_once(snapshot, account, enable_ai=True, trading_horizon=TradingHorizon.LONG)
    return {
        d.agent: (d.metadata or {}).get("provider", "")
        for d in result.signal.agent_decisions
        if d.agent.startswith("ai_")
    }


def test_default_disables_losing_ai_agents(monkeypatch) -> None:
    providers = _run(AppConfig(), monkeypatch)
    assert providers["ai_technical"] == "disabled"
    assert providers["ai_macro_political"] == "disabled"
    # ai_fundamental is kept — it actually ran (mock provider in test env).
    assert providers["ai_fundamental"] != "disabled"


def test_empty_kill_list_re_enables_all(monkeypatch) -> None:
    base = AppConfig()
    config = replace(base, risk=replace(base.risk, disabled_ai_agents=()))
    providers = _run(config, monkeypatch)
    assert providers["ai_technical"] != "disabled"
    assert providers["ai_macro_political"] != "disabled"
    assert providers["ai_fundamental"] != "disabled"
