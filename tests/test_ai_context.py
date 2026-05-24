from __future__ import annotations

from xauusd_system.ai.context import build_ai_memory_context
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.journal import TradeJournal
from xauusd_system.models import AccountState, TradingHorizon


def test_ai_memory_context_includes_account_market_and_research(tmp_path) -> None:
    context = build_ai_memory_context(
        snapshot=MockMarketData().snapshot(),
        account=AccountState(balance=1_000.0, equity=990.0, open_positions=1),
        horizon=TradingHorizon.SHORT,
        journal=TradeJournal(tmp_path / "journal.sqlite3"),
    )

    assert "AI memory context" in context
    assert "horizon=SHORT" in context
    assert "Performance/PnL statistics are intentionally suppressed" in context
    assert "account_exposure=open_risk:" in context
    assert "balance:" not in context
    assert "equity:" not in context
    assert "floating_pnl:" not in context
    assert "market=price:" in context
    assert "journal_memory=decisions:" in context
    assert "performance_metrics:suppressed" in context
    assert "research_memory=approved_long_short" in context
    assert "winrate_pct:" not in context
    assert "avg_signed_points:" not in context
    assert "return_pct:" not in context
