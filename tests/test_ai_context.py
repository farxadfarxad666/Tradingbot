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
    assert "account=balance:1000.00" in context
    assert "market=price:" in context
    assert "journal_memory=decisions:" in context
    assert "research_memory=approved_long_short" in context
