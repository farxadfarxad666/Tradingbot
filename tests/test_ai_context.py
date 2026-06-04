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


def test_ai_memory_context_includes_session_label(tmp_path) -> None:
    """AI context must surface the trading session — gold behaves very
    differently in the Asian range vs the London/NY overlap, and the AI
    can pattern-match that against its training data."""
    context = build_ai_memory_context(
        snapshot=MockMarketData().snapshot(),
        account=AccountState(balance=1_000.0, equity=1_000.0),
        horizon=TradingHorizon.SHORT,
        journal=TradeJournal(tmp_path / "journal.sqlite3"),
    )

    assert "session=label:" in context
    assert any(
        label in context
        for label in ("asian", "london", "ny", "london_ny_overlap", "off")
    )


def test_ai_memory_context_includes_trend_alignment(tmp_path) -> None:
    """Multi-timeframe EMA stack + ADX bucket must appear so the AI can
    judge whether a with-trend or counter-trend opinion is appropriate."""
    context = build_ai_memory_context(
        snapshot=MockMarketData().snapshot(),
        account=AccountState(balance=1_000.0, equity=1_000.0),
        horizon=TradingHorizon.SHORT,
        journal=TradeJournal(tmp_path / "journal.sqlite3"),
    )

    assert "trend_alignment=" in context
    assert "d1_ema20:" in context
    assert "h4_ema50:" in context
    assert "h1_ema50:" in context
    assert "adx_h1:" in context


def test_ai_memory_context_includes_volatility_decile(tmp_path) -> None:
    """Realised volatility decile (1-10) lets the AI know whether the
    market is unusually calm or wild right now."""
    context = build_ai_memory_context(
        snapshot=MockMarketData().snapshot(),
        account=AccountState(balance=1_000.0, equity=1_000.0),
        horizon=TradingHorizon.SHORT,
        journal=TradeJournal(tmp_path / "journal.sqlite3"),
    )

    assert "realised_vol_decile=" in context or "volatility=insufficient_data" in context


def test_ai_memory_context_includes_recent_action_character(tmp_path) -> None:
    """24-bar M15 character (ranging / drifting / trending / breakout) is
    high-signal context an AI analyst would lead with."""
    context = build_ai_memory_context(
        snapshot=MockMarketData().snapshot(),
        account=AccountState(balance=1_000.0, equity=1_000.0),
        horizon=TradingHorizon.SHORT,
        journal=TradeJournal(tmp_path / "journal.sqlite3"),
    )

    assert "recent_action=" in context


def test_ai_memory_context_still_suppresses_pnl_feedback(tmp_path) -> None:
    """Regression guard: the enrichment must not leak realised PnL, winrate,
    or signed return back to the AI. That feedback loop is the original
    reason the context was kept minimal."""
    context = build_ai_memory_context(
        snapshot=MockMarketData().snapshot(),
        account=AccountState(balance=1_000.0, equity=1_000.0, floating_pnl=-321.0),
        horizon=TradingHorizon.SHORT,
        journal=TradeJournal(tmp_path / "journal.sqlite3"),
    )

    assert "floating_pnl" not in context
    assert "realized_pnl" not in context
    assert "winrate" not in context
    assert "return_pct" not in context
    assert "balance:" not in context
    assert "equity:" not in context
    assert "-321" not in context
