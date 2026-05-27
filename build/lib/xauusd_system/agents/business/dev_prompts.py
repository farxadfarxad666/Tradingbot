from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from xauusd_system.agents.business.corrections import build_business_corrections
from xauusd_system.config import AppConfig
from xauusd_system.journal import TradeJournal


@dataclass(frozen=True)
class DevelopmentPrompt:
    agent: str
    key: str
    priority: str
    title: str
    prompt: str
    context_sources: list[str]
    expected_code_change: str
    guardrails: list[str]


def build_business_dev_prompts(
    *,
    config: AppConfig,
    journal: TradeJournal,
    current_market: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build code-development prompts from live, journal, and research state."""

    corrections = build_business_corrections(config=config, journal=journal)
    analytics = journal.journal_analytics(limit=2_000)
    latest = journal.latest_explanations(limit=1)
    latest_item = latest[0] if latest else {}
    context = _context_summary(
        corrections=corrections,
        analytics=analytics,
        latest=latest_item,
        current_market=current_market or {},
    )
    prompts = [
        _research_prompt(context),
        _strategy_prompt(context),
        _validation_prompt(context),
        _risk_prompt(context),
        _performance_prompt(context),
        _execution_prompt(context),
        _supervisor_prompt(context),
    ]
    return {
        "status": "development-prompts-ready",
        "context": context,
        "prompt_count": len(prompts),
        "prompts": [asdict(prompt) for prompt in prompts],
    }


def _context_summary(
    *,
    corrections: dict[str, Any],
    analytics: dict[str, Any],
    latest: dict[str, Any],
    current_market: dict[str, Any],
) -> dict[str, Any]:
    research = corrections.get("research", {})
    journal = corrections.get("journal", {})
    risk_strategy = corrections.get("risk_strategy", {})
    profit_loss = analytics.get("profit_loss", {})
    return {
        "current_market": current_market,
        "latest_decision": {
            "id": latest.get("id"),
            "action": latest.get("action"),
            "score": latest.get("score"),
            "risk_reason": latest.get("risk_reason"),
            "forecast": latest.get("forecast"),
            "agent_votes": latest.get("agent_votes", []),
            "signal_reasons": latest.get("signal_reasons", []),
        },
        "journal": {
            "decision_count": journal.get("decision_count", analytics.get("decision_count", 0)),
            "blocked_count": journal.get("blocked_count", analytics.get("blocked_count", 0)),
            "accepted_trade_count": journal.get("accepted_trade_count", analytics.get("accepted_trade_count", 0)),
            "top_block_reason": journal.get("top_block_reason"),
            "winrate_pct": profit_loss.get("winrate_pct"),
            "avg_signed_points": profit_loss.get("avg_signed_points"),
        },
        "research": research,
        "risk_strategy": risk_strategy,
    }


def _base_prompt(context: dict[str, Any]) -> str:
    latest = context["latest_decision"]
    journal = context["journal"]
    research = context["research"]
    market = context["current_market"]
    risk = context["risk_strategy"]
    return (
        "You are developing the local XAUUSD trading system. "
        "Use the current live state, journal analytics, and historical artifacts below as evidence. "
        "Do not open orders, do not enable real live trading, and do not remove deterministic RiskEngine authority.\n\n"
        f"Current market: {market}\n"
        f"Latest decision: {latest}\n"
        f"Journal summary: {journal}\n"
        f"Research summary: {research}\n"
        f"Risk strategy: {risk}\n\n"
    )


def _research_prompt(context: dict[str, Any]) -> DevelopmentPrompt:
    return DevelopmentPrompt(
        agent="research_agent",
        key="agent.research.pattern_miner.v1",
        priority="high",
        title="Mine historical GOLD patterns that explain NO_TRADE zones",
        prompt=(
            _base_prompt(context)
            + "Task: inspect historical GOLD M15 data and approved LONG+SHORT artifacts. "
            "Build or improve a research module that finds recurring setups around mixed H1 structure "
            "(price above EMA50 while EMA50 remains below EMA200), then reports which follow-through patterns "
            "worked historically for BUY, SELL, and NO_TRADE. Output machine-readable artifacts that strategy code can consume."
        ),
        context_sources=["data/raw/xauusd_prices.csv", "artifacts/backtest_report_approved_long_short.json", "journal analytics"],
        expected_code_change="Research artifact generator for pattern clusters and mixed-trend outcomes.",
        guardrails=["No live order execution.", "No threshold change without backtest output.", "Keep artifacts deterministic JSON."],
    )


def _strategy_prompt(context: dict[str, Any]) -> DevelopmentPrompt:
    return DevelopmentPrompt(
        agent="strategy_agent",
        key="agent.strategy.rule_builder.v1",
        priority="high",
        title="Design a directional rule for mixed trend instead of endless score 0",
        prompt=(
            _base_prompt(context)
            + "Task: improve strategy signal logic so mixed H1 trend does not automatically collapse to score 0. "
            "Use historical pattern evidence to add a conservative breakout/pullback rule for cases where H1 EMA50 < EMA200 "
            "but price trades above EMA50 with strong ADX. The rule must produce BUY/SELL only when backtest evidence supports it; "
            "otherwise keep NO_TRADE."
        ),
        context_sources=["latest decision agent votes", "technical agent metadata", "research pattern artifacts"],
        expected_code_change="A tested strategy rule or agent enhancement for mixed-trend breakout/pullback conditions.",
        guardrails=["Preserve NO_TRADE when evidence is weak.", "Do not lower min_signal_score blindly.", "Add tests for BUY, SELL, NO_TRADE cases."],
    )


def _validation_prompt(context: dict[str, Any]) -> DevelopmentPrompt:
    return DevelopmentPrompt(
        agent="validation_agent",
        key="agent.validation.walk_forward.v1",
        priority="high",
        title="Validate new rules against forward 2026 weakness",
        prompt=(
            _base_prompt(context)
            + "Task: create validation that compares current live rules versus any proposed strategy change on train, validation, "
            "and forward 2026 slices. Reject changes that improve backtest return but worsen max drawdown, expectancy, or 2026 forward behavior."
        ),
        context_sources=["artifacts/walk_forward_approved_long_short.json", "research outputs", "tests/test_backtest.py"],
        expected_code_change="Walk-forward comparison report with pass/fail criteria for strategy changes.",
        guardrails=["No overfit-only optimization.", "Keep current approved config as baseline.", "Report drawdown and expectancy, not only return."],
    )


def _risk_prompt(context: dict[str, Any]) -> DevelopmentPrompt:
    return DevelopmentPrompt(
        agent="risk_agent",
        key="agent.risk.portfolio_guard.v1",
        priority="medium",
        title="Convert historical edge into slot-based risk suggestions",
        prompt=(
            _base_prompt(context)
            + "Task: propose code for adaptive slot risk that uses validated edge quality by horizon and score bucket. "
            "Use the dashboard/runtime risk strategy as the source of truth for positions, slot budgets, open risk, and lot caps. "
            "News, account protection, technical SL/TP, and portfolio caps remain deterministic RiskEngine authority; "
            "spread is analytics-only and must not become a trade approval gate."
        ),
        context_sources=["risk strategy", "score performance", "horizon performance"],
        expected_code_change="Risk recommendation module that can suggest slot risk adjustments but cannot bypass RiskEngine.",
        guardrails=[
            "Never exceed configured max_total_open_risk_pct.",
            "No real-live enable switch.",
            "Do not bypass news, account protection, technical SL/TP, or portfolio risk caps.",
            "Do not reintroduce spread as an entry veto.",
        ],
    )


def _performance_prompt(context: dict[str, Any]) -> DevelopmentPrompt:
    return DevelopmentPrompt(
        agent="performance_agent",
        key="agent.performance.edge_tracker.v1",
        priority="medium",
        title="Turn journal analytics into code-change recommendations",
        prompt=(
            _base_prompt(context)
            + "Task: extend journal analytics so it ranks code-development opportunities: top block causes, losing horizons, "
            "score buckets that fail, and agent votes that were wrong. Produce a concise recommendation object for the dashboard."
        ),
        context_sources=["journal decisions", "journal outcomes", "journal analytics"],
        expected_code_change="Dashboard/API report that converts performance history into prioritized development tasks.",
        guardrails=["Do not hide losses.", "Include sample sizes.", "Include spread/session outcome impact as analytics only."],
    )


def _execution_prompt(context: dict[str, Any]) -> DevelopmentPrompt:
    return DevelopmentPrompt(
        agent="execution_agent",
        key="agent.execution.mt5_auditor.v1",
        priority="medium",
        title="Audit MT5 order path and execution telemetry",
        prompt=(
            _base_prompt(context)
            + "Task: verify every real MT5 order_send and order_check path writes consistent journal telemetry. "
            "Add tests or code so execution page always shows accepted/rejected orders, retcodes, latency, slippage, and spread_at_send."
        ),
        context_sources=["src/xauusd_system/mt5_connector.py", "src/xauusd_system/journal.py", "execution analytics"],
        expected_code_change="Consistent execution telemetry for all MT5 order paths.",
        guardrails=["Do not send test orders from unit tests.", "Do not change lot sizing here.", "Keep journal schema backward-compatible."],
    )


def _supervisor_prompt(context: dict[str, Any]) -> DevelopmentPrompt:
    return DevelopmentPrompt(
        agent="supervisor_brain_agent",
        key="agent.supervisor.capital_allocator.v1",
        priority="medium",
        title="Coordinate agents into a development backlog",
        prompt=(
            _base_prompt(context)
            + "Task: build a supervisor report that merges research, strategy, validation, risk, execution, and performance prompts "
            "into a ranked development backlog. The first item should target the current top blocker if it dominates journal history."
        ),
        context_sources=["business corrections", "business dev prompts", "journal analytics"],
        expected_code_change="Business-agent backlog endpoint/page with priority, owner, evidence, and acceptance criteria.",
        guardrails=["No autonomous code edits without explicit user request.", "No order execution.", "Keep prompts reproducible from local data."],
    )
