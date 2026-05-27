from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from xauusd_system.journal import TradeJournal
from xauusd_system.models import AccountState, MarketSnapshot, TradingHorizon


def build_ai_memory_context(
    *,
    snapshot: MarketSnapshot,
    account: AccountState,
    horizon: TradingHorizon,
    journal: TradeJournal | None = None,
    artifacts_dir: str | Path = "artifacts",
    analytics_limit: int = 300,
) -> str:
    """Build compact decision memory for AI opinion agents.

    This is deliberately read-only context. AI agents may use it to judge setup
    quality, but TraderBrain and RiskEngine keep final authority.
    """

    lines = [
        "AI memory context for XAUUSD decision support.",
        "Use this only as evidence; do not recommend orders directly.",
        "Performance/PnL statistics are intentionally suppressed to avoid feedback bias.",
        f"horizon={horizon.value}",
        (
            "account_exposure="
            f"open_risk:{account.open_risk_amount:.2f}, "
            f"open_positions:{account.open_positions}, trades_today:{account.trades_today}"
        ),
        (
            "market="
            f"price:{snapshot.tick.mid:.2f}, spread_policy:observability_only_not_trade_gate, "
            f"dxy_source:{snapshot.macro.dxy_source}, "
            f"macro_event_now:{snapshot.macro.high_impact_event_now}, "
            f"macro_event_soon:{snapshot.macro.high_impact_event_soon}, "
            f"political:{snapshot.political.regime.value}, "
            f"safe_haven_pressure:{snapshot.political.safe_haven_pressure:.2f}"
        ),
    ]

    _append_journal_memory(lines, journal or TradeJournal(), analytics_limit)
    _append_backtest_memory(lines, Path(artifacts_dir))
    return "\n".join(lines)


def _append_journal_memory(lines: list[str], journal: TradeJournal, analytics_limit: int) -> None:
    try:
        analytics = journal.journal_analytics(limit=max(1, min(analytics_limit, 2_000)))
    except Exception as exc:
        lines.append(f"journal_memory=unavailable:{type(exc).__name__}")
        return

    lines.append(
        "journal_memory="
        f"decisions:{analytics.get('decision_count', 0)}, "
        f"blocked:{analytics.get('blocked_count', 0)}, "
        f"accepted:{analytics.get('accepted_trade_count', 0)}, "
        "performance_metrics:suppressed"
    )
    for item in _list(analytics.get("block_reasons"))[:3]:
        item = _dict(item)
        lines.append(
            "top_block_reason="
            f"{item.get('category', 'unknown')} count:{item.get('count', 0)} "
            f"latest:{_short(item.get('latest_reason'))}"
        )


def _append_backtest_memory(lines: list[str], artifacts_dir: Path) -> None:
    for label, filename in (
        ("approved_long_short", "backtest_report_approved_long_short.json"),
        ("walk_forward_long_short", "walk_forward_approved_long_short.json"),
    ):
        payload = _load_json(artifacts_dir / filename)
        if not payload:
            continue
        lines.append(
            "research_memory="
            f"{label} artifact_present:true "
            "performance_metrics:suppressed"
        )


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _short(value: object, limit: int = 140) -> str:
    text = str(value or "")
    return text if len(text) <= limit else text[: limit - 3] + "..."
