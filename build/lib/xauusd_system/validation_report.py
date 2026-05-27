from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from xauusd_system.journal import TradeJournal


def build_live_vs_backtest_report(journal: TradeJournal, *, limit: int = 2_000) -> dict[str, Any]:
    analytics = journal.journal_analytics(limit=limit)
    deals = journal.deal_analytics(limit=500, current_only=True)
    backtest = _read_json(Path("artifacts/backtest_report_approved_long_short.json"))
    walk_forward = _read_json(Path("artifacts/walk_forward_approved_long_short.json"))
    forward_2026 = walk_forward.get("forward_2026", {}) if isinstance(walk_forward, dict) else {}
    checks = _checks(analytics=analytics, deals=deals, backtest=backtest, forward_2026=forward_2026)
    return {
        "status": "live-vs-backtest-ready",
        "verdict": "ready_for_small_demo" if all(item["passed"] for item in checks) else "not_ready_to_scale",
        "checks": checks,
        "live": {
            "decision_count": analytics.get("decision_count", 0),
            "blocked_count": analytics.get("blocked_count", 0),
            "accepted_trade_count": analytics.get("accepted_trade_count", 0),
            "executed_trade_quality": analytics.get("executed_trade_quality", {}),
            "signal_quality": analytics.get("signal_quality", {}),
            "blocked_signal_quality": analytics.get("blocked_signal_quality", {}),
            "top_block_reason": (analytics.get("block_reasons") or [{}])[0],
        },
        "mt5_deals": deals,
        "backtest": {
            "return_pct": backtest.get("return_pct"),
            "max_drawdown_pct": backtest.get("max_drawdown_pct"),
            "trade_count": backtest.get("trade_count"),
            "expectancy_r": backtest.get("expectancy_r"),
            "winrate_pct": backtest.get("winrate_pct"),
        },
        "forward_2026": {
            "return_pct": forward_2026.get("return_pct"),
            "max_drawdown_pct": forward_2026.get("max_drawdown_pct"),
            "trade_count": forward_2026.get("trade_count"),
            "expectancy_r": forward_2026.get("expectancy_r"),
            "winrate_pct": forward_2026.get("winrate_pct"),
        },
    }


def _checks(
    *,
    analytics: dict[str, Any],
    deals: dict[str, Any],
    backtest: dict[str, Any],
    forward_2026: dict[str, Any],
) -> list[dict[str, Any]]:
    top_block = (analytics.get("block_reasons") or [{}])[0]
    blocked_count = int(analytics.get("blocked_count") or 0)
    top_share = int(top_block.get("count") or 0) / blocked_count if blocked_count else 0.0
    deal_count = int(deals.get("total") or 0)
    return [
        {
            "name": "real_mt5_deal_sample",
            "passed": deal_count >= 30,
            "value": deal_count,
            "target": ">=30",
            "reason": "Нужно минимум 30 реальных MT5 deals, иначе live edge не доказан.",
        },
        {
            "name": "dominant_blocker_under_control",
            "passed": top_share < 0.60,
            "value": round(top_share * 100.0, 2),
            "target": "<60%",
            "reason": "Если один blocker доминирует, strategy/risk логика еще не сбалансирована.",
        },
        {
            "name": "backtest_expectancy_positive",
            "passed": float(backtest.get("expectancy_r") or 0.0) > 0.0,
            "value": backtest.get("expectancy_r"),
            "target": ">0R",
            "reason": "Backtest должен иметь положительное ожидание.",
        },
        {
            "name": "forward_2026_not_negative",
            "passed": float(forward_2026.get("return_pct") or 0.0) >= 0.0,
            "value": forward_2026.get("return_pct"),
            "target": ">=0%",
            "reason": "Forward 2026 не должен быть отрицательным перед масштабированием.",
        },
        {
            "name": "real_deal_pnl_not_negative",
            "passed": float(deals.get("net_pnl") or 0.0) >= 0.0 and deal_count > 0,
            "value": deals.get("net_pnl"),
            "target": ">=0",
            "reason": "Реальный broker PnL должен подтверждать модель.",
        },
    ]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}
