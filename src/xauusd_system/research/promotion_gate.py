from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.research.strategy_lab_v2 import build_strategy_lab_v2_report


PROMOTION_GATE_VERSION = "promotion-gate.v1"


def build_promotion_gate_report(
    *,
    strategy_lab_report: dict[str, Any] | None = None,
    output_path: str | Path | None = "artifacts/promotion_gate.json",
    top_n: int = 5,
    strategy_lab_stride_bars: int = 4,
    require_m1_or_tick: bool = True,
    require_shadow_before_promoted: bool = True,
) -> dict[str, Any]:
    """Assign formal setup statuses from strict validation evidence.

    Report-only. This is the gate that converts Strategy Lab evidence into
    `rejected/candidate/shadow/promoted/quarantined` states. Runtime risk must
    not consume it for live blocking/sizing until explicit integration lands.
    """

    lab = strategy_lab_report or build_strategy_lab_v2_report(
        output_path=None,
        top_n=top_n,
        stride_bars=strategy_lab_stride_bars,
    )
    setup_rows = [
        _setup_status(
            candidate,
            lab_method=lab.get("method") if isinstance(lab.get("method"), dict) else {},
            require_m1_or_tick=require_m1_or_tick,
            require_shadow_before_promoted=require_shadow_before_promoted,
        )
        for candidate in lab.get("candidates", [])
        if isinstance(candidate, dict)
    ]
    report = {
        "status": "promotion-gate-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "contract_version": PROMOTION_GATE_VERSION,
        "method": {
            "mode": "report_only_setup_promotion_gate",
            "source": "strategy_lab_v2",
            "allowed_statuses": ["rejected", "candidate", "shadow", "promoted", "quarantined"],
            "require_m1_or_tick": require_m1_or_tick,
            "require_shadow_before_promoted": require_shadow_before_promoted,
            "live_integration": "disabled",
        },
        "strategy_lab": {
            "status": lab.get("status"),
            "generated_at": lab.get("generated_at"),
            "data_coverage": lab.get("data_coverage", {}),
            "method": lab.get("method", {}),
        },
        "summary": _summary(setup_rows),
        "setups": setup_rows,
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _setup_status(
    candidate: dict[str, Any],
    *,
    lab_method: dict[str, Any],
    require_m1_or_tick: bool,
    require_shadow_before_promoted: bool,
) -> dict[str, Any]:
    setup_id = str(candidate.get("setup_id") or "")
    best = _best_grid(candidate)
    strict_verdict = str(candidate.get("promotion_verdict") or "reject")
    evidence: list[str] = []
    blockers: list[str] = []
    warnings: list[str] = []

    if strict_verdict == "shadow":
        evidence.append("strict_strategy_lab_passed")
        status = "shadow"
    else:
        status = "rejected"
        blockers.append(f"strict_strategy_lab_reject: {candidate.get('promotion_rationale') or 'no rationale'}")

    m1_or_tick = str(lab_method.get("m1_or_tick_data") or "not_available")
    if require_m1_or_tick and m1_or_tick not in {"m1_csv", "tick_csv", "tick_data"}:
        blockers.append("m1_or_tick_validation_missing")
    if require_shadow_before_promoted:
        blockers.append("shadow_live_outcomes_missing")

    if status == "shadow" and blockers:
        warnings.extend(blockers)
    elif status == "shadow" and not blockers:
        status = "promoted"

    return {
        "setup_id": setup_id,
        "rule_key": candidate.get("rule_key"),
        "direction": candidate.get("direction"),
        "description": candidate.get("description"),
        "status": status,
        "promotion_allowed_live": status == "promoted",
        "risk_tier": _risk_tier(status),
        "rationale": _rationale(status, candidate, warnings),
        "evidence": evidence,
        "blockers": blockers if status != "shadow" else [],
        "warnings": warnings,
        "best_config": candidate.get("best_config", {}),
        "best_metrics": {
            "train": _split_metrics(best, "train"),
            "validation": _split_metrics(best, "validation"),
            "forward": _split_metrics(best, "forward"),
        },
        "strategy_lab_verdict": strict_verdict,
        "strategy_lab_rationale": candidate.get("promotion_rationale"),
    }


def _best_grid(candidate: dict[str, Any]) -> dict[str, Any]:
    grid = candidate.get("grid")
    if isinstance(grid, list) and grid and isinstance(grid[0], dict):
        return grid[0]
    return {}


def _split_metrics(grid_item: dict[str, Any], split: str) -> dict[str, Any]:
    splits = grid_item.get("splits") if isinstance(grid_item.get("splits"), dict) else {}
    metrics = splits.get(split) if isinstance(splits.get(split), dict) else {}
    return {
        "matured_count": metrics.get("matured_count"),
        "winrate_ex_ambiguous_pct": metrics.get("winrate_ex_ambiguous_pct"),
        "strict_winrate_pct": metrics.get("strict_winrate_pct"),
        "avg_points_pessimistic": metrics.get("avg_points_pessimistic"),
        "profit_factor_proxy": metrics.get("profit_factor_proxy"),
        "ambiguous": metrics.get("ambiguous"),
    }


def _risk_tier(status: str) -> str:
    if status == "promoted":
        return "normal_or_berserk_allowed_by_runtime_policy"
    if status == "shadow":
        return "shadow_only_no_live_risk"
    if status == "candidate":
        return "research_only"
    if status == "quarantined":
        return "blocked_until_revalidated"
    return "none"


def _rationale(status: str, candidate: dict[str, Any], warnings: list[str]) -> str:
    if status == "promoted":
        return "all promotion blockers cleared"
    if status == "shadow":
        return "strict Strategy Lab passed, but live promotion blockers remain: " + ", ".join(warnings)
    return str(candidate.get("promotion_rationale") or "strict Strategy Lab did not pass")


def _summary(rows: list[dict[str, Any]]) -> dict[str, int]:
    statuses = ["rejected", "candidate", "shadow", "promoted", "quarantined"]
    return {
        "total": len(rows),
        **{f"{status}_count": sum(1 for row in rows if row.get("status") == status) for status in statuses},
        "live_allowed_count": sum(1 for row in rows if row.get("promotion_allowed_live") is True),
    }
