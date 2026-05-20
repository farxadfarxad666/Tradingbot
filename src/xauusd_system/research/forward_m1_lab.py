from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.research.strategy_lab_v2 import build_strategy_lab_v2_report


def build_forward_m1_lab_report(
    *,
    output_path: str | Path | None = "artifacts/forward_m1_lab.json",
    top_n: int = 20,
    stride_bars: int = 4,
    min_forward_sample: int = 20,
    target_winrate_pct: float = 55.0,
    min_profit_factor: float = 1.1,
    min_avg_points: float = 0.0,
) -> dict[str, Any]:
    """Rank M1-covered forward candidates without promoting them live.

    This is intentionally weaker than Promotion Gate: it only uses the M1
    coverage currently available, so it may produce `candidate`/`watch` ideas,
    never `promoted`. Use it to decide which setups deserve more M1 data or
    live-shadow tracking.
    """

    lab = build_strategy_lab_v2_report(
        output_path=None,
        top_n=top_n,
        stride_bars=stride_bars,
        min_forward_sample=min_forward_sample,
        target_winrate_pct=target_winrate_pct,
        min_profit_factor=min_profit_factor,
        min_avg_points=min_avg_points,
    )
    rows = [_forward_row(item) for item in lab.get("candidates", []) if isinstance(item, dict)]
    rows.sort(
        key=lambda row: (
            row["status"] == "candidate",
            row["status"] == "watch",
            float(row["forward"].get("profit_factor_proxy") or 0.0),
            float(row["forward"].get("avg_points_pessimistic") or -9999.0),
            int(row["forward"].get("matured_count") or 0),
        ),
        reverse=True,
    )
    report = {
        "status": "forward-m1-lab-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "report_only_forward_m1_candidate_ranking",
            "source": "strategy_lab_v2 forward split with M1 labels",
            "top_n": top_n,
            "stride_bars": stride_bars,
            "min_forward_sample": min_forward_sample,
            "target_winrate_pct": target_winrate_pct,
            "min_profit_factor": min_profit_factor,
            "min_avg_points": min_avg_points,
            "promotion_policy": "never promoted from forward-only report; candidate/watch only",
            "live_integration": "disabled",
        },
        "strategy_lab_data_coverage": lab.get("data_coverage", {}),
        "summary": {
            "total": len(rows),
            "candidate_count": sum(1 for row in rows if row["status"] == "candidate"),
            "watch_count": sum(1 for row in rows if row["status"] == "watch"),
            "reject_count": sum(1 for row in rows if row["status"] == "reject"),
        },
        "setups": rows,
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _forward_row(candidate: dict[str, Any]) -> dict[str, Any]:
    best = _best_grid(candidate)
    forward = _split(best, "forward")
    sample = int(forward.get("matured_count") or 0)
    winrate = _float_or_none(forward.get("winrate_ex_ambiguous_pct"))
    avg_points = _float_or_none(forward.get("avg_points_pessimistic"))
    pf = _float_or_none(forward.get("profit_factor_proxy"))
    ambiguous = int(forward.get("ambiguous") or 0)
    status = "reject"
    reasons: list[str] = []
    if sample < 20:
        reasons.append(f"sample {sample} < 20")
    if winrate is None or winrate < 55.0:
        reasons.append(f"winrate {winrate} < 55")
    if avg_points is None or avg_points <= 0:
        reasons.append(f"avg_points {avg_points} <= 0")
    if pf is None or pf < 1.1:
        reasons.append(f"PF {pf} < 1.1")
    if sample >= 20 and winrate is not None and avg_points is not None and pf is not None:
        if winrate >= 55.0 and avg_points > 0 and pf >= 1.1:
            status = "candidate"
        elif winrate >= 50.0 and avg_points > 0:
            status = "watch"
    return {
        "setup_id": candidate.get("setup_id"),
        "rule_key": candidate.get("rule_key"),
        "direction": candidate.get("direction"),
        "description": candidate.get("description"),
        "status": status,
        "rationale": "forward M1 checks passed" if status == "candidate" else "; ".join(reasons),
        "best_config": {
            "tp_points": best.get("tp_points"),
            "sl_points": best.get("sl_points"),
            "horizon_bars": best.get("horizon_bars"),
        },
        "forward": forward,
        "ambiguous_rate_pct": round(ambiguous / sample * 100.0, 2) if sample else None,
    }


def _best_grid(candidate: dict[str, Any]) -> dict[str, Any]:
    grid = candidate.get("grid")
    if isinstance(grid, list) and grid and isinstance(grid[0], dict):
        return grid[0]
    return {}


def _split(grid_item: dict[str, Any], split: str) -> dict[str, Any]:
    splits = grid_item.get("splits") if isinstance(grid_item.get("splits"), dict) else {}
    metrics = splits.get(split) if isinstance(splits.get(split), dict) else {}
    return {
        "matured_count": metrics.get("matured_count"),
        "winrate_ex_ambiguous_pct": metrics.get("winrate_ex_ambiguous_pct"),
        "strict_winrate_pct": metrics.get("strict_winrate_pct"),
        "avg_points_pessimistic": metrics.get("avg_points_pessimistic"),
        "profit_factor_proxy": metrics.get("profit_factor_proxy"),
        "wins": metrics.get("wins"),
        "losses": metrics.get("losses"),
        "ambiguous": metrics.get("ambiguous"),
    }


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
