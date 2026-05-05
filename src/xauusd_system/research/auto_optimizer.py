from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from xauusd_system.journal import TradeJournal


@dataclass(frozen=True)
class AutoOptimizerCandidate:
    name: str
    min_score: float
    live_order_cooldown_seconds: int
    live_order_reentry_points: float
    breakeven_at_r: float
    lock_at_r: float
    trail_start_r: float
    partial_close_at_r: float
    partial_close_fraction: float
    sample_size: int
    winrate_pct: float | None
    avg_signed_points: float | None
    score: float
    accepted: bool


def optimize_live_profile(*, journal: TradeJournal | None = None, limit: int = 2000) -> dict[str, Any]:
    journal = journal or TradeJournal()
    analytics = journal.journal_analytics(limit=limit)
    outcomes = [
        item
        for item in analytics.get("recent_outcomes", [])
        if isinstance(item, dict)
        and item.get("direction_correct") is not None
        and item.get("signed_result_points") is not None
        and str(item.get("action") or "") in {"BUY", "SELL"}
    ]
    candidates = [_evaluate_candidate(profile, outcomes) for profile in _profiles()]
    candidates = sorted(candidates, key=lambda item: (item.accepted, item.score), reverse=True)
    best = candidates[0] if candidates else None
    return {
        "limit": limit,
        "outcome_sample": len(outcomes),
        "best": asdict(best) if best else None,
        "candidates": [asdict(item) for item in candidates],
        "quality": journal.signal_quality_report(limit=limit),
    }


def save_report(report: dict[str, Any], path: str | Path = "artifacts/auto_optimizer_report.json") -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _evaluate_candidate(profile: dict[str, Any], outcomes: list[dict[str, object]]) -> AutoOptimizerCandidate:
    min_score = float(profile["min_score"])
    selected = [
        item
        for item in outcomes
        if abs(float(item.get("score") or 0.0)) >= min_score
    ]
    signed = [float(item["signed_result_points"]) for item in selected]
    wins = [item for item in selected if item.get("direction_correct") is True]
    winrate = round(len(wins) / len(selected) * 100.0, 2) if selected else None
    avg_signed = round(sum(signed) / len(signed), 2) if signed else None
    sample_score = min(len(selected), 30) / 30.0
    speed_score = min(300.0 / float(profile["live_order_cooldown_seconds"]), 2.0) * 0.25
    reentry_score = min(100.0 / float(profile["live_order_reentry_points"]), 2.0) * 0.15
    quality_score = (float(avg_signed or 0.0) * 0.35) + (float(winrate or 0.0) / 100.0) + sample_score
    score = round(quality_score + speed_score + reentry_score, 4)
    accepted = len(selected) >= 5 and (avg_signed or 0.0) >= 0.0 and (winrate or 0.0) >= 45.0
    return AutoOptimizerCandidate(
        name=str(profile["name"]),
        min_score=min_score,
        live_order_cooldown_seconds=int(profile["live_order_cooldown_seconds"]),
        live_order_reentry_points=float(profile["live_order_reentry_points"]),
        breakeven_at_r=float(profile["breakeven_at_r"]),
        lock_at_r=float(profile["lock_at_r"]),
        trail_start_r=float(profile["trail_start_r"]),
        partial_close_at_r=float(profile["partial_close_at_r"]),
        partial_close_fraction=float(profile["partial_close_fraction"]),
        sample_size=len(selected),
        winrate_pct=winrate,
        avg_signed_points=avg_signed,
        score=score,
        accepted=accepted,
    )


def _profiles() -> list[dict[str, object]]:
    return [
        {
            "name": "balanced",
            "min_score": 90.0,
            "live_order_cooldown_seconds": 300,
            "live_order_reentry_points": 100.0,
            "breakeven_at_r": 0.50,
            "lock_at_r": 1.00,
            "trail_start_r": 1.20,
            "partial_close_at_r": 1.00,
            "partial_close_fraction": 0.50,
        },
        {
            "name": "aggressive",
            "min_score": 90.0,
            "live_order_cooldown_seconds": 180,
            "live_order_reentry_points": 75.0,
            "breakeven_at_r": 0.45,
            "lock_at_r": 0.90,
            "trail_start_r": 1.10,
            "partial_close_at_r": 0.90,
            "partial_close_fraction": 0.50,
        },
        {
            "name": "fast_scalp",
            "min_score": 95.0,
            "live_order_cooldown_seconds": 120,
            "live_order_reentry_points": 60.0,
            "breakeven_at_r": 0.40,
            "lock_at_r": 0.80,
            "trail_start_r": 1.00,
            "partial_close_at_r": 0.80,
            "partial_close_fraction": 0.50,
        },
        {
            "name": "selective",
            "min_score": 96.0,
            "live_order_cooldown_seconds": 300,
            "live_order_reentry_points": 120.0,
            "breakeven_at_r": 0.60,
            "lock_at_r": 1.10,
            "trail_start_r": 1.30,
            "partial_close_at_r": 1.00,
            "partial_close_fraction": 0.40,
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Journal-driven live profile optimizer.")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--output", default="artifacts/auto_optimizer_report.json")
    args = parser.parse_args()
    report = optimize_live_profile(limit=args.limit)
    save_report(report, args.output)
    best = report.get("best") or {}
    print(
        f"best={best.get('name')} accepted={best.get('accepted')} score={best.get('score')} "
        f"cooldown={best.get('live_order_cooldown_seconds')} reentry={best.get('live_order_reentry_points')} "
        f"partial={best.get('partial_close_at_r')}R/{best.get('partial_close_fraction')}"
    )
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
