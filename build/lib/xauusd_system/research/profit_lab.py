from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from xauusd_system.models import Candle
from xauusd_system.research.dataset import (
    FundamentalRow,
    PoliticalRow,
    load_fundamental_csv,
    load_political_csv,
    load_price_csv,
)
from xauusd_system.research.strategy_miner import RuleStats, StrategyCandidate, mine_strategy_candidates


@dataclass(frozen=True)
class WindowResult:
    window: str
    start: str
    end: str
    sample_count: int
    winrate_pct: float
    avg_net_points: float
    total_net_points: float
    verdict: str


@dataclass(frozen=True)
class PromotionCandidate:
    rule_key: str
    family: str
    direction: str
    description: str
    global_score: float
    global_recommendation: str
    tested_windows: int
    passing_windows: int
    high_precision_windows: int
    pass_rate_pct: float
    avg_window_winrate_pct: float
    worst_window_winrate_pct: float
    avg_window_points: float
    worst_window_points: float
    total_net_points: float
    stability_score: float
    promotion_verdict: str
    rationale: str
    windows: list[WindowResult]


def build_profit_lab_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    fundamentals_path: str | Path = "data/raw/fundamentals.csv",
    political_path: str | Path = "data/raw/political.csv",
    output_path: str | Path | None = "artifacts/profit_lab.json",
    use_cache: bool = True,
    horizon_bars: int = 16,
    step: int = 4,
    cost_points: float = 48.0,
    top_n: int = 40,
    target_winrate_pct: float = 65.0,
    from_date: str | None = "2026-01-01",
) -> dict[str, Any]:
    target = Path(output_path) if output_path else None
    if use_cache and target is not None:
        cached = _load_cached_report(target)
        if cached is not None:
            return cached

    candles = load_price_csv(prices_path)
    # Constrain mining window to recent regime so the validator does not
    # average across the 2021 chop / 2022 macro shock / 2023-24 trend
    # that no longer represent the current market microstructure.
    if from_date:
        try:
            cutoff = datetime.fromisoformat(from_date).replace(tzinfo=UTC)
        except ValueError:
            cutoff = None
        if cutoff is not None:
            def _candle_time(candle) -> datetime:
                t = candle.time
                if t.tzinfo is None:
                    return t.replace(tzinfo=UTC)
                return t
            candles = [c for c in candles if _candle_time(c) >= cutoff]
    fundamentals = load_fundamental_csv(fundamentals_path) if Path(fundamentals_path).exists() else []
    politics = load_political_csv(political_path) if Path(political_path).exists() else []
    global_candidates = mine_strategy_candidates(
        candles,
        fundamentals=fundamentals,
        politics=politics,
        horizon_bars=horizon_bars,
        step=step,
        cost_points=cost_points,
    )
    windows = _rolling_windows(candles)
    promotions = evaluate_promotions(
        candles,
        global_candidates,
        windows,
        fundamentals=fundamentals,
        politics=politics,
        horizon_bars=horizon_bars,
        step=step,
        cost_points=cost_points,
        top_n=top_n,
        target_winrate_pct=target_winrate_pct,
    )
    report = _report_payload(
        candles,
        global_candidates,
        promotions,
        windows,
        horizon_bars=horizon_bars,
        step=step,
        cost_points=cost_points,
        target_winrate_pct=target_winrate_pct,
    )
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_promotions(
    candles: list[Candle],
    global_candidates: list[StrategyCandidate],
    windows: list[tuple[str, list[Candle]]],
    *,
    fundamentals: list[FundamentalRow] | None = None,
    politics: list[PoliticalRow] | None = None,
    horizon_bars: int = 16,
    step: int = 4,
    cost_points: float = 48.0,
    top_n: int = 40,
    target_winrate_pct: float = 65.0,
) -> list[PromotionCandidate]:
    if not candles or not global_candidates or not windows:
        return []
    tracked = _tracked_candidates(global_candidates, top_n)
    window_maps: dict[str, dict[tuple[str, str], StrategyCandidate]] = {}
    for name, window_candles in windows:
        candidates = mine_strategy_candidates(
            window_candles,
            fundamentals=fundamentals or [],
            politics=politics or [],
            horizon_bars=horizon_bars,
            step=step,
            cost_points=cost_points,
        )
        window_maps[name] = {(item.rule_key, item.direction): item for item in candidates}

    promotions: list[PromotionCandidate] = []
    for item in tracked:
        window_results: list[WindowResult] = []
        for name, window_candles in windows:
            match = window_maps.get(name, {}).get((item.rule_key, item.direction))
            stats = _combined_stats(match) if match is not None else None
            if stats is None or stats.sample_count == 0:
                result = WindowResult(
                    window=name,
                    start=window_candles[0].time.isoformat() if window_candles else "",
                    end=window_candles[-1].time.isoformat() if window_candles else "",
                    sample_count=0,
                    winrate_pct=0.0,
                    avg_net_points=0.0,
                    total_net_points=0.0,
                    verdict="missing",
                )
            else:
                result = WindowResult(
                    window=name,
                    start=window_candles[0].time.isoformat(),
                    end=window_candles[-1].time.isoformat(),
                    sample_count=stats.sample_count,
                    winrate_pct=stats.winrate_pct,
                    avg_net_points=stats.avg_net_points,
                    total_net_points=stats.total_net_points,
                    verdict="pass" if stats.sample_count >= 20 and stats.avg_net_points > 0 else "fail",
                )
            window_results.append(result)
        promotions.append(_promotion_candidate(item, window_results, target_winrate_pct=target_winrate_pct))
    return sorted(
        promotions,
        key=lambda row: (row.promotion_verdict == "promote", row.stability_score, row.total_net_points),
        reverse=True,
    )


def _tracked_candidates(candidates: list[StrategyCandidate], top_n: int) -> list[StrategyCandidate]:
    selected: list[StrategyCandidate] = []
    seen: set[tuple[str, str]] = set()
    priority = [item for item in candidates if item.recommendation == "candidate"]
    priority.extend(item for item in candidates if item.recommendation == "watch")
    priority.extend(candidates)
    for item in priority:
        key = (item.rule_key, item.direction)
        if key in seen:
            continue
        selected.append(item)
        seen.add(key)
        if len(selected) >= top_n:
            break
    return selected


def _combined_stats(candidate: StrategyCandidate | None) -> RuleStats | None:
    if candidate is None:
        return None
    stats = [candidate.train, candidate.validation, candidate.forward]
    sample_count = sum(item.sample_count for item in stats)
    if sample_count <= 0:
        return RuleStats(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    wins = sum(item.wins for item in stats)
    losses = sum(item.losses for item in stats)
    total = sum(item.total_net_points for item in stats)
    best = max(item.best_points for item in stats if item.sample_count)
    worst = min(item.worst_points for item in stats if item.sample_count)
    return RuleStats(
        sample_count=sample_count,
        wins=wins,
        losses=losses,
        winrate_pct=round(wins / sample_count * 100.0, 2),
        avg_net_points=round(total / sample_count, 2),
        total_net_points=round(total, 2),
        best_points=round(best, 2),
        worst_points=round(worst, 2),
    )


def _promotion_candidate(
    candidate: StrategyCandidate,
    windows: list[WindowResult],
    *,
    target_winrate_pct: float,
) -> PromotionCandidate:
    tested = len([item for item in windows if item.verdict != "missing"])
    passing = len([item for item in windows if item.verdict == "pass"])
    high_precision = len(
        [
            item
            for item in windows
            if item.verdict != "missing" and item.sample_count >= 20 and item.winrate_pct >= target_winrate_pct
        ]
    )
    pass_rate = passing / tested * 100.0 if tested else 0.0
    avg_winrate = sum(item.winrate_pct for item in windows if item.verdict != "missing") / tested if tested else 0.0
    worst_winrate = min((item.winrate_pct for item in windows if item.verdict != "missing"), default=0.0)
    avg_points = sum(item.avg_net_points for item in windows if item.verdict != "missing") / tested if tested else 0.0
    worst_points = min((item.avg_net_points for item in windows if item.verdict != "missing"), default=0.0)
    total_points = sum(item.total_net_points for item in windows)
    stability = _stability_score(tested, passing, high_precision, avg_winrate, avg_points, worst_points)
    verdict, rationale = _promotion_verdict(
        tested,
        passing,
        high_precision,
        pass_rate,
        avg_winrate,
        worst_winrate,
        avg_points,
        worst_points,
        target_winrate_pct,
    )
    return PromotionCandidate(
        rule_key=candidate.rule_key,
        family=candidate.family,
        direction=candidate.direction,
        description=candidate.description,
        global_score=candidate.score,
        global_recommendation=candidate.recommendation,
        tested_windows=tested,
        passing_windows=passing,
        high_precision_windows=high_precision,
        pass_rate_pct=round(pass_rate, 2),
        avg_window_winrate_pct=round(avg_winrate, 2),
        worst_window_winrate_pct=round(worst_winrate, 2),
        avg_window_points=round(avg_points, 2),
        worst_window_points=round(worst_points, 2),
        total_net_points=round(total_points, 2),
        stability_score=stability,
        promotion_verdict=verdict,
        rationale=rationale,
        windows=windows,
    )


def _stability_score(
    tested: int,
    passing: int,
    high_precision: int,
    avg_winrate: float,
    avg_points: float,
    worst_points: float,
) -> float:
    if tested <= 0:
        return -100.0
    pass_component = passing / tested * 100.0
    precision_component = high_precision / tested * 40.0
    winrate_component = max(avg_winrate - 50.0, 0.0)
    point_component = min(max(avg_points, -100.0), 100.0)
    drawdown_penalty = abs(min(worst_points, 0.0)) * 0.25
    sample_bonus = min(tested, 8) * 2.0
    return round(pass_component + precision_component + winrate_component + point_component * 0.5 + sample_bonus - drawdown_penalty, 2)


def _promotion_verdict(
    tested: int,
    passing: int,
    high_precision: int,
    pass_rate_pct: float,
    avg_winrate_pct: float,
    worst_winrate_pct: float,
    avg_points: float,
    worst_points: float,
    target_winrate_pct: float,
) -> tuple[str, str]:
    if tested >= 4 and passing >= 3 and high_precision >= 2:
        if pass_rate_pct >= 70.0 and avg_winrate_pct >= target_winrate_pct and avg_points > 0 and worst_points > -25.0:
            return "promote", "meets high-winrate target and is stable enough for shadow/live-forward quarantine"
    if tested >= 3 and pass_rate_pct >= 50.0 and avg_winrate_pct >= 65.0 and avg_points > 0:
        return "shadow", "interesting but below the high-winrate promotion gate or needs lower worst-window damage"
    if avg_winrate_pct < target_winrate_pct:
        return "reject", f"average rolling winrate is below {target_winrate_pct:.0f}% target"
    if worst_winrate_pct < 55.0:
        return "reject", "at least one rolling window has weak winrate"
    return "reject", "not stable across rolling windows after estimated costs"


def _rolling_windows(candles: list[Candle]) -> list[tuple[str, list[Candle]]]:
    if len(candles) < 300:
        return []
    by_year: dict[int, list[Candle]] = {}
    for candle in candles:
        by_year.setdefault(candle.time.year, []).append(candle)
    if len(by_year) >= 3:
        return [(str(year), rows) for year, rows in sorted(by_year.items()) if len(rows) >= 260]

    count = min(6, max(3, len(candles) // 300))
    chunk_size = len(candles) // count
    windows: list[tuple[str, list[Candle]]] = []
    for index in range(count):
        start = index * chunk_size
        end = len(candles) if index == count - 1 else (index + 1) * chunk_size
        rows = candles[start:end]
        if len(rows) >= 260:
            windows.append((f"window_{index + 1}", rows))
    return windows


def _report_payload(
    candles: list[Candle],
    global_candidates: list[StrategyCandidate],
    promotions: list[PromotionCandidate],
    windows: list[tuple[str, list[Candle]]],
    *,
    horizon_bars: int,
    step: int,
    cost_points: float,
    target_winrate_pct: float,
) -> dict[str, Any]:
    promoted = [item for item in promotions if item.promotion_verdict == "promote"]
    shadow = [item for item in promotions if item.promotion_verdict == "shadow"]
    high_precision = [
        item
        for item in promotions
        if item.avg_window_winrate_pct >= target_winrate_pct and item.avg_window_points > 0 and item.tested_windows >= 3
    ]
    return {
        "status": "profit-lab-ready",
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "symbol": "GOLD",
        "data_coverage": {
            "price_rows": len(candles),
            "price_start": candles[0].time.isoformat() if candles else None,
            "price_end": candles[-1].time.isoformat() if candles else None,
            "timeframe": "M15",
        },
        "method": {
            "horizon_bars": horizon_bars,
            "step": step,
            "estimated_cost_points": cost_points,
            "target_winrate_pct": target_winrate_pct,
            "windows": [name for name, _ in windows],
            "principle": (
                "A mined TRADE/NO_TRADE rule can only move toward live code after it survives rolling windows after costs. "
                "Promote means shadow/quarantine first, not immediate live deployment."
            ),
        },
        "global_candidate_count": len(global_candidates),
        "tested_candidate_count": len(promotions),
        "promote_count": len(promoted),
        "shadow_count": len(shadow),
        "high_precision_count": len(high_precision),
        "high_precision_candidates": [asdict(item) for item in high_precision[:10]],
        "no_trade_gates": _no_trade_gates(promotions, target_winrate_pct),
        "top_promotions": [asdict(item) for item in promotions[:20]],
        "promotion_queue": _promotion_queue(promotions),
    }


def _no_trade_gates(promotions: list[PromotionCandidate], target_winrate_pct: float) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []
    for item in promotions:
        reasons: list[str] = []
        if item.avg_window_winrate_pct < target_winrate_pct:
            reasons.append(f"rolling winrate below {target_winrate_pct:.0f}%")
        if item.avg_window_points <= 0:
            reasons.append("non-positive average net points after costs")
        if item.worst_window_points < -25.0:
            reasons.append("bad worst rolling window")
        if item.tested_windows < 3:
            reasons.append("not enough rolling evidence")
        if not reasons:
            continue
        gates.append(
            {
                "action": "NO_TRADE",
                "rule_key": item.rule_key,
                "direction": item.direction,
                "family": item.family,
                "avg_window_winrate_pct": item.avg_window_winrate_pct,
                "avg_window_points": item.avg_window_points,
                "worst_window_points": item.worst_window_points,
                "reason": "; ".join(reasons),
            }
        )
    return sorted(gates, key=lambda row: (row["avg_window_winrate_pct"], row["avg_window_points"]))[:20]


def _promotion_queue(promotions: list[PromotionCandidate]) -> list[dict[str, Any]]:
    queue: list[dict[str, Any]] = []
    for item in promotions:
        if item.promotion_verdict not in {"promote", "shadow"}:
            continue
        queue.append(
            {
                "type": "strategy_promotion",
                "priority": "high" if item.promotion_verdict == "promote" else "medium",
                "rule_key": item.rule_key,
                "direction": item.direction,
                "verdict": item.promotion_verdict,
                "prompt": (
                    f"Build a shadow-only strategy module for {item.direction} {item.rule_key}. "
                    "Keep it disabled for live execution until live-forward quarantine confirms the edge."
                ),
                "validation_required": [
                    "unit tests for signal contract",
                    "rolling walk-forward report must remain positive after costs",
                    "shadow journal must match expected entry/exit accounting",
                ],
            }
        )
    if not queue:
        queue.append(
            {
                "type": "research_prompt",
                "priority": "high",
                "rule_key": "no_promotable_strategy",
                "direction": "NO_TRADE",
                "verdict": "reject",
                "prompt": "No strategy survived rolling promotion gate. Expand feature set, add regime-specific rules, and retest.",
                "validation_required": ["no live entry logic change from rejected candidates"],
            }
        )
    return queue[:10]


def _load_cached_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("status") != "profit-lab-ready":
        return None
    return payload
