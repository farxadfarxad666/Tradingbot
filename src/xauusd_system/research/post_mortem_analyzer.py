"""Post-mortem analyzer — extracts insights from journal'ed decisions using math_breakdown.

Uses the structured `forecast.math_breakdown` added in aggregator.py (claude 18:15 patch).
Aggregates across decisions to answer:
- Which `basis` (direction source) dominates? technical / gold_regime / weighted_vote?
- How often does LONG fundamental penalty fire (active disagreement)?
- Distribution of agreement_bonus vs conflict_penalty totals — is system pessimism justified?
- How often does `confidence_capped` trigger (raw > 100)?
- Threshold pass rate by horizon
- Average score components per accepted vs blocked decision

Read-only. Run:
    PYTHONPATH=src python -m xauusd_system.research.post_mortem_analyzer
    PYTHONPATH=src python -m xauusd_system.research.post_mortem_analyzer --matched-only
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.research.journal_db import connect_journal, journal_source_exists


DEFAULT_DB = Path("data/journal/trades.sqlite3")
DEFAULT_REPORT = Path("artifacts/post_mortem_report.json")


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(pct / 100.0 * (len(s) - 1)))))
    return s[k]


def analyze(db_path: Path = DEFAULT_DB, *, matched_only: bool = False) -> dict[str, Any]:
    if not journal_source_exists(db_path):
        raise FileNotFoundError(f"Journal DB not found: {db_path}")

    with connect_journal(db_path) as conn:
        matched_position_ids: set[str] = set()
        if matched_only:
            matched_position_ids = {
                row["position_id"] for row in conn.execute(
                    """
                    SELECT DISTINCT position_id FROM deal_events
                    WHERE entry = 'IN' AND magic = 260427 AND comment LIKE '%xauusd%'
                      AND order_id IN (
                        SELECT execution_order_id FROM decisions
                        WHERE execution_order_id IS NOT NULL
                      )
                    """
                )
            }
            order_to_position = {
                r["order_id"]: r["position_id"] for r in conn.execute(
                    "SELECT order_id, position_id FROM deal_events WHERE entry = 'IN' AND order_id IS NOT NULL"
                )
            }

        # Aggregators
        total = 0
        with_math = 0
        accepted = 0
        blocked = 0
        basis_counts: Counter = Counter()
        horizon_counts: Counter = Counter()
        confidence_source_counts: Counter = Counter()
        risk_reason_counts: Counter = Counter()

        agreement_bonuses: list[float] = []
        conflict_penalties: list[float] = []
        trend_bonuses: list[float] = []
        rectangle_bonuses: list[float] = []
        long_penalty_fires = 0
        long_total = 0
        confidence_capped_count = 0
        passes_threshold_count = 0
        raw_confidences: dict[str, list[float]] = defaultdict(list)  # by source
        final_confidences: list[float] = []
        thresholds_by_horizon: dict[str, list[float]] = defaultdict(list)

        # By-basis aggregates (accepted vs blocked)
        by_basis: dict[str, dict[str, Any]] = defaultdict(lambda: {
            "count": 0, "accepted": 0, "blocked": 0,
            "agreement_avg": [], "conflict_avg": [],
        })

        for row in conn.execute(
            "SELECT id, action, score, risk_allowed, execution_order_id, payload_json FROM decisions"
        ):
            if matched_only:
                order_id = row["execution_order_id"]
                if not order_id:
                    continue
                pos_id = order_to_position.get(order_id)
                if pos_id not in matched_position_ids:
                    continue

            payload_text = row["payload_json"]
            if not payload_text:
                continue
            try:
                payload = json.loads(payload_text)
            except json.JSONDecodeError:
                continue

            total += 1
            allowed = bool(row["risk_allowed"])
            if allowed:
                accepted += 1
            else:
                blocked += 1
                reason = (payload.get("risk", {}) or {}).get("reason", "unknown")[:80]
                risk_reason_counts[reason] += 1

            sig = payload.get("signal", {})
            forecast = sig.get("forecast", {}) or {}
            math = forecast.get("math_breakdown")
            if not math or not isinstance(math, dict):
                continue
            with_math += 1

            basis = str(forecast.get("basis", "unknown"))
            horizon = str(forecast.get("horizon", "unknown"))
            basis_counts[basis] += 1
            horizon_counts[horizon] += 1

            source = str(math.get("raw_confidence_source", "unknown"))
            confidence_source_counts[source] += 1

            for key, sink in [
                ("agreement_bonus_total", agreement_bonuses),
                ("conflict_penalty_total", conflict_penalties),
                ("trend_bonus_total", trend_bonuses),
                ("rectangle_bonus", rectangle_bonuses),
            ]:
                v = _safe_float(math.get(key))
                if v is not None:
                    sink.append(v)

            raw_conf = _safe_float(math.get("raw_confidence"))
            if raw_conf is not None:
                raw_confidences[source].append(raw_conf)

            final_conf = _safe_float(math.get("final_confidence"))
            if final_conf is not None:
                final_confidences.append(final_conf)

            penalty = _safe_float(math.get("long_fundamental_penalty"))
            if horizon == "LONG":
                long_total += 1
                if penalty is not None and penalty < 0:
                    long_penalty_fires += 1

            if math.get("confidence_capped"):
                confidence_capped_count += 1
            if math.get("passes_threshold"):
                passes_threshold_count += 1

            threshold = _safe_float(math.get("threshold"))
            if threshold is not None:
                thresholds_by_horizon[horizon].append(threshold)

            ba = by_basis[basis]
            ba["count"] += 1
            if allowed:
                ba["accepted"] += 1
            else:
                ba["blocked"] += 1
            ag = _safe_float(math.get("agreement_bonus_total"))
            cf = _safe_float(math.get("conflict_penalty_total"))
            if ag is not None:
                ba["agreement_avg"].append(ag)
            if cf is not None:
                ba["conflict_avg"].append(cf)

    def _stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {"count": 0, "mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0, "min": 0.0, "max": 0.0}
        return {
            "count": len(values),
            "mean": round(statistics.fmean(values), 2),
            "median": round(statistics.median(values), 2),
            "p25": round(_percentile(values, 25), 2),
            "p75": round(_percentile(values, 75), 2),
            "min": round(min(values), 2),
            "max": round(max(values), 2),
        }

    by_basis_report: dict[str, dict[str, Any]] = {}
    for basis, agg in by_basis.items():
        by_basis_report[basis] = {
            "count": agg["count"],
            "accepted": agg["accepted"],
            "blocked": agg["blocked"],
            "accept_rate_pct": round(100.0 * agg["accepted"] / agg["count"], 2) if agg["count"] else 0.0,
            "agreement_bonus": _stats(agg["agreement_avg"]),
            "conflict_penalty": _stats(agg["conflict_avg"]),
        }

    return {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "matched_only": matched_only,
        "decisions_scanned": total,
        "decisions_with_math_breakdown": with_math,
        "decisions_with_math_pct": round(100.0 * with_math / total, 2) if total else 0.0,
        "accepted": accepted,
        "blocked": blocked,
        "accept_rate_pct": round(100.0 * accepted / total, 2) if total else 0.0,
        "basis_distribution": dict(basis_counts.most_common()),
        "horizon_distribution": dict(horizon_counts.most_common()),
        "raw_confidence_source_distribution": dict(confidence_source_counts.most_common()),
        "long_horizon_penalty": {
            "long_decisions_total": long_total,
            "long_penalty_fires": long_penalty_fires,
            "fire_rate_pct": round(100.0 * long_penalty_fires / long_total, 2) if long_total else 0.0,
        },
        "confidence_capped": {
            "count": confidence_capped_count,
            "rate_pct": round(100.0 * confidence_capped_count / with_math, 2) if with_math else 0.0,
        },
        "passes_threshold_rate_pct": round(100.0 * passes_threshold_count / with_math, 2) if with_math else 0.0,
        "agreement_bonus_stats": _stats(agreement_bonuses),
        "conflict_penalty_stats": _stats(conflict_penalties),
        "trend_bonus_stats": _stats(trend_bonuses),
        "rectangle_bonus_stats": _stats(rectangle_bonuses),
        "final_confidence_stats": _stats(final_confidences),
        "raw_confidence_by_source": {k: _stats(v) for k, v in raw_confidences.items()},
        "by_basis": by_basis_report,
        "top_block_reasons": dict(risk_reason_counts.most_common(15)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-mortem analyzer using forecast.math_breakdown")
    parser.add_argument("--matched-only", action="store_true",
                        help="Filter to decisions that produced matched journal'ed trades")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--out", default=str(DEFAULT_REPORT))
    args = parser.parse_args()

    report = analyze(Path(args.db), matched_only=args.matched_only)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Post-mortem written to {out_path}")
    print(f"Mode: matched_only={args.matched_only}")
    print(f"Decisions scanned:  {report['decisions_scanned']}")
    print(f"With math_breakdown: {report['decisions_with_math_breakdown']} ({report['decisions_with_math_pct']}%)")
    print(f"Accepted:           {report['accepted']}  ({report['accept_rate_pct']}%)")
    print(f"Blocked:            {report['blocked']}")
    print()
    print("Basis distribution:")
    for b, n in report["basis_distribution"].items():
        print(f"  {b:<30} {n:>5}")
    print()
    print("Raw confidence source distribution:")
    for s, n in report["raw_confidence_source_distribution"].items():
        print(f"  {s:<30} {n:>5}")
    print()
    p = report["long_horizon_penalty"]
    print(f"LONG fundamental penalty: fired {p['long_penalty_fires']}/{p['long_decisions_total']} ({p['fire_rate_pct']}%)")
    print(f"Confidence capped (raw>100): {report['confidence_capped']['count']} ({report['confidence_capped']['rate_pct']}%)")
    print(f"Passes threshold rate: {report['passes_threshold_rate_pct']}%")
    print()
    print("Bonus/penalty statistics:")
    print(f"  agreement_bonus  mean={report['agreement_bonus_stats']['mean']:>6.2f}  median={report['agreement_bonus_stats']['median']:>6.2f}  max={report['agreement_bonus_stats']['max']:>6.2f}")
    print(f"  conflict_penalty mean={report['conflict_penalty_stats']['mean']:>6.2f}  median={report['conflict_penalty_stats']['median']:>6.2f}  max={report['conflict_penalty_stats']['max']:>6.2f}")
    print(f"  trend_bonus      mean={report['trend_bonus_stats']['mean']:>6.2f}  median={report['trend_bonus_stats']['median']:>6.2f}")
    print(f"  rectangle_bonus  mean={report['rectangle_bonus_stats']['mean']:>6.2f}  max={report['rectangle_bonus_stats']['max']:>6.2f}")
    print()
    print("Top block reasons:")
    for reason, n in list(report["top_block_reasons"].items())[:10]:
        print(f"  {n:>5}x  {reason}")


if __name__ == "__main__":
    main()
