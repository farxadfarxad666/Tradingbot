"""Per-agent shadow performance tracker.

For each completed decision outcome (15/60/240/1440-min horizon), the
journal already knows whether the engine's final action was direction-
correct. The richer question — *which of the 13 agents was actually
predictive* — has never been answered. Without that data, "make the
agents stronger" reduces to vibes-based tuning.

This module joins ``decisions`` to ``outcomes`` for a chosen horizon and,
for every agent name that appears in ``payload_json.signal.agent_decisions``,
computes:

  - samples: number of decisions where the agent emitted a non-NEUTRAL bias
  - hit_rate: fraction of those decisions where the agent's bias matched the
              realized direction at the horizon
  - confidence_weighted_hit_rate: same but weighted by self-reported confidence
  - avg_confidence_when_right / avg_confidence_when_wrong: calibration check
  - net_move_points_when_following: average realized move in the direction the
              agent picked, signed; positive = agent is on the right side on
              average

Aggregator weights are an obvious downstream consumer of these numbers but
this module does NOT change live behaviour — it only measures. Any tuning
must be a separate, explicit, A/B'd change.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from xauusd_system.env import load_env_file
from xauusd_system.journal import TradeJournal


DEFAULT_HORIZON_MINUTES = 60
DEFAULT_LOOKBACK_DAYS = 30


def build_agent_performance_report(
    journal: TradeJournal | None = None,
    *,
    horizon_minutes: int = DEFAULT_HORIZON_MINUTES,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    min_samples: int = 20,
) -> dict[str, Any]:
    """Compute per-agent prediction accuracy at the given horizon.

    Joins decisions to outcomes at ``horizon_minutes`` and aggregates per
    agent. Agents that emitted fewer than ``min_samples`` non-NEUTRAL biases
    in the window are marked low-confidence so callers don't overfit to a
    handful of trades.
    """
    journal = journal or TradeJournal()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()

    # Pull decisions joined with their outcome at this horizon.
    # journal._JournalConnection.execute converts ? -> %s for postgres
    # automatically, so we always write the sqlite-style placeholders.
    with journal._connect() as conn:
        cursor = conn.execute(
            """
            SELECT d.id AS decision_id,
                   d.action,
                   d.payload_json,
                   o.direction_correct,
                   o.move_points,
                   d.created_at
            FROM decisions d
            JOIN outcomes o ON o.decision_id = d.id
            WHERE o.horizon_minutes = ?
              AND d.created_at >= ?
              AND o.direction_correct IS NOT NULL
            """,
            (horizon_minutes, cutoff),
        )
        rows = cursor.fetchall()

    agent_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "samples": 0,
            "hits": 0,
            "confidence_sum": 0.0,
            "confidence_weighted_hits": 0.0,
            "confidence_weight_total": 0.0,
            "confidence_when_right_sum": 0.0,
            "confidence_when_right_count": 0,
            "confidence_when_wrong_sum": 0.0,
            "confidence_when_wrong_count": 0,
            "net_move_when_following_sum": 0.0,
            "net_move_when_following_count": 0,
        }
    )
    decisions_processed = 0
    for row in rows:
        # Postgres returns dict-like rows; sqlite uses tuple by default.
        if isinstance(row, dict):
            payload_text = row.get("payload_json")
            move_points = float(row.get("move_points") or 0.0)
        else:
            payload_text = row[2]
            move_points = float(row[4] or 0.0)
        if payload_text is None:
            continue
        if isinstance(payload_text, str):
            try:
                payload = json.loads(payload_text)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        else:
            payload = payload_text
        signal = payload.get("signal") or {}
        agent_decisions = signal.get("agent_decisions") or []
        # Realised direction at the horizon: +1 if price went up, -1 if down.
        realized = 1 if move_points > 0 else (-1 if move_points < 0 else 0)
        if realized == 0:
            continue
        for agent_entry in agent_decisions:
            name = agent_entry.get("agent")
            bias_raw = agent_entry.get("bias")
            confidence = float(agent_entry.get("confidence") or 0)
            if not name:
                continue
            # bias may be serialised as either the enum value ("BUY") or
            # the full repr "Bias.BUY" depending on asdict + custom encoders.
            if isinstance(bias_raw, dict) and "value" in bias_raw:
                bias = bias_raw["value"]
            else:
                bias = str(bias_raw or "").upper()
                if "BIAS." in bias:
                    bias = bias.split(".")[-1]
            if bias not in {"BUY", "SELL"}:
                continue
            agent_direction = 1 if bias == "BUY" else -1
            is_hit = agent_direction == realized
            stats = agent_stats[name]
            stats["samples"] += 1
            stats["confidence_sum"] += confidence
            stats["confidence_weight_total"] += confidence
            if is_hit:
                stats["hits"] += 1
                stats["confidence_weighted_hits"] += confidence
                stats["confidence_when_right_sum"] += confidence
                stats["confidence_when_right_count"] += 1
            else:
                stats["confidence_when_wrong_sum"] += confidence
                stats["confidence_when_wrong_count"] += 1
            stats["net_move_when_following_sum"] += agent_direction * move_points
            stats["net_move_when_following_count"] += 1
        decisions_processed += 1

    agents_report = {}
    for name, stats in agent_stats.items():
        samples = stats["samples"]
        if samples == 0:
            continue
        hits = stats["hits"]
        hit_rate = 100.0 * hits / samples
        conf_weighted = (
            100.0 * stats["confidence_weighted_hits"] / stats["confidence_weight_total"]
            if stats["confidence_weight_total"] > 0
            else None
        )
        right_count = stats["confidence_when_right_count"]
        wrong_count = stats["confidence_when_wrong_count"]
        net_count = stats["net_move_when_following_count"]
        agents_report[name] = {
            "samples": samples,
            "hits": hits,
            "hit_rate_pct": round(hit_rate, 2),
            "confidence_weighted_hit_rate_pct": (
                round(conf_weighted, 2) if conf_weighted is not None else None
            ),
            "avg_confidence_when_right": (
                round(stats["confidence_when_right_sum"] / right_count, 2)
                if right_count
                else None
            ),
            "avg_confidence_when_wrong": (
                round(stats["confidence_when_wrong_sum"] / wrong_count, 2)
                if wrong_count
                else None
            ),
            "avg_confidence": (
                round(stats["confidence_sum"] / samples, 2) if samples else None
            ),
            "net_move_points_when_following": (
                round(stats["net_move_when_following_sum"] / net_count, 4)
                if net_count
                else None
            ),
            "low_sample": samples < min_samples,
        }

    # Sort the verdicts by hit_rate descending for quick scanning.
    ranked = sorted(
        agents_report.items(),
        key=lambda kv: (-(kv[1]["hit_rate_pct"] or 0.0), -(kv[1]["samples"] or 0)),
    )
    return {
        "status": "agent-performance-ready",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "horizon_minutes": horizon_minutes,
        "lookback_days": lookback_days,
        "min_samples": min_samples,
        "decisions_with_outcome": decisions_processed,
        "agents": {name: report for name, report in ranked},
    }


def _format_table(report: dict[str, Any]) -> str:
    header = (
        f"{'agent':30s} {'samples':>8s} {'hit_rate':>9s} {'cw_hit':>8s} "
        f"{'avg_conf':>9s} {'when_right':>11s} {'when_wrong':>11s} "
        f"{'avg_move':>9s}"
    )
    lines = [header, "-" * len(header)]
    for name, row in report["agents"].items():
        flag = " *" if row.get("low_sample") else "  "
        lines.append(
            f"{name:30s} {row['samples']:>8d} "
            f"{row['hit_rate_pct']:>8.2f}% "
            f"{(row['confidence_weighted_hit_rate_pct'] or 0):>7.2f}% "
            f"{(row['avg_confidence'] or 0):>9.2f} "
            f"{(row['avg_confidence_when_right'] or 0):>11.2f} "
            f"{(row['avg_confidence_when_wrong'] or 0):>11.2f} "
            f"{(row['net_move_points_when_following'] or 0):>9.4f}{flag}"
        )
    lines.append("")
    lines.append(
        f"horizon={report['horizon_minutes']}min "
        f"lookback={report['lookback_days']}d "
        f"decisions={report['decisions_with_outcome']} "
        f"min_samples={report['min_samples']}  (* = low sample)"
    )
    return "\n".join(lines)


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(
        description="Per-agent prediction accuracy from journal."
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON_MINUTES,
        help="Outcome horizon in minutes (15, 60, 240, 1440). Default 60.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Lookback window in days. Default 30.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=20,
        help="Mark agents below this sample count as low-confidence.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/agent_performance.json",
        help="Path for JSON report (writes alongside stdout table).",
    )
    args = parser.parse_args()

    report = build_agent_performance_report(
        horizon_minutes=args.horizon,
        lookback_days=args.days,
        min_samples=args.min_samples,
    )
    print(_format_table(report))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {output} ({os.path.getsize(output)} bytes)")


if __name__ == "__main__":
    main()
