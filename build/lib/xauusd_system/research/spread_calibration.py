"""Spread calibration — derive real session-spread bands from journal'ed `spread_at_send`.

Reads every `decisions.spread_at_send` value, buckets by UTC session,
computes percentiles. Output: calibrated `SESSION_SPREAD_POINTS` table to plug into
`cost_model.py` instead of hand-estimated bands.

Read-only. Run:
    PYTHONPATH=src python -m xauusd_system.research.spread_calibration
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from xauusd_system.research.cost_model import (
    DEFAULT_SESSION_SPREAD_POINTS,
    classify_session_utc,
)
from xauusd_system.research.journal_db import connect_journal, journal_source_exists


DEFAULT_DB = Path("data/journal/trades.sqlite3")
DEFAULT_REPORT = Path("artifacts/spread_calibration.json")

# XAUUSD: 1 point = 0.01 price units. Journal stores spread_at_send in PRICE UNITS.
POINT_SIZE = 0.01


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(pct / 100.0 * (len(s) - 1)))))
    return s[k]


def _parse_utc(value: str) -> datetime:
    text = value.replace("Z", "+00:00") if value.endswith("Z") else value
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def calibrate(db_path: Path = DEFAULT_DB) -> dict:
    if not journal_source_exists(db_path):
        raise FileNotFoundError(f"Journal DB not found: {db_path}")

    by_session: dict[str, list[float]] = defaultdict(list)
    total_rows = 0
    valid_rows = 0

    with connect_journal(db_path) as conn:
        for row in conn.execute(
            "SELECT created_at, spread_at_send FROM decisions WHERE spread_at_send IS NOT NULL"
        ):
            total_rows += 1
            try:
                ts = _parse_utc(row["created_at"])
                spread_price = float(row["spread_at_send"])
            except (ValueError, TypeError):
                continue
            if spread_price <= 0:
                continue
            # Convert price to points
            spread_points = spread_price / POINT_SIZE
            session = classify_session_utc(ts)
            by_session[session].append(spread_points)
            valid_rows += 1

    sessions_report: dict[str, dict] = {}
    for session, samples in sorted(by_session.items()):
        sessions_report[session] = {
            "samples": len(samples),
            "min": round(min(samples), 1),
            "p10": round(_percentile(samples, 10), 1),
            "p25": round(_percentile(samples, 25), 1),
            "p50": round(statistics.median(samples), 1),
            "mean": round(statistics.fmean(samples), 1),
            "p75": round(_percentile(samples, 75), 1),
            "p90": round(_percentile(samples, 90), 1),
            "p95": round(_percentile(samples, 95), 1),
            "max": round(max(samples), 1),
            "estimated_band": DEFAULT_SESSION_SPREAD_POINTS.get(session, (None, None)),
            "calibrated_band_p25_p75": (
                round(_percentile(samples, 25), 1),
                round(_percentile(samples, 75), 1),
            ),
            "calibrated_band_p10_p90": (
                round(_percentile(samples, 10), 1),
                round(_percentile(samples, 90), 1),
            ),
        }

    return {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "total_decisions_with_spread": total_rows,
        "valid_samples": valid_rows,
        "by_session": sessions_report,
        "recommended_session_bands": {
            session: data["calibrated_band_p25_p75"]
            for session, data in sessions_report.items()
        },
        "interpretation_notes": [
            "spread_at_send stored in PRICE UNITS, converted to points via /0.01 (XAUUSD point size).",
            "p25/p75 band = typical range excluding outliers (good for cost_model default).",
            "p10/p90 band = wider tolerance for stress backtests.",
            "p95/max = worst-case spread (use for FTMO survival analysis).",
            "Compare 'estimated_band' (hand-set) vs 'calibrated_band' (data-derived) — divergence suggests recalibration.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate cost_model spread bands from journal data")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--out", default=str(DEFAULT_REPORT))
    args = parser.parse_args()

    report = calibrate(Path(args.db))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Spread calibration written to {args.out}")
    print(f"Samples: {report['valid_samples']} of {report['total_decisions_with_spread']} decisions with non-zero spread")
    print()
    print(
        f"{'session':<14} {'n':>5} {'p25':>6} {'p50':>6} {'mean':>6} {'p75':>6} {'p95':>6} "
        f"{'est_lo':>7} {'est_hi':>7}"
    )
    print("-" * 80)
    for session, d in report["by_session"].items():
        est_lo, est_hi = d["estimated_band"]
        est_lo_s = f"{est_lo}" if est_lo is not None else "-"
        est_hi_s = f"{est_hi}" if est_hi is not None else "-"
        print(
            f"  {session:<12} {d['samples']:>5} {d['p25']:>6.1f} {d['p50']:>6.1f} {d['mean']:>6.1f} "
            f"{d['p75']:>6.1f} {d['p95']:>6.1f} {est_lo_s:>7} {est_hi_s:>7}"
        )
    print()
    print("Recommended new cost_model.DEFAULT_SESSION_SPREAD_POINTS (p25, p75):")
    for session, (lo, hi) in report["recommended_session_bands"].items():
        print(f"  '{session}':  ({lo}, {hi})")


if __name__ == "__main__":
    main()
