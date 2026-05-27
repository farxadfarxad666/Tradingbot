"""Pattern detector — formalizes the structural edge thesis found in hour-12 deep dive.

ALL HOURS BELOW ARE REAL UTC (source: `decisions.created_at` via Python `datetime.now(timezone.utc)`).
Do NOT confuse with broker-server hours from `deal_events.deal_time` (XM EEST = real_UTC + 3h);
the bear killer trades show as "21:00" in server log but happened at 18:00 real UTC.

GOLDMINE pattern (hour-12 UTC deep dive, 13/13 wins, +442.27 PnL):
- H1 EMA50 < EMA200            (confirmed bear structure)
- ADX H1 >= 35                  (strong trend regime)
- price near/below H1 EMA50    (continuation pullback)
- entry_hour_utc in {12-17}    (NY pre-data window — optional bonus)

KILLER pattern (hour-18 UTC entries = "21:00 broker EEST", 0/5 wins, -212.65):
- Same bear setup
- entry_hour_utc = 18          (late-NY SELL trapped by overnight gap up; broker stamp shows 21)
- existing same-direction pyramid (basket holding through rollover)

INVERSE BULL pattern (symmetry — gold can rally too):
- H1 EMA50 > EMA200            (bull structure)
- ADX H1 >= 35
- price above H1 EMA50

Usage:
    from xauusd_system.research.pattern_detector import classify_decision, PatternKind
    from xauusd_system.journal import TradeJournal

    journal = TradeJournal()
    for row in journal.fetch_decisions(limit=200):
        kind, signature = classify_decision(row.payload, row.created_at)
        print(f"{row.id}  {kind.name:<20} {signature}")

CLI:
    PYTHONPATH=src python -m xauusd_system.research.pattern_detector
    PYTHONPATH=src python -m xauusd_system.research.pattern_detector --matched-only
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from xauusd_system.research.journal_db import connect_journal, journal_source_exists, journal_source_name


DEFAULT_DB = Path("data/journal/trades.sqlite3")
DEFAULT_REPORT = Path("artifacts/pattern_detector_report.json")

# Tunable thresholds — adjust based on walk-forward / A/B before production use
ADX_STRONG_THRESHOLD = 35.0     # H1 ADX above this = trending (not chop)
ADX_MODERATE_THRESHOLD = 20.0   # H1 ADX above this but below STRONG = moderate trend
EMA_GAP_MIN_POINTS = 20.0       # min separation between EMA50/EMA200 to call structure "clean"
PRICE_NEAR_EMA50_TOLERANCE_PCT = 0.3  # 0.3% from EMA50 = "near"

# Session windows in REAL UTC. Source of truth = `decisions.created_at` (Python `datetime.now(timezone.utc)`).
# IMPORTANT: do NOT confuse with `deal_events.deal_time` which is broker server time mis-stamped as +00:00
# (XM EEST = GMT+3). See bridge.md 14:23 (Codex confirmed) for the timezone bug in mt5_connector.py:40.
NY_OVERLAP_HOURS = {12, 13, 14, 15, 16}
NY_LATE_HOURS = {17, 18, 19, 20}
# Killer hour identified from matched-trade analysis (5 of 5 SELL stops hit overnight).
# In `decisions.created_at` UTC this corresponds to hour 18 UTC (= broker server hour 21 = "21:00 EEST").
# Until mt5_connector.py is patched UTC-aware, both 18 and 21 should be blocked in runtime config
# to cover both time-source semantics.
OVERNIGHT_RISK_HOUR_UTC = 18  # real UTC, matches decisions.created_at; broker server = 21


class PatternKind(str, Enum):
    BEAR_PYRAMID = "bear_pyramid"        # canonical goldmine pattern (SELL on bear continuation)
    BULL_PYRAMID = "bull_pyramid"        # inverse — BUY on bull continuation
    BEAR_OVERNIGHT_RISK = "bear_overnight_risk"  # bear setup at OVERNIGHT_RISK_HOUR_UTC (=18 real UTC, =21 broker EEST)
    BULL_OVERNIGHT_RISK = "bull_overnight_risk"  # bull setup at same overnight risk hour (symmetric)
    MIXED_CHOP = "mixed_chop"            # mixed structure or weak ADX — no clean pattern
    INCOMPLETE_DATA = "incomplete_data"   # missing metadata


@dataclass(frozen=True)
class PatternSignature:
    kind: PatternKind
    direction: str  # "BUY" | "SELL" | "NEUTRAL"
    trend_strength: str  # "strong" | "moderate" | "weak"
    in_ny_overlap: bool
    in_ny_late: bool
    is_overnight_risk_hour: bool
    ema50_h1: float | None
    ema200_h1: float | None
    adx_h1: float | None
    rsi_m15: float | None
    price: float | None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "direction": self.direction,
            "trend_strength": self.trend_strength,
            "in_ny_overlap": self.in_ny_overlap,
            "in_ny_late": self.in_ny_late,
            "is_overnight_risk_hour": self.is_overnight_risk_hour,
            "ema50_h1": self.ema50_h1,
            "ema200_h1": self.ema200_h1,
            "adx_h1": self.adx_h1,
            "rsi_m15": self.rsi_m15,
            "price": self.price,
            "notes": self.notes,
        }


def _extract_technical_metadata(payload: dict) -> dict[str, float | None]:
    """Pull H1 EMA/ADX + M15 RSI from journal'ed decision payload."""
    signal = payload.get("signal", {}) if isinstance(payload, dict) else {}
    for agent in signal.get("agent_decisions", []):
        if agent.get("agent") == "technical":
            md = agent.get("metadata") or {}
            return {
                "ema50_h1": md.get("ema50_h1"),
                "ema200_h1": md.get("ema200_h1"),
                "adx_h1": md.get("adx_h1"),
                "rsi_m15": md.get("rsi_m15"),
                "support_m15": md.get("support_m15"),
                "resistance_m15": md.get("resistance_m15"),
            }
    return {"ema50_h1": None, "ema200_h1": None, "adx_h1": None, "rsi_m15": None}


def classify_decision(payload: dict, created_at_iso: str, current_price: float | None = None) -> PatternSignature:
    """Classify a single journal'ed decision into a pattern kind."""
    md = _extract_technical_metadata(payload)
    ema50 = md.get("ema50_h1")
    ema200 = md.get("ema200_h1")
    adx = md.get("adx_h1")
    rsi = md.get("rsi_m15")

    # Hour bucket
    try:
        text = created_at_iso.replace("Z", "+00:00") if created_at_iso.endswith("Z") else created_at_iso
        hour = datetime.fromisoformat(text).astimezone(timezone.utc).hour
    except (ValueError, TypeError, AttributeError):
        hour = -1

    in_overlap = hour in NY_OVERLAP_HOURS
    in_late = hour in NY_LATE_HOURS
    is_risk_hour = hour == OVERNIGHT_RISK_HOUR_UTC

    # Price — prefer explicit price arg, else fallback to payload's signal price
    price = current_price
    if price is None:
        price = payload.get("signal", {}).get("price") if isinstance(payload, dict) else None
    if price is None:
        # Try top-level
        price = payload.get("price") if isinstance(payload, dict) else None

    # Incomplete data
    if ema50 is None or ema200 is None or adx is None:
        return PatternSignature(
            kind=PatternKind.INCOMPLETE_DATA,
            direction="NEUTRAL",
            trend_strength="weak",
            in_ny_overlap=in_overlap,
            in_ny_late=in_late,
            is_overnight_risk_hour=is_risk_hour,
            ema50_h1=ema50, ema200_h1=ema200, adx_h1=adx,
            rsi_m15=rsi, price=price,
            notes=["missing technical metadata"],
        )

    # Trend strength
    if adx >= ADX_STRONG_THRESHOLD:
        strength = "strong"
    elif adx >= ADX_MODERATE_THRESHOLD:
        strength = "moderate"
    else:
        strength = "weak"

    # EMA gap (separation between EMA50 and EMA200)
    ema_gap = abs(ema50 - ema200)
    structure_clean = ema_gap >= EMA_GAP_MIN_POINTS

    notes: list[str] = []
    if not structure_clean:
        notes.append(f"thin EMA gap ({ema_gap:.1f} < {EMA_GAP_MIN_POINTS} pts) — structure not clean")

    # Determine kind
    if strength == "weak":
        return PatternSignature(
            kind=PatternKind.MIXED_CHOP, direction="NEUTRAL", trend_strength=strength,
            in_ny_overlap=in_overlap, in_ny_late=in_late, is_overnight_risk_hour=is_risk_hour,
            ema50_h1=ema50, ema200_h1=ema200, adx_h1=adx, rsi_m15=rsi, price=price,
            notes=notes + ["ADX too low for clean trend"],
        )

    if not structure_clean:
        return PatternSignature(
            kind=PatternKind.MIXED_CHOP, direction="NEUTRAL", trend_strength=strength,
            in_ny_overlap=in_overlap, in_ny_late=in_late, is_overnight_risk_hour=is_risk_hour,
            ema50_h1=ema50, ema200_h1=ema200, adx_h1=adx, rsi_m15=rsi, price=price,
            notes=notes,
        )

    # Bear setup: ema50 < ema200 AND ADX strong
    if ema50 < ema200 and strength == "strong":
        if is_risk_hour:
            return PatternSignature(
                kind=PatternKind.BEAR_OVERNIGHT_RISK, direction="SELL", trend_strength=strength,
                in_ny_overlap=in_overlap, in_ny_late=in_late, is_overnight_risk_hour=True,
                ema50_h1=ema50, ema200_h1=ema200, adx_h1=adx, rsi_m15=rsi, price=price,
                notes=notes + [f"bear setup at hour {OVERNIGHT_RISK_HOUR_UTC} UTC — overnight gap risk; session_gate should block"],
            )
        return PatternSignature(
            kind=PatternKind.BEAR_PYRAMID, direction="SELL", trend_strength=strength,
            in_ny_overlap=in_overlap, in_ny_late=in_late, is_overnight_risk_hour=False,
            ema50_h1=ema50, ema200_h1=ema200, adx_h1=adx, rsi_m15=rsi, price=price,
            notes=notes + ([f"NY overlap window — goldmine zone"] if in_overlap else []),
        )

    # Bull setup: ema50 > ema200 AND ADX strong
    if ema50 > ema200 and strength == "strong":
        if is_risk_hour:
            return PatternSignature(
                kind=PatternKind.BULL_OVERNIGHT_RISK, direction="BUY", trend_strength=strength,
                in_ny_overlap=in_overlap, in_ny_late=in_late, is_overnight_risk_hour=True,
                ema50_h1=ema50, ema200_h1=ema200, adx_h1=adx, rsi_m15=rsi, price=price,
                notes=notes + [f"bull setup at hour {OVERNIGHT_RISK_HOUR_UTC} UTC — symmetric overnight risk"],
            )
        return PatternSignature(
            kind=PatternKind.BULL_PYRAMID, direction="BUY", trend_strength=strength,
            in_ny_overlap=in_overlap, in_ny_late=in_late, is_overnight_risk_hour=False,
            ema50_h1=ema50, ema200_h1=ema200, adx_h1=adx, rsi_m15=rsi, price=price,
            notes=notes,
        )

    # Moderate strength — degrade to chop (we explicitly want STRONG trend for the edge)
    return PatternSignature(
        kind=PatternKind.MIXED_CHOP, direction="NEUTRAL", trend_strength=strength,
        in_ny_overlap=in_overlap, in_ny_late=in_late, is_overnight_risk_hour=is_risk_hour,
        ema50_h1=ema50, ema200_h1=ema200, adx_h1=adx, rsi_m15=rsi, price=price,
        notes=notes + ["moderate-but-not-strong trend — no goldmine signature"],
    )


def scan_journal(db_path: Path = DEFAULT_DB, *, matched_only: bool = False) -> dict[str, Any]:
    """Scan all journal'ed decisions and classify each by pattern."""
    if not journal_source_exists(db_path):
        raise FileNotFoundError(f"Journal DB not found: {db_path}")

    pattern_counts: Counter = Counter()
    pattern_pnl: dict[str, float] = {}  # actual realized PnL by pattern kind
    pattern_trades: dict[str, int] = {}  # number of trades by pattern kind
    pattern_wins: dict[str, int] = {}
    examples: dict[str, list[dict]] = {}

    with connect_journal(db_path) as conn:
        # Resolve matched position_ids if requested
        matched_pos_ids: set[str] = set()
        if matched_only:
            matched_pos_ids = {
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
            # Build decision_id -> position_id from execution_order_id linkage
            order_to_position: dict[str, str] = {}
            for r in conn.execute(
                "SELECT order_id, position_id FROM deal_events WHERE entry = 'IN'"
            ):
                if r["order_id"]:
                    order_to_position[r["order_id"]] = r["position_id"]

            # OUT PnL aggregation by position_id
            position_pnl: dict[str, float] = {}
            for r in conn.execute(
                "SELECT position_id, profit, commission, swap FROM deal_events WHERE entry = 'OUT'"
            ):
                pid = r["position_id"]
                position_pnl[pid] = position_pnl.get(pid, 0.0) + float(r["profit"] or 0) + float(r["commission"] or 0) + float(r["swap"] or 0)

        scanned = 0
        for row in conn.execute(
            "SELECT id, created_at, execution_order_id, payload_json FROM decisions ORDER BY id"
        ):
            payload_text = row["payload_json"]
            if not payload_text:
                continue
            try:
                payload = json.loads(payload_text)
            except json.JSONDecodeError:
                continue

            order_id = row["execution_order_id"]

            if matched_only:
                if not order_id or order_id not in order_to_position:
                    continue
                pos_id = order_to_position[order_id]
                if pos_id not in matched_pos_ids:
                    continue

            scanned += 1
            sig = classify_decision(payload, row["created_at"])
            pattern_counts[sig.kind.value] += 1

            # Attach realized PnL if matched
            if matched_only and order_id and order_id in order_to_position:
                pos_id = order_to_position[order_id]
                pnl = position_pnl.get(pos_id, 0.0)
                pattern_pnl[sig.kind.value] = pattern_pnl.get(sig.kind.value, 0.0) + pnl
                pattern_trades[sig.kind.value] = pattern_trades.get(sig.kind.value, 0) + 1
                if pnl > 0:
                    pattern_wins[sig.kind.value] = pattern_wins.get(sig.kind.value, 0) + 1

            # Keep first 2 examples per pattern kind
            examples.setdefault(sig.kind.value, [])
            if len(examples[sig.kind.value]) < 2:
                examples[sig.kind.value].append({
                    "decision_id": row["id"],
                    "created_at": row["created_at"],
                    "signature": sig.to_dict(),
                })

    # Aggregate
    pattern_summary = {}
    for kind, count in pattern_counts.most_common():
        trades = pattern_trades.get(kind, 0)
        wins = pattern_wins.get(kind, 0)
        pnl = pattern_pnl.get(kind, 0.0)
        winrate = (100.0 * wins / trades) if trades else 0.0
        pattern_summary[kind] = {
            "decisions": count,
            "matched_trades": trades,
            "wins": wins,
            "winrate_pct": round(winrate, 2),
            "net_pnl": round(pnl, 2),
            "avg_pnl_per_trade": round(pnl / trades, 2) if trades else 0.0,
        }

    return {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "db_path": journal_source_name(db_path),
        "matched_only": matched_only,
        "decisions_scanned": scanned,
        "pattern_summary": pattern_summary,
        "examples": examples,
        "thresholds": {
            "adx_strong": ADX_STRONG_THRESHOLD,
            "adx_moderate": ADX_MODERATE_THRESHOLD,
            "ema_gap_min_points": EMA_GAP_MIN_POINTS,
            "ny_overlap_hours": sorted(NY_OVERLAP_HOURS),
            "ny_late_hours": sorted(NY_LATE_HOURS),
            "overnight_risk_hour": OVERNIGHT_RISK_HOUR_UTC,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify journal'ed decisions by structural pattern")
    parser.add_argument("--matched-only", action="store_true", help="Only count decisions that produced matched roundtrip trades")
    parser.add_argument("--out", default=str(DEFAULT_REPORT), help="Output JSON path")
    args = parser.parse_args()

    report = scan_journal(matched_only=args.matched_only)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Pattern report written to {out_path}")
    print(f"Mode: matched_only={args.matched_only}")
    print(f"Decisions scanned: {report['decisions_scanned']}")
    print()
    print("Pattern summary:")
    print(f"{'pattern':<25} {'decis':>6} {'trades':>7} {'wins':>5} {'winr%':>6} {'net_pnl':>10}")
    for kind, stats in report["pattern_summary"].items():
        print(
            f"  {kind:<23} {stats['decisions']:>6} "
            f"{stats['matched_trades']:>7} {stats['wins']:>5} "
            f"{stats['winrate_pct']:>6.1f} {stats['net_pnl']:>+10.2f}"
        )


if __name__ == "__main__":
    main()
