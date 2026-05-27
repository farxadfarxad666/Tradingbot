"""Microstructure / session-aware analysis of journal'ed decisions and deals.

Read-only. Produces hourly + session winrate breakdown from `decisions` and
`deal_events` tables. Output: JSON report under `artifacts/`, suitable for
informing session-aware position sizing decisions.

Run as:
    python -m xauusd_system.research.session_analysis
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.research.journal_db import connect_journal, journal_source_exists, journal_source_name


DEFAULT_DB = Path("data/journal/trades.sqlite3")
DEFAULT_REPORT = Path("artifacts/session_analysis_report.json")


SESSIONS = [
    ("asian", 0, 7),
    ("london_open", 7, 9),
    ("london", 9, 12),
    ("ny_overlap", 12, 17),
    ("ny_late", 17, 22),
    ("rollover", 22, 24),
]


def _session_of(hour: int) -> str:
    for name, start, end in SESSIONS:
        if start <= hour < end:
            return name
    return "unknown"


@dataclass
class HourStats:
    hour: int
    session: str
    decisions: int = 0
    accepted: int = 0
    blocked: int = 0
    mean_spread: float = 0.0
    spread_p95: float = 0.0
    deals: int = 0
    wins: int = 0
    losses: int = 0
    gross_profit: float = 0.0
    gross_loss: float = 0.0

    @property
    def winrate(self) -> float:
        finished = self.wins + self.losses
        return (100.0 * self.wins / finished) if finished else 0.0

    @property
    def net_pnl(self) -> float:
        return self.gross_profit + self.gross_loss

    @property
    def profit_factor(self) -> float:
        return (self.gross_profit / abs(self.gross_loss)) if self.gross_loss else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hour": self.hour,
            "session": self.session,
            "decisions": self.decisions,
            "accepted": self.accepted,
            "blocked": self.blocked,
            "accept_rate_pct": round(100.0 * self.accepted / self.decisions, 2) if self.decisions else 0.0,
            "mean_spread_points": round(self.mean_spread, 2),
            "spread_p95_points": round(self.spread_p95, 2),
            "deals": self.deals,
            "wins": self.wins,
            "losses": self.losses,
            "winrate_pct": round(self.winrate, 2),
            "gross_profit": round(self.gross_profit, 2),
            "gross_loss": round(self.gross_loss, 2),
            "net_pnl": round(self.net_pnl, 2),
            "profit_factor": round(self.profit_factor, 2),
        }


def _parse_utc(value: str) -> datetime:
    text = value.replace("Z", "+00:00") if value.endswith("Z") else value
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = max(0, min(len(sorted_vals) - 1, int(round(pct / 100.0 * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def analyze(db_path: Path = DEFAULT_DB, *, matched_only: bool = False, by_entry_hour: bool = True) -> dict[str, Any]:
    """Analyze journal'ed decisions and deals grouped by hour/session.

    Args:
        db_path: path to trades.sqlite3, or the default logical journal source
            which uses PostgreSQL when DATABASE_URL is configured.
        matched_only: if True, only include OUT deals whose position was opened by a
            journal'ed `decision` (links `deal_events.order_id == decisions.execution_order_id`
            on IN deal, then aggregates the OUT deal PnL for the same position_id).
            This filters out orphan / manual / external trades, giving a clean view of the
            bot's own decision-driven performance. Default False = all bot deals.
        by_entry_hour: if True (default), group PnL by **entry** hour (when the position
            was opened — useful for session gate decisions). If False, group by exit hour.
    """
    if not journal_source_exists(db_path):
        raise FileNotFoundError(f"Journal DB not found: {db_path}")

    by_hour: dict[int, HourStats] = {
        hour: HourStats(hour=hour, session=_session_of(hour)) for hour in range(24)
    }
    spreads_by_hour: dict[int, list[float]] = defaultdict(list)

    with connect_journal(db_path) as conn:
        # Decisions: counts + spread observations
        for row in conn.execute(
            "SELECT created_at, spread, risk_allowed, execution_accepted FROM decisions"
        ):
            try:
                hour = _parse_utc(row["created_at"]).hour
            except (ValueError, TypeError):
                continue
            stats = by_hour[hour]
            stats.decisions += 1
            if row["risk_allowed"]:
                stats.accepted += 1
            else:
                stats.blocked += 1
            spread_val = row["spread"]
            if spread_val is not None:
                spreads_by_hour[hour].append(float(spread_val))

        if matched_only:
            # Build set of position_ids that originated from journal'ed decisions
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
            # Entry-hour lookup: position_id → IN deal_time
            entry_hour_by_pos: dict[str, int] = {}
            if by_entry_hour:
                for r in conn.execute(
                    "SELECT position_id, deal_time FROM deal_events WHERE entry = 'IN' AND position_id IN ({})".format(
                        ",".join("?" * len(matched_position_ids))
                    ),
                    list(matched_position_ids),
                ) if matched_position_ids else []:
                    try:
                        entry_hour_by_pos[r["position_id"]] = _parse_utc(r["deal_time"]).hour
                    except (ValueError, TypeError):
                        continue

        # Deal events: realized PnL on OUT deals (entry='OUT')
        out_query = "SELECT position_id, deal_time, profit, commission, swap FROM deal_events WHERE entry = 'OUT'"
        for row in conn.execute(out_query):
            position_id = row["position_id"]
            if matched_only and position_id not in matched_position_ids:
                continue
            try:
                if by_entry_hour and matched_only:
                    hour = entry_hour_by_pos.get(position_id)
                    if hour is None:
                        continue
                else:
                    hour = _parse_utc(row["deal_time"]).hour
            except (ValueError, TypeError):
                continue
            stats = by_hour[hour]
            stats.deals += 1
            realized = float(row["profit"] or 0) + float(row["commission"] or 0) + float(row["swap"] or 0)
            if realized > 0:
                stats.wins += 1
                stats.gross_profit += realized
            elif realized < 0:
                stats.losses += 1
                stats.gross_loss += realized

    for hour, samples in spreads_by_hour.items():
        if samples:
            by_hour[hour].mean_spread = sum(samples) / len(samples)
            by_hour[hour].spread_p95 = _percentile(samples, 95)

    by_session: dict[str, dict[str, float]] = defaultdict(lambda: {
        "decisions": 0, "accepted": 0, "deals": 0, "wins": 0, "losses": 0,
        "gross_profit": 0.0, "gross_loss": 0.0,
    })
    for stats in by_hour.values():
        agg = by_session[stats.session]
        agg["decisions"] += stats.decisions
        agg["accepted"] += stats.accepted
        agg["deals"] += stats.deals
        agg["wins"] += stats.wins
        agg["losses"] += stats.losses
        agg["gross_profit"] += stats.gross_profit
        agg["gross_loss"] += stats.gross_loss

    sessions_report: dict[str, dict[str, Any]] = {}
    for session_name, agg in by_session.items():
        finished = agg["wins"] + agg["losses"]
        winrate = (100.0 * agg["wins"] / finished) if finished else 0.0
        net = agg["gross_profit"] + agg["gross_loss"]
        pf = (agg["gross_profit"] / abs(agg["gross_loss"])) if agg["gross_loss"] else 0.0
        sessions_report[session_name] = {
            "decisions": int(agg["decisions"]),
            "accepted": int(agg["accepted"]),
            "accept_rate_pct": round(100.0 * agg["accepted"] / agg["decisions"], 2) if agg["decisions"] else 0.0,
            "deals": int(agg["deals"]),
            "winrate_pct": round(winrate, 2),
            "net_pnl": round(net, 2),
            "profit_factor": round(pf, 2),
        }

    report = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "db_path": journal_source_name(db_path),
        "mode": {
            "matched_only": matched_only,
            "by_entry_hour": by_entry_hour,
        },
        "by_hour": [by_hour[h].to_dict() for h in range(24)],
        "by_session": sessions_report,
        "summary": {
            "total_decisions": sum(s.decisions for s in by_hour.values()),
            "total_accepted": sum(s.accepted for s in by_hour.values()),
            "total_deals": sum(s.deals for s in by_hour.values()),
            "total_wins": sum(s.wins for s in by_hour.values()),
            "total_losses": sum(s.losses for s in by_hour.values()),
            "total_net_pnl": round(sum(s.net_pnl for s in by_hour.values()), 2),
        },
        "interpretation_notes": [
            "deal_time is MT5 server time; for XM that's GMT+2 or GMT+3 depending on DST. Adjust if you map to true UTC.",
            "Spread is stored in price units in `decisions.spread`; convert to points via symbol.point if needed.",
            "Wins/losses use combined (profit + commission + swap) per OUT deal; entries (IN) don't carry realized PnL.",
            "Hours with low decisions count (<20) have unreliable winrate — treat as 'insufficient sample'.",
            "matched_only=True filters to bot's own decision-driven positions (excludes orphans / external trades).",
            "by_entry_hour=True groups PnL by position-open hour (right for session-gate decisions).",
        ],
    }
    return report


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Session analysis on journal'ed trades")
    parser.add_argument("--matched-only", action="store_true", help="Filter to bot's own decision-driven positions")
    parser.add_argument("--exit-hour", action="store_true", help="Group by exit hour instead of entry hour (default: entry)")
    parser.add_argument("--out", type=str, default=str(DEFAULT_REPORT), help="Output JSON path")
    args = parser.parse_args()

    out_path = Path(args.out)
    report = analyze(matched_only=args.matched_only, by_entry_hour=not args.exit_hour)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Session analysis report written to {out_path}")
    print(f"Mode: matched_only={args.matched_only}, by_entry_hour={not args.exit_hour}")
    print()
    print("By-session summary:")
    for session_name, stats in sorted(report["by_session"].items()):
        print(
            f"  {session_name:<12} decisions={stats['decisions']:>5}  "
            f"accept_rate={stats['accept_rate_pct']:>5.1f}%  "
            f"deals={stats['deals']:>4}  "
            f"winrate={stats['winrate_pct']:>5.1f}%  "
            f"net_pnl={stats['net_pnl']:>+8.2f}  "
            f"pf={stats['profit_factor']:>4.2f}"
        )


if __name__ == "__main__":
    main()
