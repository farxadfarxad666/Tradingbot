"""Simulate session-gate / pyramiding-cooldown policies against journal'ed matched trades.

Read-only. Takes the existing matched-decision deals and computes what PnL would be
under various block policies (block certain entry hours, anti-pyramid cooldown after N UTC).
Use this to validate session-gate parameters BEFORE review ships the patch.

Run:
    python -m xauusd_system.research.session_gate_simulator
    python -m xauusd_system.research.session_gate_simulator --block-hours 21
    python -m xauusd_system.research.session_gate_simulator --block-hours 21,9,10,11
    python -m xauusd_system.research.session_gate_simulator --no-pyramid-after 19
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from xauusd_system.research.journal_db import connect_journal, journal_source_exists


DEFAULT_DB = Path("data/journal/trades.sqlite3")
DEFAULT_REPORT = Path("artifacts/session_gate_simulation.json")


@dataclass
class Trade:
    position_id: str
    entry_time: datetime
    direction: str  # BUY / SELL
    entry_price: float
    volume: float
    exit_time: datetime | None
    exit_price: float | None
    profit_pnl: float  # combined profit + commission + swap

    @property
    def entry_hour(self) -> int:
        return self.entry_time.hour

    @property
    def is_winning(self) -> bool:
        return self.profit_pnl > 0


def _parse_utc(value: str) -> datetime:
    text = value.replace("Z", "+00:00") if value.endswith("Z") else value
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def load_matched_trades(db_path: Path = DEFAULT_DB) -> list[Trade]:
    """Load all matched-decision roundtrip trades from journal."""
    if not journal_source_exists(db_path):
        raise FileNotFoundError(f"Journal DB not found: {db_path}")

    trades: list[Trade] = []
    with connect_journal(db_path) as conn:
        # All matched IN entries
        in_rows = conn.execute(
            """
            SELECT position_id, deal_time, action, price, volume
            FROM deal_events
            WHERE entry = 'IN' AND magic = 260427 AND comment LIKE '%xauusd%'
              AND order_id IN (
                SELECT execution_order_id FROM decisions
                WHERE execution_order_id IS NOT NULL
              )
            ORDER BY deal_time
            """
        ).fetchall()

        # Aggregate OUT deals per position
        out_by_pos: dict[str, dict] = {}
        for r in conn.execute(
            """
            SELECT position_id, deal_time, price, profit, commission, swap
            FROM deal_events WHERE entry = 'OUT'
            """
        ):
            pid = r["position_id"]
            existing = out_by_pos.get(pid, {"profit": 0.0, "last_time": None, "last_price": None})
            existing["profit"] += float(r["profit"] or 0) + float(r["commission"] or 0) + float(r["swap"] or 0)
            if existing["last_time"] is None or (r["deal_time"] and r["deal_time"] > existing["last_time"]):
                existing["last_time"] = r["deal_time"]
                existing["last_price"] = r["price"]
            out_by_pos[pid] = existing

        for r in in_rows:
            pid = r["position_id"]
            out = out_by_pos.get(pid)
            if out is None:
                continue  # position still open
            try:
                trades.append(Trade(
                    position_id=pid,
                    entry_time=_parse_utc(r["deal_time"]),
                    direction=r["action"],
                    entry_price=float(r["price"]),
                    volume=float(r["volume"]),
                    exit_time=_parse_utc(out["last_time"]) if out["last_time"] else None,
                    exit_price=float(out["last_price"]) if out["last_price"] else None,
                    profit_pnl=out["profit"],
                ))
            except (ValueError, TypeError):
                continue
    return trades


def simulate(
    trades: list[Trade],
    *,
    block_hours: set[int] | None = None,
    no_pyramid_after_hour: int | None = None,
) -> dict:
    """Simulate what PnL would be if given trades were blocked by policy.

    Args:
        trades: list of matched roundtrip trades.
        block_hours: set of UTC hours where new entries are blocked.
        no_pyramid_after_hour: after this UTC hour, block new entries in same direction
            if a position in that direction is already open at the entry candidate's
            entry_time. (None = disabled.)
    """
    block_hours = block_hours or set()

    kept: list[Trade] = []
    blocked_by_hour: list[Trade] = []
    blocked_by_pyramid: list[Trade] = []

    # Track open positions (by direction) as we iterate chronologically
    trades_sorted = sorted(trades, key=lambda t: t.entry_time)
    open_buy: list[Trade] = []
    open_sell: list[Trade] = []

    for trade in trades_sorted:
        # Clean up positions that closed before this entry
        open_buy = [t for t in open_buy if t.exit_time and t.exit_time > trade.entry_time]
        open_sell = [t for t in open_sell if t.exit_time and t.exit_time > trade.entry_time]

        # 1. Block by hour
        if trade.entry_hour in block_hours:
            blocked_by_hour.append(trade)
            continue

        # 2. Anti-pyramid after specified hour
        if no_pyramid_after_hour is not None and trade.entry_hour >= no_pyramid_after_hour:
            same_dir_open = open_buy if trade.direction == "BUY" else open_sell
            if same_dir_open:
                blocked_by_pyramid.append(trade)
                continue

        kept.append(trade)
        if trade.direction == "BUY":
            open_buy.append(trade)
        else:
            open_sell.append(trade)

    def _stats(group: list[Trade]) -> dict:
        if not group:
            return {"trades": 0, "wins": 0, "losses": 0, "winrate_pct": 0.0,
                    "net_pnl": 0.0, "avg_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0}
        wins = sum(1 for t in group if t.is_winning)
        losses = sum(1 for t in group if t.profit_pnl < 0)
        gross_profit = sum(t.profit_pnl for t in group if t.profit_pnl > 0)
        gross_loss = sum(t.profit_pnl for t in group if t.profit_pnl < 0)
        net = sum(t.profit_pnl for t in group)
        return {
            "trades": len(group),
            "wins": wins,
            "losses": losses,
            "winrate_pct": round(100.0 * wins / (wins + losses), 2) if (wins + losses) else 0.0,
            "net_pnl": round(net, 2),
            "avg_pnl": round(net / len(group), 2),
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2),
            "profit_factor": round(gross_profit / abs(gross_loss), 2) if gross_loss else 0.0,
        }

    baseline = _stats(trades)
    after_policy = _stats(kept)

    return {
        "policy": {
            "block_hours_utc": sorted(block_hours),
            "no_pyramid_after_hour": no_pyramid_after_hour,
        },
        "baseline_all_trades": baseline,
        "after_policy_kept": after_policy,
        "blocked_by_hour": _stats(blocked_by_hour),
        "blocked_by_pyramid": _stats(blocked_by_pyramid),
        "improvement": {
            "net_pnl_delta": round(after_policy["net_pnl"] - baseline["net_pnl"], 2),
            "net_pnl_delta_pct": round(100.0 * (after_policy["net_pnl"] - baseline["net_pnl"]) / abs(baseline["net_pnl"]), 2) if baseline["net_pnl"] else 0.0,
            "winrate_delta_pp": round(after_policy["winrate_pct"] - baseline["winrate_pct"], 2),
            "avg_pnl_delta": round(after_policy["avg_pnl"] - baseline["avg_pnl"], 2),
            "trades_dropped": baseline["trades"] - after_policy["trades"],
        },
    }


def parse_hours(text: str) -> set[int]:
    if not text:
        return set()
    return {int(p.strip()) for p in text.split(",") if p.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate session-gate / pyramiding-cooldown policies")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Path to trades.sqlite3")
    parser.add_argument("--block-hours", default="", help="Comma-separated UTC hours to block (e.g. 21 or 21,9,10)")
    parser.add_argument("--no-pyramid-after", type=int, default=None,
                        help="After this UTC hour, block new entries in already-open direction")
    parser.add_argument("--out", default=str(DEFAULT_REPORT), help="Output JSON path")
    parser.add_argument("--scenarios", action="store_true",
                        help="Run a preset of common scenarios for quick comparison")
    args = parser.parse_args()

    trades = load_matched_trades(Path(args.db))
    print(f"Loaded {len(trades)} matched roundtrip trades")

    if args.scenarios:
        scenarios = [
            ("baseline", set(), None),
            ("block_h21", {21}, None),
            ("block_h21_and_pyramid_after_19", {21}, 19),
            ("block_h9_h10_h11", {9, 10, 11}, None),
            ("ny_only_block_others", set(range(0, 12)) | set(range(17, 24)), None),
            ("ny_overlap_only_12_17", set(range(0, 12)) | set(range(17, 24)), None),
        ]
        reports = {}
        for name, blocks, no_pyr in scenarios:
            reports[name] = simulate(trades, block_hours=blocks, no_pyramid_after_hour=no_pyr)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"\nScenario comparison written to {args.out}\n")
        print(f"{'scenario':<35} {'kept':>5} {'winr%':>6} {'net':>9} {'delta':>9}")
        for name, rep in reports.items():
            k = rep["after_policy_kept"]
            d = rep["improvement"]
            print(f"  {name:<33} {k['trades']:>5} {k['winrate_pct']:>6.1f} {k['net_pnl']:>+9.2f} {d['net_pnl_delta']:>+9.2f}")
    else:
        report = simulate(
            trades,
            block_hours=parse_hours(args.block_hours),
            no_pyramid_after_hour=args.no_pyramid_after,
        )
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nReport written to {args.out}")
        print()
        print(f"Baseline (all {report['baseline_all_trades']['trades']} trades):")
        b = report["baseline_all_trades"]
        print(f"  winrate={b['winrate_pct']:.1f}%  net=${b['net_pnl']:+.2f}  pf={b['profit_factor']:.2f}")
        print(f"\nAfter policy (block_hours={sorted(parse_hours(args.block_hours))}, "
              f"no_pyramid_after={args.no_pyramid_after}):")
        k = report["after_policy_kept"]
        print(f"  trades kept={k['trades']}  winrate={k['winrate_pct']:.1f}%  net=${k['net_pnl']:+.2f}  pf={k['profit_factor']:.2f}")
        print(f"\nImprovement: net_pnl_delta=${report['improvement']['net_pnl_delta']:+.2f} "
              f"({report['improvement']['net_pnl_delta_pct']:+.1f}%), "
              f"winrate +{report['improvement']['winrate_delta_pp']:.1f}pp, "
              f"{report['improvement']['trades_dropped']} trades dropped")


if __name__ == "__main__":
    main()
