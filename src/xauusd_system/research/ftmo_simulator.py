"""FTMO Challenge Simulator — replays journal'ed matched trades against FTMO-style rules.

Answers the business question: "Would my strategy pass FTMO challenge today?"

FTMO rules emulated:
- Starting balance: $100,000 (configurable)
- Phase 1 — 30 days, 8% profit target, daily 5% loss limit, max 10% drawdown
- Phase 2 — 60 days, 5% profit target, daily 5% loss limit, max 10% drawdown
- Funded — no profit target, daily 5% loss limit, max 10% drawdown
- "Aggressive" account: daily 2% loss, max 4% drawdown, 10% profit target

Read-only — uses existing journal data, never modifies.

Run:
    PYTHONPATH=src python -m xauusd_system.research.ftmo_simulator
    PYTHONPATH=src python -m xauusd_system.research.ftmo_simulator --account aggressive
    PYTHONPATH=src python -m xauusd_system.research.ftmo_simulator --balance 25000
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.research.journal_db import connect_journal, journal_source_exists


DEFAULT_DB = Path("data/journal/trades.sqlite3")
DEFAULT_REPORT = Path("artifacts/ftmo_simulation.json")


@dataclass(frozen=True)
class FTMOAccount:
    name: str
    starting_balance: float
    daily_loss_pct: float       # e.g. 5.0 = 5% daily loss limit
    max_drawdown_pct: float     # e.g. 10.0 = 10% trailing max DD
    profit_target_pct: float    # e.g. 8.0 = 8% target to pass
    challenge_days: int         # 30 / 60 / unlimited (use 365 for "funded")


FTMO_ACCOUNTS = {
    "phase1": FTMOAccount("FTMO Phase 1", 100_000, 5.0, 10.0, 8.0, 30),
    "phase2": FTMOAccount("FTMO Phase 2", 100_000, 5.0, 10.0, 5.0, 60),
    "funded": FTMOAccount("FTMO Funded", 100_000, 5.0, 10.0, 0.0, 365),
    "aggressive": FTMOAccount("FTMO Aggressive", 100_000, 2.0, 4.0, 10.0, 30),
    # FundedNext-style smaller account for budget challenges:
    "swing_25k": FTMOAccount("FTMO Swing $25k", 25_000, 5.0, 10.0, 8.0, 30),
}


@dataclass
class Trade:
    position_id: str
    entry_time: datetime
    exit_time: datetime
    direction: str
    volume: float
    pnl_per_lot_at_full_size: float  # PnL re-scaled to lot=1.0 for proportion calc


@dataclass
class FTMOResult:
    account: str
    starting_balance: float
    final_balance: float
    pct_return: float
    max_drawdown_pct: float
    largest_daily_loss_pct: float
    days_to_pass: int | None
    failed_reason: str | None
    trades_executed: int
    verdict: str  # "PASSED" | "FAILED" | "INCONCLUSIVE_SHORT_SAMPLE"
    daily_pnl: dict[str, float] = field(default_factory=dict)


def _parse_utc(value: str) -> datetime:
    text = value.replace("Z", "+00:00") if value.endswith("Z") else value
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def load_matched_trades(db_path: Path = DEFAULT_DB) -> list[Trade]:
    """Load matched roundtrip trades from journal with per-lot normalization."""
    if not journal_source_exists(db_path):
        raise FileNotFoundError(f"Journal DB not found: {db_path}")

    trades: list[Trade] = []
    with connect_journal(db_path) as conn:
        # Resolve matched position_ids (linked to journal'ed decisions)
        matched_in_rows = conn.execute(
            """
            SELECT position_id, deal_time, action, volume
            FROM deal_events
            WHERE entry = 'IN' AND magic = 260427 AND comment LIKE '%xauusd%'
              AND order_id IN (
                SELECT execution_order_id FROM decisions
                WHERE execution_order_id IS NOT NULL
              )
            ORDER BY deal_time
            """
        ).fetchall()

        # Aggregate OUT deals by position
        out_by_pos: dict[str, dict] = {}
        for r in conn.execute(
            """
            SELECT position_id, deal_time, profit, commission, swap
            FROM deal_events WHERE entry = 'OUT'
            """
        ):
            pid = r["position_id"]
            existing = out_by_pos.get(pid, {"profit": 0.0, "last_time": None})
            existing["profit"] += float(r["profit"] or 0) + float(r["commission"] or 0) + float(r["swap"] or 0)
            if existing["last_time"] is None or (r["deal_time"] and r["deal_time"] > existing["last_time"]):
                existing["last_time"] = r["deal_time"]
            out_by_pos[pid] = existing

        for r in matched_in_rows:
            pid = r["position_id"]
            out = out_by_pos.get(pid)
            if out is None or not out["last_time"]:
                continue  # still open
            volume = float(r["volume"])
            if volume <= 0:
                continue
            # Normalize PnL to per-lot=1.0 — allows scaling to different account sizes
            pnl_per_lot = out["profit"] / volume
            try:
                trades.append(Trade(
                    position_id=pid,
                    entry_time=_parse_utc(r["deal_time"]),
                    exit_time=_parse_utc(out["last_time"]),
                    direction=r["action"],
                    volume=volume,
                    pnl_per_lot_at_full_size=pnl_per_lot,
                ))
            except (ValueError, TypeError):
                continue

    return sorted(trades, key=lambda t: t.exit_time)


def simulate(
    trades: list[Trade],
    account: FTMOAccount,
    *,
    risk_per_trade_pct: float = 1.0,  # FTMO-typical: 1% per trade
    pip_value_per_lot: float = 100.0,  # XAUUSD contract size
) -> FTMOResult:
    """Replay trades with FTMO-sized position sizing and FTMO rules.

    Position sizing: each trade risks `risk_per_trade_pct` of current equity.
    Original trade's per-lot PnL is preserved (return ratio), just scaled to new lot size.
    """
    if not trades:
        return FTMOResult(
            account=account.name, starting_balance=account.starting_balance,
            final_balance=account.starting_balance, pct_return=0.0,
            max_drawdown_pct=0.0, largest_daily_loss_pct=0.0,
            days_to_pass=None, failed_reason="no trades to simulate",
            trades_executed=0, verdict="INCONCLUSIVE_SHORT_SAMPLE",
        )

    equity = account.starting_balance
    peak_equity = equity
    max_dd_pct = 0.0
    largest_daily_loss_pct = 0.0

    # Day-of-trade tracking for daily limit
    daily_pnl: dict[str, float] = {}
    daily_start_equity: dict[str, float] = {}
    days_seen: list[str] = []
    challenge_start = trades[0].exit_time
    target_balance = account.starting_balance * (1 + account.profit_target_pct / 100.0)

    days_to_pass: int | None = None
    failed_reason: str | None = None
    trades_executed = 0

    for trade in trades:
        day_key = trade.exit_time.strftime("%Y-%m-%d")
        if day_key not in daily_start_equity:
            daily_start_equity[day_key] = equity
            days_seen.append(day_key)

        days_elapsed = (trade.exit_time.date() - challenge_start.date()).days
        if days_elapsed > account.challenge_days:
            failed_reason = f"challenge time expired ({account.challenge_days} days)"
            break

        # FTMO sizing: 1% risk * equity per trade, normalized via per-lot PnL.
        # Approximate: lot_size = (equity * risk_pct / 100) / (typical_stop_pip_value).
        # We don't have per-trade stop distance, so use ratio: original PnL/volume scaled.
        # Equity-fraction sizing: this trade earns/loses proportional to risk_per_trade_pct of equity
        # roughly = (pnl_per_lot / typical_pnl_for_risk_pct) scaled.
        # Simpler: scale by current_equity / starting_equity → preserves return curve shape.
        scale = equity / account.starting_balance
        # We risk risk_per_trade_pct of equity. Translate to lot adjustment vs original.
        # Original trade risked something — without stop_distance we approximate via volume ratio.
        # Use min original volume = 0.01 as baseline, scale to (risk_pct/100 * equity) / ($X per pip).
        new_volume = max(0.01, round((equity * risk_per_trade_pct / 100.0) / 100.0, 2))  # rough heuristic
        trade_pnl = trade.pnl_per_lot_at_full_size * new_volume

        equity += trade_pnl
        daily_pnl[day_key] = daily_pnl.get(day_key, 0.0) + trade_pnl
        trades_executed += 1

        # FTMO daily loss check
        day_loss_pct = -100.0 * daily_pnl[day_key] / daily_start_equity[day_key]
        if day_loss_pct > largest_daily_loss_pct:
            largest_daily_loss_pct = day_loss_pct
        if day_loss_pct >= account.daily_loss_pct:
            failed_reason = (
                f"daily loss exceeded: -{day_loss_pct:.2f}% on {day_key} "
                f"(limit -{account.daily_loss_pct}%)"
            )
            break

        # FTMO max drawdown (trailing from peak)
        if equity > peak_equity:
            peak_equity = equity
        dd_pct = 100.0 * (peak_equity - equity) / peak_equity
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
        if dd_pct >= account.max_drawdown_pct:
            failed_reason = (
                f"max drawdown exceeded: {dd_pct:.2f}% from peak ${peak_equity:.2f} "
                f"(limit {account.max_drawdown_pct}%)"
            )
            break

        # Pass check
        if account.profit_target_pct > 0 and equity >= target_balance:
            days_to_pass = days_elapsed + 1
            break

    final_balance = equity
    pct_return = 100.0 * (final_balance - account.starting_balance) / account.starting_balance

    if failed_reason:
        verdict = "FAILED"
    elif days_to_pass is not None:
        verdict = "PASSED"
    elif account.profit_target_pct == 0:
        # Funded mode — survival = success
        verdict = "PASSED" if pct_return > 0 else "FAILED"
    elif trades_executed < 20:
        verdict = "INCONCLUSIVE_SHORT_SAMPLE"
    else:
        verdict = "FAILED"
        failed_reason = (
            f"profit target not reached: +{pct_return:.2f}% vs target +{account.profit_target_pct}% "
            f"in {(trades[-1].exit_time.date() - challenge_start.date()).days} days"
        )

    return FTMOResult(
        account=account.name,
        starting_balance=account.starting_balance,
        final_balance=round(final_balance, 2),
        pct_return=round(pct_return, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        largest_daily_loss_pct=round(largest_daily_loss_pct, 2),
        days_to_pass=days_to_pass,
        failed_reason=failed_reason,
        trades_executed=trades_executed,
        verdict=verdict,
        daily_pnl={k: round(v, 2) for k, v in daily_pnl.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FTMO challenge simulator on journal'ed matched trades")
    parser.add_argument("--account", default="all",
                        choices=["all", *FTMO_ACCOUNTS.keys()],
                        help="Which FTMO account profile to simulate")
    parser.add_argument("--balance", type=float, default=None,
                        help="Override starting balance (default = profile balance)")
    parser.add_argument("--risk-pct", type=float, default=1.0,
                        help="Risk per trade as %% of equity (FTMO-typical: 1.0)")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--out", default=str(DEFAULT_REPORT))
    args = parser.parse_args()

    trades = load_matched_trades(Path(args.db))
    print(f"Loaded {len(trades)} matched roundtrip trades")
    print(f"Sample span: {trades[0].exit_time.date() if trades else 'n/a'} -> "
          f"{trades[-1].exit_time.date() if trades else 'n/a'}")
    print()

    accounts_to_run = [args.account] if args.account != "all" else list(FTMO_ACCOUNTS.keys())
    results: dict[str, dict[str, Any]] = {}

    print(f"{'Account':<22} {'Verdict':<12} {'Return':>8} {'Max DD':>8} {'Daily worst':>11} {'Trades':>7}")
    print("-" * 80)
    for acct_key in accounts_to_run:
        account = FTMO_ACCOUNTS[acct_key]
        if args.balance is not None:
            account = FTMOAccount(
                account.name + f" (${args.balance:.0f})",
                args.balance, account.daily_loss_pct, account.max_drawdown_pct,
                account.profit_target_pct, account.challenge_days,
            )
        result = simulate(trades, account, risk_per_trade_pct=args.risk_pct)
        results[acct_key] = {
            "account": result.account,
            "starting_balance": result.starting_balance,
            "final_balance": result.final_balance,
            "pct_return": result.pct_return,
            "max_drawdown_pct": result.max_drawdown_pct,
            "largest_daily_loss_pct": result.largest_daily_loss_pct,
            "days_to_pass": result.days_to_pass,
            "failed_reason": result.failed_reason,
            "trades_executed": result.trades_executed,
            "verdict": result.verdict,
            "daily_pnl": result.daily_pnl,
        }
        verdict_color = {"PASSED": "OK", "FAILED": "XX", "INCONCLUSIVE_SHORT_SAMPLE": "??"}[result.verdict]
        print(
            f"{result.account[:22]:<22} {verdict_color} {result.verdict[:9]:<9} "
            f"{result.pct_return:>+7.2f}% {result.max_drawdown_pct:>7.2f}% "
            f"{result.largest_daily_loss_pct:>10.2f}% {result.trades_executed:>7}"
        )
        if result.failed_reason:
            print(f"  reason: {result.failed_reason}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "trades_count": len(trades),
        "sample_span": {
            "first": trades[0].exit_time.isoformat() if trades else None,
            "last": trades[-1].exit_time.isoformat() if trades else None,
        },
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"\nFull report written to {args.out}")


if __name__ == "__main__":
    main()
