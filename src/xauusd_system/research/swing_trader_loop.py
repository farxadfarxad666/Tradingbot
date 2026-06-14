"""Runnable swing-trader loop — forward shadow run (task 1) + MT5 boundary (task 3).

Reads the live-maintained M15 price CSV (data/raw/xauusd_prices.csv, kept fresh
by data_monitor), drives the validated swing ensemble through SwingPaperTrader,
writes a status/heartbeat file, and — only when explicitly switched to MT5
execution — mirrors fresh entries to the broker via MT5Connector.

Default execution is PAPER (no broker contact): run this for a 1-2 week forward
shadow before flipping to live. The MT5 path places a market order with the
signal's stop on each fresh entry; the broker's own stop then protects the
position. Trailing-stop tightening on MT5 (moving the stop up as price runs) is
the documented follow-up — until then the live path behaves like a fixed-stop
version of the edge (the trailing optimisation is what the paper engine adds).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from xauusd_system.models import TradeAction, TradeRequest
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.swing_ensemble import LIBRARY, Brick
from xauusd_system.research.swing_trader import SwingPaperTrader

DEFAULT_PRICE_PATH = "data/raw/xauusd_prices.csv"
DEFAULT_STATUS_PATH = "data/runtime/swing_trader_status.json"

# FTMO-safe default profile: Daily + H4 at 1% risk (combined drawdown ~9.8%).
FTMO_SAFE_BRICKS = [b for b in LIBRARY if b.name in {"daily_swing", "h4_swing"}]


def run_swing_once(
    trader: SwingPaperTrader,
    *,
    price_path: str | Path = DEFAULT_PRICE_PATH,
    status_path: str | Path = DEFAULT_STATUS_PATH,
    execution: str = "paper",
    mt5_symbols: tuple[str, ...] = ("GOLD", "XAUUSD", "XAUUSD.", "GOLD#"),
    h1_trader=None,
) -> dict:
    """One evaluation cycle: read live M15, manage/open virtual positions, write
    status, and (execution='mt5') place broker orders for fresh entries."""
    opens_before = set(trader.state.open_positions)
    m15 = load_price_csv(price_path)
    status = trader.evaluate(m15)
    new_opens = set(trader.state.open_positions) - opens_before
    status["execution"] = execution
    status["updated_at"] = datetime.now(timezone.utc).isoformat()

    # Second strategy: H1 confluence (active when the swing edge is idle).
    if h1_trader is not None:
        h1_status = h1_trader.evaluate(m15)
        status["h1_confluence"] = {
            "open": h1_status["open"], "closed_count": h1_status["closed_count"],
            "balance": h1_status["balance"], "events": h1_status["events"],
        }
        for ev in h1_status["events"]:
            print(f"  [H1] {ev}", flush=True)

    # Bull/bear regime + flip alert (so the operator sees when shorts switch on).
    from xauusd_system.research.regime_alert import check_regime_transition

    regime_info = check_regime_transition(m15)
    status["regime"] = regime_info["label"]
    if regime_info["flipped"]:
        status.setdefault("events", []).append(f"REGIME FLIP: {regime_info['alert']}")
        print(f"*** {regime_info['alert']} ({regime_info['transition']}) ***", flush=True)

    if execution == "mt5" and new_opens:
        sent = _mirror_entries_to_mt5(trader, new_opens, mt5_symbols)
        status["mt5_orders"] = sent

    Path(status_path).parent.mkdir(parents=True, exist_ok=True)
    Path(status_path).write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
    return status


def _mirror_entries_to_mt5(trader: SwingPaperTrader, new_opens: set[str], symbols: tuple[str, ...]) -> list[dict]:
    """Place a market order with the signal stop for each freshly-opened brick.
    Guarded import so paper-only runs never need MetaTrader5."""
    from xauusd_system.mt5_connector import MT5Connector

    sent: list[dict] = []
    connector = MT5Connector(symbols)
    try:
        connector.connect()
        for brick in new_opens:
            pos = trader.state.open_positions[brick]
            request = TradeRequest(
                symbol=symbols[0],
                action=TradeAction.BUY if pos["direction"] == "BUY" else TradeAction.SELL,
                lot_size=float(pos["lot_size"]),
                stop_loss=float(pos["stop_loss"]),
                take_profit=0.0,  # swing exits via the (trailing) stop, not a fixed TP
                comment=f"xauusd-swing-{brick}",
            )
            result = connector.send_order(request)
            sent.append({"brick": brick, "accepted": bool(result.accepted), "message": result.message})
    except Exception as exc:  # pragma: no cover - live-only path
        sent.append({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        connector.shutdown()
    return sent


def build_trader(*, ftmo_safe: bool, risk_pct: float, balance: float, state_path: str) -> SwingPaperTrader:
    bricks = FTMO_SAFE_BRICKS if ftmo_safe else list(LIBRARY)
    return SwingPaperTrader(bricks, risk_pct=risk_pct, balance=balance, state_path=state_path)


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI
    p = argparse.ArgumentParser(description="Swing-trader loop (paper forward run / MT5 execution)")
    p.add_argument("--price-path", default=DEFAULT_PRICE_PATH)
    p.add_argument("--status-path", default=DEFAULT_STATUS_PATH)
    p.add_argument("--state-path", default="data/runtime/swing_trader_state.json")
    p.add_argument("--execution", choices=["paper", "mt5"], default="paper")
    p.add_argument("--risk-pct", type=float, default=0.01, help="risk per trade (0.01 = 1%)")
    p.add_argument("--balance", type=float, default=50_000.0)
    p.add_argument("--ftmo-safe", action="store_true", help="Daily+H4 only (drawdown <10%)")
    p.add_argument("--unified", action="store_true", help="swing edge + agent risk gates (sensitive bricks)")
    p.add_argument("--no-council", action="store_true", help="max-profit: disable the agent council (it filters winners on sensitive)")
    p.add_argument("--with-h1", action="store_true", help="also run the H1-confluence strategy (active when the edge is idle)")
    p.add_argument("--h1-risk", type=float, default=0.005, help="risk per H1-confluence trade (default 0.5%)")
    p.add_argument("--interval-seconds", type=int, default=0, help="0 = run once and exit")
    args = p.parse_args(argv)

    h1_trader = None
    if args.with_h1:
        from pathlib import Path as _P

        from xauusd_system.research.cost_model import load_news_events
        from xauusd_system.research.h1_confluence import H1ConfluenceTrader

        cal = _P("data/raw/economic_calendar.csv")
        news = [e.time_utc for e in load_news_events(cal)] if cal.exists() else []
        h1_trader = H1ConfluenceTrader(
            risk_pct=args.h1_risk, balance=args.balance,
            state_path="data/runtime/h1_confluence_state.json", news_times=news,
        )

    if args.execution == "mt5":
        print("WARNING: execution=mt5 will place REAL orders. Run paper first for a forward shadow.", flush=True)
    if args.unified:
        from xauusd_system.research.unified_swing_trader import build_unified_trader

        trader = build_unified_trader(
            risk_pct=args.risk_pct, balance=args.balance, state_path=args.state_path,
            enable_council=not args.no_council,
        )
    else:
        trader = build_trader(ftmo_safe=args.ftmo_safe, risk_pct=args.risk_pct, balance=args.balance, state_path=args.state_path)

    def _cycle() -> None:
        st = run_swing_once(trader, price_path=args.price_path, status_path=args.status_path,
                            execution=args.execution, h1_trader=h1_trader)
        h1 = st.get("h1_confluence")
        h1_str = f" | H1 balance=${h1['balance']:,.0f} closed={h1['closed_count']}" if h1 else ""
        print(
            f"swing_trader open={st['open_count']} closed={st['closed_count']} "
            f"wr={st['winrate_pct']}% balance=${st['balance']:,.0f} events={st['events']}{h1_str}",
            flush=True,
        )

    if args.interval_seconds <= 0:
        _cycle()
        return
    while True:
        _cycle()
        time.sleep(args.interval_seconds)


if __name__ == "__main__":  # pragma: no cover
    main()
