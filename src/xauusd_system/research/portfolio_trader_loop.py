"""Live multi-instrument portfolio paper-trader.

Trades ALL portfolio instruments (not just gold) on one shared balance. Each
cycle it reads fresh M15 per instrument from Postgres, runs the swing bricks
(D1/H4/H2/H1) with the EMA50/200 regime filter and the H1-confirm hierarchy,
manages open positions with the ATR trailing stop, and sizes every trade at
`risk_pct` of the shared equity (instrument-agnostic R-multiple — no contract
size needed). Portfolio kill-switches: daily 5% stop, total 10% halt.

    python -m xauusd_system.research.portfolio_trader_loop --interval-seconds 300
"""
from __future__ import annotations

import argparse
import json
import time
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.indicators import ema
from xauusd_system.research import db
from xauusd_system.research.daily_swing import latest_entry_signal, resample_daily, resample_timeframe
from xauusd_system.research.portfolio import DEFAULT_RISK_PCT, DEFAULT_SYMBOLS, PORTFOLIO_LIBRARY
from xauusd_system.research.swing_ensemble import Brick

_SENIOR = {"daily_swing", "h4_swing", "h2_swing"}
DEFAULT_STATUS = "data/runtime/portfolio_trader_status.json"
DEFAULT_STATE = "data/runtime/portfolio_trader_state.json"


@dataclass
class PortfolioState:
    balance: float = 50_000.0
    peak: float = 50_000.0
    positions: dict = field(default_factory=dict)  # symbol -> {brick: pos}
    closed: list = field(default_factory=list)
    day: str = ""
    day_pnl: float = 0.0


def _regime(m15) -> int:
    d = resample_daily(m15)
    if len(d) < 200:
        return 0
    c = [x.close for x in d]
    return 1 if ema(c, 50)[-1] > ema(c, 200)[-1] else -1


class PortfolioLiveTrader:
    def __init__(self, *, symbols=None, risk_pct: float = DEFAULT_RISK_PCT, balance: float = 50_000.0,
                 daily_stop_pct: float = 0.05, total_stop_pct: float = 0.10,
                 bricks: list[Brick] | None = None, state_path: str | Path = DEFAULT_STATE) -> None:
        self.symbols = symbols or DEFAULT_SYMBOLS
        self.risk_pct = risk_pct
        self.daily_stop_pct = daily_stop_pct
        self.total_stop_pct = total_stop_pct
        self.bricks = {b.name: b for b in (bricks or PORTFOLIO_LIBRARY)}
        self.state_path = Path(state_path)
        self.state = self._load(balance)

    def _load(self, balance: float) -> PortfolioState:
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                return PortfolioState(**raw)
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass
        return PortfolioState(balance=balance, peak=balance)

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(asdict(self.state), indent=2, default=str), encoding="utf-8")

    def _halted(self) -> bool:
        return (self.state.peak - self.state.balance) / self.state.peak >= self.total_stop_pct

    def _day_blocked(self) -> bool:
        return self.state.day_pnl <= -self.daily_stop_pct * self.state.balance

    def evaluate(self, *, now: datetime | None = None) -> dict:
        events: list[str] = []
        today = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
        if today != self.state.day:
            self.state.day = today
            self.state.day_pnl = 0.0
        for sym in self.symbols:
            try:
                m15 = db.load_ohlc(sym, "M15")
            except Exception as exc:  # pragma: no cover - DB dependent
                events.append(f"{sym}: data error {exc}")
                continue
            if len(m15) < 5000:
                continue
            regime = _regime(m15)
            self.state.positions.setdefault(sym, {})
            for name, brick in self.bricks.items():
                tf = resample_timeframe(m15, brick.timeframe_hours)
                if not tf:
                    continue
                if name in self.state.positions[sym]:
                    self._manage(sym, name, brick, tf, events)
                if name not in self.state.positions[sym]:
                    sig = latest_entry_signal(tf, brick.config)
                    if sig and self._allow(sym, name, sig, regime):
                        self._open(sym, name, brick, sig, events)
        self._save()
        return self.status(events)

    def _allow(self, sym: str, name: str, sig: dict, regime: int) -> bool:
        if self._halted() or self._day_blocked():
            return False
        if regime != 0 and (regime == 1) != (sig["direction"] == "BUY"):
            return False  # regime filter
        if name == "h1_swing":  # hierarchy: H1 confirms an open senior same-direction
            opens = self.state.positions.get(sym, {})
            if not any(b in _SENIOR and p["direction"] == sig["direction"] for b, p in opens.items()):
                return False
        return True

    def _open(self, sym: str, name: str, brick: Brick, sig: dict, events: list[str]) -> None:
        self.state.positions[sym][name] = {
            "direction": sig["direction"], "entry_price": sig["entry_price"], "stop0": sig["stop_loss"],
            "stop_loss": sig["stop_loss"], "atr": sig["atr"], "trail": brick.config.trail_atr_mult,
            "peak": sig["entry_price"], "last_bar_time": sig["bar_time"],
        }
        events.append(f"OPEN {sym}/{name} {sig['direction']} @ {sig['entry_price']:.2f}")

    def _manage(self, sym: str, name: str, brick: Brick, tf, events: list[str]) -> None:
        pos = self.state.positions[sym][name]
        d = 1 if pos["direction"] == "BUY" else -1
        last = datetime.fromisoformat(pos["last_bar_time"])
        for bar in tf:
            if bar.time <= last:
                continue
            if d == 1:
                pos["peak"] = max(pos["peak"], bar.high)
                pos["stop_loss"] = max(pos["stop_loss"], pos["peak"] - pos["atr"] * pos["trail"])
                hit = bar.low <= pos["stop_loss"]
            else:
                pos["peak"] = min(pos["peak"], bar.low)
                pos["stop_loss"] = min(pos["stop_loss"], pos["peak"] + pos["atr"] * pos["trail"])
                hit = bar.high >= pos["stop_loss"]
            pos["last_bar_time"] = bar.time.isoformat()
            if hit:
                self._close(sym, name, pos["stop_loss"], bar.time, events)
                return

    def _close(self, sym: str, name: str, exit_price: float, exit_time: datetime, events: list[str]) -> None:
        pos = self.state.positions[sym].pop(name)
        d = 1 if pos["direction"] == "BUY" else -1
        sd = abs(pos["entry_price"] - pos["stop0"])
        r = (exit_price - pos["entry_price"]) * d / sd if sd else 0.0
        pnl = self.state.balance * self.risk_pct * r
        self.state.balance += pnl
        self.state.day_pnl += pnl
        self.state.peak = max(self.state.peak, self.state.balance)
        self.state.closed.append({"symbol": sym, "brick": name, "direction": pos["direction"],
                                  "exit_time": exit_time.isoformat(), "r": round(r, 2), "pnl": round(pnl, 2)})
        events.append(f"CLOSE {sym}/{name} {pos['direction']} R={r:+.2f} ${pnl:+.0f}")

    def status(self, events: list[str] | None = None) -> dict:
        opens = sum(len(v) for v in self.state.positions.values())
        dd = (self.state.peak - self.state.balance) / self.state.peak * 100.0 if self.state.peak else 0.0
        return {
            "status": "portfolio-live-trader", "balance": round(self.state.balance, 2),
            "open_positions": opens, "closed_count": len(self.state.closed),
            "drawdown_pct": round(dd, 2), "day_pnl": round(self.state.day_pnl, 2),
            "halted": self._halted(), "updated_at": datetime.now(timezone.utc).isoformat(),
            "events": events or [],
        }


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI
    p = argparse.ArgumentParser(description="Live multi-instrument portfolio paper-trader")
    p.add_argument("--risk-pct", type=float, default=DEFAULT_RISK_PCT)
    p.add_argument("--balance", type=float, default=50_000.0)
    p.add_argument("--status-path", default=DEFAULT_STATUS)
    p.add_argument("--state-path", default=DEFAULT_STATE)
    p.add_argument("--interval-seconds", type=int, default=0)
    args = p.parse_args(argv)
    trader = PortfolioLiveTrader(risk_pct=args.risk_pct, balance=args.balance, state_path=args.state_path)

    def _cycle() -> None:
        st = trader.evaluate()
        Path(args.status_path).parent.mkdir(parents=True, exist_ok=True)
        Path(args.status_path).write_text(json.dumps(st, indent=2, default=str), encoding="utf-8")
        print(f"portfolio open={st['open_positions']} closed={st['closed_count']} "
              f"balance=${st['balance']:,.0f} DD={st['drawdown_pct']}% halted={st['halted']} events={st['events']}", flush=True)

    if args.interval_seconds <= 0:
        _cycle()
        return
    while True:
        _cycle()
        time.sleep(args.interval_seconds)


if __name__ == "__main__":  # pragma: no cover
    main()
