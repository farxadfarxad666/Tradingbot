"""Swing paper trader — forward-validation engine for the swing ensemble."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from xauusd_system.indicators import atr
from xauusd_system.models import Candle
from xauusd_system.research.cost_model import CostModelConfig, compute_trade_cost
from xauusd_system.research.daily_swing import (
    CONTRACT_SIZE,
    latest_entry_signal,
    resample_timeframe,
)
from xauusd_system.research.swing_ensemble import LIBRARY, Brick


@dataclass
class OpenPosition:
    brick: str
    direction: str
    entry_time: str
    entry_price: float
    atr: float
    stop_loss: float
    trail_atr_mult: float
    peak: float
    last_bar_time: str
    lot_size: float = 0.01


@dataclass
class ClosedPosition:
    brick: str
    direction: str
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    pnl: float
    cost_usd: float
    exit_reason: str


@dataclass
class SwingTraderState:
    open_positions: dict[str, dict] = field(default_factory=dict)
    closed: list[dict] = field(default_factory=list)
    realised_pnl: float = 0.0
    balance: float = 50_000.0


class SwingPaperTrader:
    """Stateful paper trader over the validated brick library. State persists"""

    def __init__(
        self,
        bricks: list[Brick] | None = None,
        *,
        lot_size: float = 0.01,
        risk_pct: float = 0.0,
        balance: float = 50_000.0,
        cost_config: CostModelConfig | None = None,
        state_path: str | Path = "data/runtime/swing_trader_state.json",
        entry_filter=None,
        regime_fn=None,
        council_fn=None,
    ) -> None:
        self.entry_filter = entry_filter
        self.regime_fn = regime_fn
        self.council_fn = council_fn
        self.bricks = {b.name: b for b in (bricks if bricks is not None else LIBRARY)}
        self.lot_size = lot_size
        self.risk_pct = risk_pct
        self.cost_config = cost_config or CostModelConfig()
        self.state_path = Path(state_path)
        self.state = self._load_state(default_balance=balance)

    def _load_state(self, default_balance: float = 50_000.0) -> SwingTraderState:
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                return SwingTraderState(
                    open_positions=raw.get("open_positions", {}),
                    closed=raw.get("closed", []),
                    realised_pnl=float(raw.get("realised_pnl", 0.0)),
                    balance=float(raw.get("balance", default_balance)),
                )
            except (OSError, json.JSONDecodeError, ValueError):
                pass
        return SwingTraderState(balance=default_balance)

    def _lot_for(self, entry_price: float, stop_loss: float) -> float:
        if self.risk_pct > 0:
            stop_distance = abs(entry_price - stop_loss)
            if stop_distance <= 0:
                return self.lot_size
            lot = (self.state.balance * self.risk_pct) / (stop_distance * CONTRACT_SIZE)
            return max(0.01, min(lot, 50.0))
        return self.lot_size

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(asdict(self.state), indent=2), encoding="utf-8")

    def evaluate(self, m15_candles: list[Candle]) -> dict:
        """Process the latest data: manage open positions, open new ones on"""
        events: list[str] = []
        regime = self.regime_fn(m15_candles) if self.regime_fn is not None else None
        for name, brick in self.bricks.items():
            tf = resample_timeframe(m15_candles, brick.timeframe_hours)
            if not tf:
                continue
            if name in self.state.open_positions:
                self._manage(name, brick, tf, events)
            if name not in self.state.open_positions:
                sig = latest_entry_signal(tf, brick.config)
                if sig is not None:
                    if regime is not None:
                        sig["regime"] = regime
                    if self.council_fn is not None:
                        confirmed, lean = self.council_fn(
                            m15_candles, datetime.fromisoformat(sig["bar_time"]), sig["direction"]
                        )
                        sig["council_confirmed"] = confirmed
                        sig["council_lean"] = lean
                    lot_override = None
                    if self.entry_filter is not None:
                        allow, reason, lot_override = self.entry_filter(name, sig, self.state)
                        if not allow:
                            events.append(f"VETO {name} {sig['direction']}: {reason}")
                            continue
                    self._open(name, brick, sig, events, lot_override=lot_override)
        self._save_state()
        return self.status(events)

    def _open(self, name: str, brick: Brick, sig: dict, events: list[str], lot_override: float | None = None) -> None:
        lot = lot_override if lot_override is not None else self._lot_for(sig["entry_price"], sig["stop_loss"])
        pos = OpenPosition(
            brick=name, direction=sig["direction"], entry_time=sig["bar_time"],
            entry_price=sig["entry_price"], atr=sig["atr"], stop_loss=sig["stop_loss"],
            trail_atr_mult=brick.config.trail_atr_mult, peak=sig["entry_price"],
            last_bar_time=sig["bar_time"], lot_size=round(lot, 2),
        )
        self.state.open_positions[name] = asdict(pos)
        events.append(f"OPEN {name} {sig['direction']} {round(lot, 2)}lot @ {sig['entry_price']} stop {sig['stop_loss']}")

    def _manage(self, name: str, brick: Brick, tf: list[Candle], events: list[str]) -> None:
        pos = self.state.open_positions[name]
        d = 1 if pos["direction"] == "BUY" else -1
        last_seen = datetime.fromisoformat(pos["last_bar_time"])
        for bar in tf:
            if bar.time <= last_seen:
                continue
            if d == 1:
                pos["peak"] = max(pos["peak"], bar.high)
                pos["stop_loss"] = max(pos["stop_loss"], pos["peak"] - pos["atr"] * pos["trail_atr_mult"])
                hit = bar.low <= pos["stop_loss"]
            else:
                pos["peak"] = min(pos["peak"], bar.low)
                pos["stop_loss"] = min(pos["stop_loss"], pos["peak"] + pos["atr"] * pos["trail_atr_mult"])
                hit = bar.high >= pos["stop_loss"]
            pos["last_bar_time"] = bar.time.isoformat()
            if hit:
                self._close(name, pos, exit_price=pos["stop_loss"], exit_time=bar.time, reason="trailing_stop", events=events)
                return

    def _close(self, name: str, pos: dict, *, exit_price: float, exit_time: datetime, reason: str, events: list[str]) -> None:
        d = 1 if pos["direction"] == "BUY" else -1
        lot = float(pos.get("lot_size", self.lot_size))
        cost = compute_trade_cost(
            entry_time=datetime.fromisoformat(pos["entry_time"]), exit_time=exit_time,
            direction=pos["direction"], lot_size=lot, config=self.cost_config,
        )
        pnl = (exit_price - pos["entry_price"]) * d * CONTRACT_SIZE * lot - cost.total_cost_usd
        closed = ClosedPosition(
            brick=name, direction=pos["direction"], entry_time=pos["entry_time"],
            exit_time=exit_time.isoformat(), entry_price=pos["entry_price"],
            exit_price=round(exit_price, 2), pnl=round(pnl, 2),
            cost_usd=round(cost.total_cost_usd, 2), exit_reason=reason,
        )
        self.state.closed.append(asdict(closed))
        self.state.realised_pnl = round(self.state.realised_pnl + pnl, 2)
        self.state.balance = round(self.state.balance + pnl, 2)
        del self.state.open_positions[name]
        events.append(f"CLOSE {name} {pos['direction']} @ {round(exit_price, 2)} pnl ${pnl:+.2f} ({reason})")

    def status(self, events: list[str] | None = None) -> dict:
        closed = self.state.closed
        wins = sum(1 for t in closed if t["pnl"] > 0)
        return {
            "status": "swing-paper-trader",
            "open_positions": list(self.state.open_positions.values()),
            "open_count": len(self.state.open_positions),
            "closed_count": len(closed),
            "winrate_pct": round(100.0 * wins / len(closed), 2) if closed else 0.0,
            "realised_pnl": self.state.realised_pnl,
            "balance": self.state.balance,
            "events": events or [],
        }
