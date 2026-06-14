"""H1 multi-timeframe confluence strategy — second signal source.

A distinct edge from the daily-swing trend system: H1 entries at key levels,
filtered by the H4 trend, with a fixed ATR stop and a fixed R:R target (not the
swing's ATR trailing). Walk-forward validated 4/6 windows and robust across 18
parameter sets (RR 1.5-2.5, stop 1.0-2.0×ATR). It is more active (~20 trades/mo
vs the swing's ~3) and trades when the swing edge is idle — but it is positively
correlated with the trend (+0.73), so it adds activity/return, not √N
diversification. Run at LOW risk (0.5%) to keep combined drawdown in check.

Layers (operator's design):
  1. direction  — H4 EMA50/200: only trade with the higher-TF trend.
  2. levels     — prior-day high/low + round numbers ($25), zones ~$4 wide.
  3. trigger    — H1 rejection candle at a level in the allowed direction.
  4. risk       — 1.5×ATR(H1) stop, 2:1 target, risk-% sizing (floating lot).
  5. safety     — no entry within ±30 min of high-impact news.
"""
from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from xauusd_system.indicators import atr, ema
from xauusd_system.models import Candle
from xauusd_system.research.cost_model import CostModelConfig, compute_trade_cost
from xauusd_system.research.daily_swing import CONTRACT_SIZE, resample_daily, resample_timeframe

_HOUR = timedelta(hours=1)


@dataclass(frozen=True)
class H1ConfluenceConfig:
    filter_tf_hours: int = 4
    ema_fast: int = 50
    ema_slow: int = 200
    atr_period: int = 14
    level_step: float = 25.0
    zone: float = 4.0
    stop_atr_mult: float = 1.5
    rr: float = 2.0
    news_blackout_min: int = 30


def _round_levels(price: float, step: float) -> list[float]:
    base = round(price / step) * step
    return [base - step, base, base + step]


def _closed(bars: list[Candle], now: datetime, hours: int) -> list[Candle]:
    """Keep only fully-closed higher-TF bars relative to ``now``."""
    cutoff = now - timedelta(hours=hours)
    return [b for b in bars if b.time <= cutoff]


def latest_h1_confluence_signal(
    m15_candles: list[Candle],
    config: H1ConfluenceConfig | None = None,
    news_times: list[datetime] | None = None,
) -> dict | None:
    """Return an entry signal {direction, entry_price, stop_loss, take_profit,
    atr, bar_time} if the last closed H1 bar is a confluence trigger, else None."""
    cfg = config or H1ConfluenceConfig()
    if not m15_candles:
        return None
    now = m15_candles[-1].time
    h1 = _closed(resample_timeframe(m15_candles, 1), now, 1)
    flt = _closed(resample_timeframe(m15_candles, cfg.filter_tf_hours), now, cfg.filter_tf_hours)
    daily = resample_daily(m15_candles)
    if len(h1) < cfg.atr_period + 2 or len(flt) < cfg.ema_slow + 1 or len(daily) < 2:
        return None

    fc = [c.close for c in flt]
    fe_fast = ema(fc, cfg.ema_fast)[-1]
    fe_slow = ema(fc, cfg.ema_slow)[-1]
    fprice = flt[-1].close
    direction = "BUY" if (fprice > fe_fast and fe_fast > fe_slow) else "SELL" if (fprice < fe_fast and fe_fast < fe_slow) else None
    if direction is None:
        return None

    bar = h1[-1]
    # News blackout around the H1 bar close.
    if news_times:
        win = timedelta(minutes=cfg.news_blackout_min)
        for t in news_times:
            if abs((t - bar.time).total_seconds()) <= win.total_seconds():
                return None

    prior = daily[-2]  # prior fully-closed day
    levels = _round_levels(bar.close, cfg.level_step) + [prior.low, prior.high]
    a = atr(h1[-(2 * cfg.atr_period + 1):], cfg.atr_period)
    if a <= 0:
        return None
    rd = a * cfg.stop_atr_mult

    for lv in levels:
        if direction == "BUY" and abs(bar.low - lv) <= cfg.zone and bar.close > bar.open and bar.close > lv:
            entry = bar.close
            return {"direction": "BUY", "entry_price": entry, "stop_loss": entry - rd,
                    "take_profit": entry + cfg.rr * rd, "atr": a, "bar_time": bar.time.isoformat()}
        if direction == "SELL" and abs(bar.high - lv) <= cfg.zone and bar.close < bar.open and bar.close < lv:
            entry = bar.close
            return {"direction": "SELL", "entry_price": entry, "stop_loss": entry + rd,
                    "take_profit": entry - cfg.rr * rd, "atr": a, "bar_time": bar.time.isoformat()}
    return None


@dataclass
class H1State:
    open_position: dict | None = None
    closed: list[dict] = field(default_factory=list)
    realised_pnl: float = 0.0
    balance: float = 50_000.0


class H1ConfluenceTrader:
    """Paper trader for the H1 confluence strategy — fixed stop + R:R target."""

    def __init__(
        self,
        *,
        config: H1ConfluenceConfig | None = None,
        risk_pct: float = 0.005,
        balance: float = 50_000.0,
        cost_config: CostModelConfig | None = None,
        state_path: str | Path = "data/runtime/h1_confluence_state.json",
        news_times: list[datetime] | None = None,
    ) -> None:
        self.config = config or H1ConfluenceConfig()
        self.risk_pct = risk_pct
        self.cost_config = cost_config or CostModelConfig()
        self.news_times = news_times or []
        self.state_path = Path(state_path)
        self.state = self._load(balance)

    def _load(self, balance: float) -> H1State:
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                return H1State(raw.get("open_position"), raw.get("closed", []),
                               float(raw.get("realised_pnl", 0.0)), float(raw.get("balance", balance)))
            except (OSError, json.JSONDecodeError, ValueError):
                pass
        return H1State(balance=balance)

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(asdict(self.state), indent=2, default=str), encoding="utf-8")

    def evaluate(self, m15_candles: list[Candle]) -> dict:
        events: list[str] = []
        if self.state.open_position is not None:
            self._manage(m15_candles, events)
        if self.state.open_position is None:
            sig = latest_h1_confluence_signal(m15_candles, self.config, self.news_times)
            if sig is not None:
                self._open(sig, events)
        self._save()
        return self.status(events)

    def _open(self, sig: dict, events: list[str]) -> None:
        sd = abs(sig["entry_price"] - sig["stop_loss"])
        lot = max(0.01, min((self.state.balance * self.risk_pct) / (sd * CONTRACT_SIZE), 50.0)) if sd > 0 else 0.01
        self.state.open_position = {
            "direction": sig["direction"], "entry_time": sig["bar_time"], "entry_price": sig["entry_price"],
            "stop_loss": sig["stop_loss"], "take_profit": sig["take_profit"], "lot_size": round(lot, 2),
            "last_bar_time": sig["bar_time"],
        }
        events.append(f"OPEN H1 {sig['direction']} {round(lot,2)}lot @ {sig['entry_price']:.2f} "
                      f"sl {sig['stop_loss']:.2f} tp {sig['take_profit']:.2f}")

    def _manage(self, m15_candles: list[Candle], events: list[str]) -> None:
        pos = self.state.open_position
        last_seen = datetime.fromisoformat(pos["last_bar_time"])
        long = pos["direction"] == "BUY"
        for bar in m15_candles:
            if bar.time <= last_seen:
                continue
            pos["last_bar_time"] = bar.time.isoformat()
            if long:
                if bar.low <= pos["stop_loss"]:
                    return self._close(pos, pos["stop_loss"], bar.time, "stop", events)
                if bar.high >= pos["take_profit"]:
                    return self._close(pos, pos["take_profit"], bar.time, "target", events)
            else:
                if bar.high >= pos["stop_loss"]:
                    return self._close(pos, pos["stop_loss"], bar.time, "stop", events)
                if bar.low <= pos["take_profit"]:
                    return self._close(pos, pos["take_profit"], bar.time, "target", events)

    def _close(self, pos: dict, exit_price: float, exit_time: datetime, reason: str, events: list[str]) -> None:
        d = 1 if pos["direction"] == "BUY" else -1
        lot = float(pos["lot_size"])
        cost = compute_trade_cost(entry_time=datetime.fromisoformat(pos["entry_time"]), exit_time=exit_time,
                                  direction=pos["direction"], lot_size=lot, config=self.cost_config)
        pnl = (exit_price - pos["entry_price"]) * d * CONTRACT_SIZE * lot - cost.total_cost_usd
        self.state.closed.append({"direction": pos["direction"], "entry_time": pos["entry_time"],
                                  "exit_time": exit_time.isoformat(), "entry_price": pos["entry_price"],
                                  "exit_price": round(exit_price, 2), "pnl": round(pnl, 2), "reason": reason})
        self.state.realised_pnl = round(self.state.realised_pnl + pnl, 2)
        self.state.balance = round(self.state.balance + pnl, 2)
        self.state.open_position = None
        events.append(f"CLOSE H1 {pos['direction']} @ {round(exit_price,2)} pnl ${pnl:+.2f} ({reason})")

    def status(self, events: list[str] | None = None) -> dict:
        closed = self.state.closed
        wins = sum(1 for t in closed if t["pnl"] > 0)
        return {"status": "h1-confluence-trader", "open": self.state.open_position is not None,
                "closed_count": len(closed), "winrate_pct": round(100.0 * wins / len(closed), 2) if closed else 0.0,
                "realised_pnl": self.state.realised_pnl, "balance": self.state.balance, "events": events or []}
