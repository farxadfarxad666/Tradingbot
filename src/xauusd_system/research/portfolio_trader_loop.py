"""Live multi-instrument portfolio paper-trader."""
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
from xauusd_system.research.portfolio import (
    DEFAULT_RISK_PCT, DEFAULT_SYMBOLS, PORTFOLIO_LIBRARY, conviction_mult, transaction_cost_r)
from xauusd_system.research.portfolio_config import load_config
from xauusd_system.research.swing_ensemble import Brick

_SENIOR = {"daily_swing", "h4_swing", "h2_swing"}
DEFAULT_STATUS = "data/runtime/portfolio_trader_status.json"
DEFAULT_STATE = "data/runtime/portfolio_trader_state.json"
DEFAULT_SYNC_STATUS = "data/runtime/portfolio_sync_status.json"


@dataclass
class PortfolioState:
    balance: float = 50_000.0
    peak: float = 50_000.0
    positions: dict = field(default_factory=dict)
    closed: list = field(default_factory=list)
    day: str = ""
    day_pnl: float = 0.0
    day_start_balance: float = 50_000.0
    day_start_equity: float = 50_000.0
    caught_up: bool = False
    last_entry: dict = field(default_factory=dict)
    kill_latched: bool = False
    kill_reason: str = ""
    bot_track_since: str = ""


def _regime(m15) -> int:
    d = resample_daily(m15)[:-1]
    if len(d) < 200:
        return 0
    c = [x.close for x in d]
    return 1 if ema(c, 50)[-1] > ema(c, 200)[-1] else -1


def _closed(tf):
    """Drop the still-forming last bucket so signals/stops use CLOSED bars only."""
    return tf[:-1] if len(tf) > 1 else []


def acquire_singleton_lock(name: str):
    """Exclusive cross-process lock so a SECOND instance can't run — two live"""
    import os
    import sys
    import tempfile

    path = os.path.join(tempfile.gettempdir(), name)
    f = open(path, "a+")  # noqa: SIM115 - handle intentionally kept open for the lock
    f.seek(0)
    try:
        try:
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except ImportError:  # pragma: no cover - non-Windows
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"[singleton] another instance already holds '{name}' — exiting", flush=True)
        sys.exit(1)
    _HELD_LOCKS.append(f)
    return f


_HELD_LOCKS: list = []


class PortfolioLiveTrader:
    def __init__(self, *, symbols=None, risk_pct: float = DEFAULT_RISK_PCT, balance: float = 50_000.0,
                 daily_stop_pct: float = 0.05, total_stop_pct: float = 0.10,
                 bricks: list[Brick] | None = None, state_path: str | Path = DEFAULT_STATE,
                 executor=None, total_risk_budget: float = 0.005, max_concurrent: int = 10,
                 catch_up: bool = False, max_per_symbol: int = 0,
                 sync_status_path: str = DEFAULT_SYNC_STATUS, stale_seconds: int = 900,
                 record_trades_db: bool = False) -> None:
        self.symbols = symbols or DEFAULT_SYMBOLS
        self.catch_up = catch_up
        self.sync_status_path = sync_status_path
        self.stale_seconds = stale_seconds
        self.max_per_symbol = max_per_symbol
        self.executor = executor
        self.total_risk_budget = total_risk_budget
        self.max_concurrent = max_concurrent
        self.risk_pct = (total_risk_budget / max_concurrent) if executor is not None else risk_pct
        self.daily_stop_pct = daily_stop_pct
        self.total_stop_pct = total_stop_pct
        self.prop_mode = False
        self.prop_dd_type = "trailing"
        self.conviction_sizing = False
        self.conviction_cap = 3
        self.derisk_enabled = False
        self.derisk_floor_pct = 0.06
        self.derisk_mult = 0.4
        self._floating_fail = 0
        self.bricks = {b.name: b for b in (bricks or PORTFOLIO_LIBRARY)}
        self.state_path = Path(state_path)
        self._equity: float | None = None
        self.bot_start_capital: float = balance
        self._bot_realized: float = 0.0
        self._bot_floating: float = 0.0
        self.record_trades_db = record_trades_db
        self.state = self._load(balance)

    def _load(self, balance: float) -> PortfolioState:
        if not self.state_path.exists():
            return PortfolioState(balance=balance, peak=balance)
        text = self.state_path.read_text(encoding="utf-8")
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            try:
                self.state_path.replace(self.state_path.with_name(self.state_path.name + ".corrupt"))
            except OSError:  # pragma: no cover - defensive
                pass
            raise
        known = {f for f in PortfolioState.__dataclass_fields__}
        st = PortfolioState(**{k: v for k, v in raw.items() if k in known})
        if "day_start_equity" not in raw:
            st.day_start_equity = st.day_start_balance
        return st

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.parent / (self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(asdict(self.state), indent=2, default=str), encoding="utf-8")
        tmp.replace(self.state_path)

    def _reload_config(self) -> None:
        """Live: re-read the operator config (dashboard-editable) every cycle so a"""
        if self.executor is None:
            return
        cfg = load_config()
        self.risk_pct = cfg.per_trade_risk_pct
        self.total_risk_budget = cfg.total_risk_budget
        self.max_concurrent = cfg.max_concurrent
        self.max_per_symbol = cfg.max_per_symbol
        self.daily_stop_pct = cfg.effective_daily_stop_pct
        self.total_stop_pct = cfg.effective_total_stop_pct
        self.prop_mode = cfg.prop_mode
        self.prop_dd_type = cfg.prop_dd_type
        self.conviction_sizing = cfg.conviction_sizing
        self.conviction_cap = cfg.conviction_cap
        self.derisk_enabled = cfg.derisk_enabled
        self.derisk_floor_pct = cfg.derisk_floor_pct
        self.derisk_mult = cfg.derisk_mult
        self.symbols = list(cfg.symbols)
        self.bot_start_capital = cfg.bot_start_capital
        try:
            acct = self.executor.account_balance()
            if acct and self.bot_start_capital > acct:
                self.bot_start_capital = acct
        except Exception:  # pragma: no cover - MT5 dependent
            pass

    def _bot_transition(self, now: datetime, events: list[str]) -> None:
        """Switch to BOT-SCOPED capital. Reseeds balance/peak/day baseline to the bot"""
        since, recovered = now, False
        if self.executor is not None:
            try:
                first = self.executor.first_bot_deal_time()
                if first is not None:
                    since, recovered = first, True
            except Exception:  # pragma: no cover - MT5 dependent
                pass
        self.state.bot_track_since = since.isoformat()
        self.state.balance = self.bot_start_capital
        self.state.peak = self.bot_start_capital
        if recovered:
            try:
                self.state.peak = max(self.bot_start_capital,
                                      self.executor.bot_equity_peak(since, self.bot_start_capital))
            except Exception:  # pragma: no cover - MT5 dependent; fall back to notional
                pass
        self.state.day_start_balance = self.bot_start_capital
        self.state.day_start_equity = self.bot_start_capital
        self.state.day_pnl = 0.0
        self.state.kill_latched = False
        self.state.kill_reason = ""
        msg = (f"BOT-SCOPED tracking on: notional ${self.bot_start_capital:,.0f}; "
               f"manual/other trades on this account now IGNORED by the risk engine")
        if recovered:
            msg += f" (state reset detected — recovered bot history from {since:%Y-%m-%d})"
        events.append(msg)

    def _refresh_bot_equity(self, *, full: bool) -> None:
        """Set state.balance / self._equity from the BOT's OWN P&L only (magic-scoped),"""
        since = datetime.fromisoformat(self.state.bot_track_since)
        if full:
            try:
                self._bot_realized = self.executor.bot_realized_pnl(since)
            except Exception:  # pragma: no cover - MT5 dependent; keep last good
                pass
        self.state.balance = self.bot_start_capital + self._bot_realized
        self.state.peak = max(self.state.peak, self.state.balance)
        try:
            self._bot_floating = self.executor.bot_floating_pnl()
            self._floating_fail = 0
        except Exception:
            self._floating_fail += 1
        self._equity = self.state.balance + self._bot_floating

    def _halted(self) -> bool:
        if self.prop_mode and self.prop_dd_type == "static" and self.bot_start_capital > 0:
            return (self.bot_start_capital - self.state.balance) / self.bot_start_capital >= self.total_stop_pct
        if self.state.peak <= 0:
            return True
        return (self.state.peak - self.state.balance) / self.state.peak >= self.total_stop_pct

    def _day_blocked(self) -> bool:
        if self.executor is not None and self._equity is not None:
            base = self.state.day_start_equity or self.state.day_start_balance
            return (self._equity - base) <= -self.daily_stop_pct * base
        return self.state.day_pnl <= -self.daily_stop_pct * self.state.balance

    def _data_stale(self) -> bool:
        """True if the MT5->Postgres sync has gone quiet — don't open on old prices."""
        p = Path(self.sync_status_path)
        if not p.exists():
            return True
        try:
            ts = datetime.fromisoformat(json.loads(p.read_text(encoding="utf-8"))["updated_at"])
        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
            return True
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - ts).total_seconds() > self.stale_seconds

    def _symbol_stale(self, sym: str) -> bool:
        """True if the last MT5 sync did not freshly fetch M15 for THIS symbol within"""
        p = Path(self.sync_status_path)
        if not p.exists():
            return True
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            per = payload.get("per_symbol_ok")
            if per is None:
                return False
            last_ok = per.get(sym)
            if last_ok is None:
                return True
            ts = datetime.fromisoformat(last_ok)
        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
            return True
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - ts).total_seconds() > self.stale_seconds

    def _enforce_kill_switch(self, events: list[str]) -> None:
        """On a daily/total breach: latch off and market-close EVERYTHING — and"""
        if self.executor is None:
            return
        if not self.state.kill_latched:
            reason = "total" if self._halted() else ("daily" if self._day_blocked() else "")
            if not reason:
                return
            self.state.kill_latched = True
            self.state.kill_reason = reason
            events.append(f"KILL-SWITCH ({reason}): halting + flattening")
        elif self.state.kill_reason == "daily" and self._halted():
            self.state.kill_reason = "total"
            events.append("KILL-SWITCH upgraded daily→total (drawdown breached 10%)")
        if not any(p.get("ticket") for b in self.state.positions.values() for p in b.values()):
            return
        try:
            self.executor.close_all()
        except Exception as exc:
            events.append(f"KILL-SWITCH: close_all failed ({type(exc).__name__}) — retrying next cycle")
        live = self._live_tickets(events)
        if live is None:
            return
        for sym, bricks in list(self.state.positions.items()):
            for name, pos in list(bricks.items()):
                if pos.get("ticket") and pos["ticket"] not in live:
                    self._close(sym, name, pos["stop_loss"], datetime.now(timezone.utc), events)
        remaining = sum(1 for b in self.state.positions.values() for p in b.values() if p.get("ticket"))
        if remaining:
            events.append(f"KILL-SWITCH: {remaining} leg(s) STILL OPEN at broker — retrying next cycle")

    def equity_guard_check(self) -> dict:
        """Lightweight BETWEEN-cycle guard (run every ~30s): refresh balance/equity,"""
        if self.executor is None:
            return self.status()
        self._reload_config()
        events: list[str] = []
        if not self.state.bot_track_since:
            self._bot_transition(datetime.now(timezone.utc), events)
        self._refresh_bot_equity(full=False)
        if datetime.now(timezone.utc).strftime("%Y-%m-%d") != self.state.day:
            self._refresh_bot_equity(full=True)
        prev_day = self.state.day
        self._rollover()
        n_closed = len(self.state.closed)
        self._reconcile(events)
        self._adopt_orphans(events)
        if len(self.state.closed) > n_closed:
            self._refresh_bot_equity(full=True)
        self.state.day_pnl = self.state.balance - self.state.day_start_balance
        if self.state.kill_latched or self._day_blocked() or self._halted():
            self._enforce_kill_switch(events)
        if events or self.state.day != prev_day:
            self._save()
        return self.status(events)

    def _rollover(self, now: datetime | None = None) -> None:
        """Day/year boundary housekeeping — called by BOTH the full cycle and the"""
        today = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
        if today == self.state.day:
            return
        new_year = self.state.day[:4] != today[:4]
        self.state.day = today
        self.state.day_pnl = 0.0
        self.state.day_start_balance = self.state.balance
        self.state.day_start_equity = self._equity if self._equity is not None else self.state.balance
        if self.state.kill_reason == "daily":
            self.state.kill_latched = False
            self.state.kill_reason = ""
        if new_year and not self.prop_mode:
            self.state.peak = self.state.balance
            if self.state.kill_reason == "total":
                self.state.kill_latched = False
                self.state.kill_reason = ""

    def evaluate(self, *, now: datetime | None = None) -> dict:
        events: list[str] = []
        self._reload_config()
        if self.executor is not None:
            if not self.state.bot_track_since:
                self._bot_transition(now or datetime.now(timezone.utc), events)
            self._refresh_bot_equity(full=True)
            self._reconcile(events)
            self._adopt_orphans(events)
        self._rollover(now)
        if self.executor is not None:
            self.state.day_pnl = self.state.balance - self.state.day_start_balance
            if self._equity is not None:
                base = self.state.day_start_equity or self.state.day_start_balance
                day_eq_pnl = self._equity - base
                if day_eq_pnl <= -0.5 * self.daily_stop_pct * base:
                    events.append(f"floating дневной P&L ${day_eq_pnl:+.0f} (equity ${self._equity:.0f}) — "
                                  f"guard −{self.daily_stop_pct*100:.0f}% при ${-self.daily_stop_pct*base:.0f}")
            self._enforce_kill_switch(events)
        stale = self._data_stale() if self.executor is not None else False
        if stale:
            events.append("data stale — no manage/entry, broker stop + reconcile only")
        if self.catch_up and not self.state.caught_up and not stale:
            self._catch_up(events)
            self.state.caught_up = True
        manage_only = [s for s, b in self.state.positions.items() if b and s not in self.symbols]
        for sym in list(self.symbols) + manage_only:
            entries_ok = sym in self.symbols
            sym_stale = stale or (self.executor is not None and self._symbol_stale(sym))
            try:
                m15 = db.load_ohlc(sym, "M15")
            except Exception as exc:  # pragma: no cover - DB dependent
                events.append(f"{sym}: data error {exc}")
                continue
            if len(m15) < 5000:
                continue
            if sym_stale and not stale:
                events.append(f"{sym}: feed stale — broker stop only, no manage/entry")
            regime = _regime(m15)
            self.state.positions.setdefault(sym, {})
            for name, brick in self.bricks.items():
                tf = _closed(resample_timeframe(m15, brick.timeframe_hours))
                if not tf:
                    continue
                if name in self.state.positions[sym] and not sym_stale:
                    self._manage(sym, name, brick, tf, events)
                if entries_ok and name not in self.state.positions[sym] and not sym_stale:
                    sig = latest_entry_signal(tf, brick.config)
                    key = f"{sym}/{name}"
                    if sig and self.state.last_entry.get(key) != sig["bar_time"] \
                            and self._allow(sym, name, sig, regime):
                        self._open(sym, name, brick, sig, events)
        self._save()
        return self.status(events)

    def _open_count(self) -> int:
        return sum(len(v) for v in self.state.positions.values())

    def _allow(self, sym: str, name: str, sig: dict, regime: int) -> bool:
        if self.state.kill_latched or self._halted() or self._day_blocked():
            return False
        if self._floating_fail >= 3:
            return False
        if self.executor is not None and self._open_count() >= self.max_concurrent:
            return False
        if self.max_per_symbol > 0 and len(self.state.positions.get(sym, {})) >= self.max_per_symbol:
            return False
        if regime != 0 and (regime == 1) != (sig["direction"] == "BUY"):
            return False
        if name == "h1_swing":
            opens = self.state.positions.get(sym, {})
            if not any(b in _SENIOR and p["direction"] == sig["direction"] for b, p in opens.items()):
                return False
        return True

    def _open(self, sym: str, name: str, brick: Brick, sig: dict, events: list[str]) -> None:
        entry, stop0 = sig["entry_price"], sig["stop_loss"]
        pos = {
            "direction": sig["direction"], "entry_price": entry, "stop0": stop0,
            "stop_loss": stop0, "atr": sig["atr"], "trail": brick.config.trail_atr_mult,
            "peak": entry, "last_bar_time": sig["bar_time"], "ticket": None, "lot": None,
            "entry_ts": datetime.now(timezone.utc).isoformat(),
        }
        if self.executor is not None:
            risk_money = self.state.balance * self.risk_pct
            direction = sig["direction"]
            conv_note = ""
            if self.conviction_sizing:
                opens = self.state.positions.get(sym, {})
                conv = 1 + sum(1 for p in opens.values() if p.get("direction") == direction)
                mult = conviction_mult(conv, self.conviction_cap)
                risk_money *= mult
                conv_note = f" conv={conv}x{mult:.2f}"
            if self.derisk_enabled and self.bot_start_capital > 0:
                dd_below_start = (self.bot_start_capital - self.state.balance) / self.bot_start_capital
                if dd_below_start >= self.derisk_floor_pct:
                    risk_money *= self.derisk_mult
                    conv_note += f" derisk{self.derisk_mult:.1f}@{dd_below_start*100:.0f}%"
            lot = self.executor.lot_for(sym, entry, stop0, risk_money, direction)
            if not lot:
                events.append(f"SKIP {sym}/{name}: lot sizing failed")
                return
            actual_risk = self.executor.risk_for(sym, entry, stop0, lot, direction)
            open_risk = self._open_risk_total()
            if open_risk + actual_risk > self.total_risk_budget * self.state.balance:
                events.append(f"SKIP {sym}/{name}: would breach {self.total_risk_budget*100:.1f}% total "
                              f"(${open_risk:.0f}+${actual_risk:.0f}>${self.total_risk_budget*self.state.balance:.0f})")
                return
            res = self.executor.open(sym, sig["direction"], lot, stop0)
            if res is None:
                events.append(f"SKIP {sym}/{name}: order rejected")
                return
            filled_lot = res["lot"]
            filled_risk = actual_risk * (filled_lot / lot) if lot else actual_risk
            pos["ticket"], pos["lot"], pos["entry_price"], pos["risk"] = (
                res["ticket"], filled_lot, res["price"], filled_risk)
            events.append(f"OPEN {sym}/{name} {sig['direction']} {res['lot']}lot @ {res['price']:.2f} "
                          f"risk ${actual_risk:.0f}{conv_note}" + (" [DRYRUN]" if res.get("dry_run") else ""))
            self.state.positions[sym][name] = pos
            self.state.last_entry[f"{sym}/{name}"] = sig["bar_time"]
            self._save()
            return
        events.append(f"OPEN {sym}/{name} {sig['direction']} @ {entry:.2f}")
        self.state.positions[sym][name] = pos
        self.state.last_entry[f"{sym}/{name}"] = sig["bar_time"]

    def _manage(self, sym: str, name: str, brick: Brick, tf, events: list[str]) -> None:
        pos = self.state.positions[sym][name]
        d = 1 if pos["direction"] == "BUY" else -1
        last = datetime.fromisoformat(pos["last_bar_time"])
        new_stop = pos["stop_loss"]
        for bar in tf:
            if bar.time <= last:
                continue
            hit = (bar.low <= new_stop) if d == 1 else (bar.high >= new_stop)
            if hit:
                exit_stop = new_stop
                if self.executor is None:
                    pos["last_bar_time"] = bar.time.isoformat()
                    pos["stop_loss"] = exit_stop
                    self._close(sym, name, exit_stop, bar.time, events)
                    return
                if self.executor.close(sym, pos["ticket"], pos["lot"], pos["direction"]):
                    pos["last_bar_time"] = bar.time.isoformat()
                    self._close(sym, name, exit_stop, bar.time, events)
                    self._save()
                    return
                events.append(f"CLOSE FAILED {sym}/{name} — retrying next cycle; tightening broker stop")
                if pos.get("ticket") and exit_stop != pos["stop_loss"]:
                    if self.executor.modify_stop(sym, pos["ticket"], exit_stop):
                        pos["stop_loss"] = exit_stop
                return
            if d == 1:
                pos["peak"] = max(pos["peak"], bar.high)
                new_stop = max(new_stop, pos["peak"] - pos["atr"] * pos["trail"])
            else:
                pos["peak"] = min(pos["peak"], bar.low)
                new_stop = min(new_stop, pos["peak"] + pos["atr"] * pos["trail"])
            pos["last_bar_time"] = bar.time.isoformat()
        if self.executor is None:
            pos["stop_loss"] = new_stop
        elif pos.get("ticket") and new_stop != pos["stop_loss"]:
            if self.executor.modify_stop(sym, pos["ticket"], new_stop):
                pos["stop_loss"] = new_stop

    def _close(self, sym: str, name: str, exit_price: float, exit_time: datetime, events: list[str]) -> None:
        pos = self.state.positions[sym].pop(name)
        d = 1 if pos["direction"] == "BUY" else -1
        sd = abs(pos["entry_price"] - pos["stop0"])
        r = (exit_price - pos["entry_price"]) * d / sd if sd else 0.0
        if self.executor is None and sd:
            r -= transaction_cost_r(sym, pos["entry_price"], sd)
        pnl = self.state.balance * self.risk_pct * r
        if self.executor is None:
            self.state.balance += pnl
            self.state.day_pnl += pnl
            self.state.peak = max(self.state.peak, self.state.balance)
        self.state.closed.append({"symbol": sym, "brick": name, "direction": pos["direction"],
                                  "exit_time": exit_time.isoformat(), "r": round(r, 2), "pnl": round(pnl, 2)})
        if self.executor is not None and self.record_trades_db and not self.state.kill_latched:
            try:
                db.save_trade("portfolio_swing", sym, direction=pos["direction"],
                              entry_ts=pos.get("entry_ts"), entry_price=pos["entry_price"],
                              exit_ts=exit_time.isoformat(), exit_price=exit_price,
                              lot=pos.get("lot"), pnl=round(pnl, 2), reason=name)
            except Exception as exc:  # pragma: no cover - DB dependent
                events.append(f"DB trade-record failed: {type(exc).__name__}")
        events.append(f"CLOSE {sym}/{name} {pos['direction']} R={r:+.2f} ${pnl:+.0f}")

    def _live_tickets(self, events: list[str]) -> dict | None:
        """Broker open positions, or None if the broker is UNREACHABLE. open_tickets()"""
        try:
            return self.executor.open_tickets()
        except Exception as exc:
            if not any("broker unreachable" in e for e in events):
                events.append(f"broker unreachable ({type(exc).__name__}) — skip reconcile/adopt/flatten")
            return None

    def _reconcile(self, events: list[str]) -> None:
        """Live: book any position the broker already closed (stop hit between cycles)"""
        live = self._live_tickets(events)
        if live is None:
            return
        for sym, bricks in list(self.state.positions.items()):
            for name, pos in list(bricks.items()):
                tk = pos.get("ticket")
                if tk and tk not in live:
                    info = self.executor.realized_exit(tk)
                    exit_price = info["exit_price"] if info else pos["stop_loss"]
                    self._close(sym, name, exit_price, datetime.now(timezone.utc), events)
                    events[-1] += " [broker-closed]" + ("" if info else " (assumed stop — no history)")

    def _adopt_orphans(self, events: list[str]) -> None:
        """SAFETY NET (audit C1): bring any broker position carrying our magic that is"""
        live = self._live_tickets(events)
        if live is None:
            return
        known = {p.get("ticket") for b in self.state.positions.values() for p in b.values() if p.get("ticket")}
        for tk, bp in live.items():
            if tk in known:
                continue
            sym = self.executor.our_symbol(bp.symbol) or bp.symbol
            direction = "BUY" if bp.type == 0 else "SELL"
            entry, sl, lot = float(bp.price_open), float(bp.sl), float(bp.volume)
            has_sl = sl != 0.0
            risk = (self.executor.risk_for(sym, entry, sl, lot, direction) if has_sl
                    else self.risk_pct * self.state.balance)
            self.state.positions.setdefault(sym, {})[f"adopted_{tk}"] = {
                "direction": direction, "entry_price": entry, "stop0": sl if has_sl else entry,
                "stop_loss": sl if has_sl else entry, "atr": 0.0, "trail": 0.0, "peak": entry,
                "last_bar_time": datetime.now(timezone.utc).isoformat(),
                "ticket": tk, "lot": lot, "risk": risk, "adopted": True,
            }
            events.append(f"ADOPTED ORPHAN {sym}/#{tk} {direction} {lot}lot @ {entry:.2f} sl {sl:.2f} "
                          f"risk ${risk:.0f}" + ("" if has_sl else " — NO BROKER SL!")
                          + " — was missing from state (crash/mis-bind); reconcile manually")

    def _open_risk_total(self) -> float:
        """Sum of $ open risk across all positions. Backfills a missing `risk` key"""
        total = 0.0
        for sym, bricks in self.state.positions.items():
            for pos in bricks.values():
                r = pos.get("risk")
                if (r is None or not r) and pos.get("lot") and self.executor is not None:
                    r = self.executor.risk_for(sym, pos["entry_price"], pos["stop0"], pos["lot"], pos["direction"])
                    if r and r > 0:
                        pos["risk"] = r
                    else:
                        r = self.risk_pct * self.state.balance
                total += r or 0.0
        return total

    def _synth_signal(self, sym: str, name: str, m15, direction: str) -> dict | None:
        """A catch-up entry at the CURRENT price with a fresh 5xATR stop —"""
        brick = self.bricks[name]
        tf = resample_timeframe(m15, brick.timeframe_hours)
        if len(tf) < 20:
            return None
        trs = [max(tf[i].high - tf[i].low, abs(tf[i].high - tf[i - 1].close),
                   abs(tf[i].low - tf[i - 1].close)) for i in range(1, len(tf))]
        atr = sum(trs[-14:]) / 14
        entry = m15[-1].close
        d = 1 if direction == "BUY" else -1
        stop = entry - d * atr * brick.config.trail_atr_mult
        return {"direction": direction, "entry_price": entry, "stop_loss": stop,
                "atr": atr, "bar_time": m15[-1].time.isoformat()}

    def _catch_up(self, events: list[str]) -> None:
        """One-shot: enter every trend that is ALREADY running right now (the"""
        from xauusd_system.research.portfolio import instrument_trades

        rev = {"D1": "daily_swing", "H4": "h4_swing", "H2": "h2_swing", "H1": "h1_swing"}
        order = {"D1": 0, "H4": 1, "H2": 2, "H1": 3}
        events.append("CATCH-UP: entering already-running trends")
        for sym in self.symbols:
            try:
                m15 = db.load_ohlc(sym, "M15")
            except Exception:
                continue
            if len(m15) < 5000:
                continue
            regime = _regime(m15)
            lb = m15[-1].time
            self.state.positions.setdefault(sym, {})
            active = [t for t in instrument_trades(sym)
                      if t.exit_time and t.exit_time >= lb - timedelta(hours=3)]
            for t in sorted(active, key=lambda x: order.get(x.timeframe, 9)):
                name = rev.get(t.timeframe)
                if not name or name not in self.bricks or name in self.state.positions[sym]:
                    continue
                sig = self._synth_signal(sym, name, m15, t.direction)
                if sig and self._allow(sym, name, sig, regime):
                    self._open(sym, name, self.bricks[name], sig, events)

    def status(self, events: list[str] | None = None) -> dict:
        opens = sum(len(v) for v in self.state.positions.values())
        dd = (self.state.peak - self.state.balance) / self.state.peak * 100.0 if self.state.peak else 0.0
        return {
            "status": "portfolio-live-trader", "balance": round(self.state.balance, 2),
            "equity": round(self._equity, 2) if self._equity is not None else None,
            "day_equity_pnl": round(self._equity - (self.state.day_start_equity or self.state.day_start_balance), 2) if self._equity is not None else None,
            "open_positions": opens, "closed_count": len(self.state.closed),
            "drawdown_pct": round(dd, 2), "day_pnl": round(self.state.day_pnl, 2),
            "halted": self._halted(), "kill_latched": self.state.kill_latched,
            "kill_reason": self.state.kill_reason, "updated_at": datetime.now(timezone.utc).isoformat(),
            "events": events or [],
        }


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI
    p = argparse.ArgumentParser(description="Live multi-instrument portfolio paper-trader")
    p.add_argument("--risk-pct", type=float, default=DEFAULT_RISK_PCT)
    p.add_argument("--balance", type=float, default=50_000.0)
    p.add_argument("--status-path", default=DEFAULT_STATUS)
    p.add_argument("--state-path", default=DEFAULT_STATE)
    p.add_argument("--interval-seconds", type=int, default=0)
    p.add_argument("--execution", choices=["paper", "mt5_dryrun", "mt5"], default="paper",
                   help="paper=sim only; mt5_dryrun=compute real lots/orders but DON'T send; mt5=REAL orders")
    p.add_argument("--total-risk-budget", type=float, default=0.005, help="live: max total open risk (0.005=0.5%)")
    p.add_argument("--max-concurrent", type=int, default=10, help="live: cap on simultaneous positions")
    p.add_argument("--catch-up", action="store_true",
                   help="on first cycle, enter trends already running (one-shot), then trade normally")
    p.add_argument("--max-per-symbol", type=int, default=0,
                   help="cap timeframes per instrument (0=unlimited, 2=max 2 TF/instrument)")
    args = p.parse_args(argv)

    _lock = None  # noqa: F841 - held for the process lifetime to block a 2nd live trader
    if args.execution == "mt5":
        _lock = acquire_singleton_lock("pf_trader_live.lock")
    elif args.execution == "mt5_dryrun":
        _lock = acquire_singleton_lock(f"pf_trader_{Path(args.state_path).stem}.lock")

    executor = None
    if args.execution != "paper":
        from xauusd_system.research.portfolio_mt5_executor import MT5Executor
        executor = MT5Executor(dry_run=(args.execution == "mt5_dryrun"))
        mode = "DRY-RUN (no real orders)" if args.execution == "mt5_dryrun" else "*** REAL MT5 ORDERS ***"
        print(f"[execution] {mode} | budget {args.total_risk_budget*100:.2f}% / {args.max_concurrent} = "
              f"{args.total_risk_budget/args.max_concurrent*100:.3f}% per trade", flush=True)
    trader = PortfolioLiveTrader(risk_pct=args.risk_pct, balance=args.balance, state_path=args.state_path,
                                 executor=executor, total_risk_budget=args.total_risk_budget,
                                 max_concurrent=args.max_concurrent, catch_up=args.catch_up,
                                 max_per_symbol=args.max_per_symbol,
                                 record_trades_db=(args.execution == "mt5"))

    def _cycle() -> None:
        st = trader.evaluate()
        Path(args.status_path).parent.mkdir(parents=True, exist_ok=True)
        Path(args.status_path).write_text(json.dumps(st, indent=2, default=str), encoding="utf-8")
        print(f"portfolio open={st['open_positions']} closed={st['closed_count']} "
              f"balance=${st['balance']:,.0f} DD={st['drawdown_pct']}% halted={st['halted']} events={st['events']}", flush=True)

    if args.interval_seconds <= 0:
        _cycle()
        return

    if executor is None:
        while True:
            try:
                _cycle()
            except Exception as exc:
                print(f"portfolio cycle error={type(exc).__name__}: {exc}", flush=True)
            time.sleep(args.interval_seconds)

    guard_seconds = 30
    last_full = 0.0
    while True:
        try:
            now = time.monotonic()
            if now - last_full >= args.interval_seconds:
                _cycle()
                last_full = now
            else:
                st = trader.equity_guard_check()
                Path(args.status_path).write_text(json.dumps(st, indent=2, default=str), encoding="utf-8")
                if st["events"]:
                    print(f"[equity-guard] {st['events']}", flush=True)
        except Exception as exc:
            print(f"portfolio cycle error={type(exc).__name__}: {exc}", flush=True)
        time.sleep(guard_seconds)


if __name__ == "__main__":  # pragma: no cover
    main()
