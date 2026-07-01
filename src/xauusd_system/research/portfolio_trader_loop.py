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
    positions: dict = field(default_factory=dict)  # symbol -> {brick: pos}
    closed: list = field(default_factory=list)
    day: str = ""
    day_pnl: float = 0.0
    day_start_balance: float = 50_000.0
    # start-of-day EQUITY (balance + floating) baseline for the daily-5% guard. The
    # FTMO daily limit is measured on equity vs day-START equity; using realized
    # balance as the baseline (day_start_balance) under-measures the day's loss by any
    # floating PROFIT carried over midnight (audit H2). Kept separate so the realized
    # day_pnl display (balance - day_start_balance) stays meaningful.
    day_start_equity: float = 50_000.0
    caught_up: bool = False  # one-shot: entered already-running trends on launch
    last_entry: dict = field(default_factory=dict)  # "sym/brick" -> bar_time (no same-bar re-entry)
    kill_latched: bool = False  # kill-switch tripped + flattened; blocks new entries
    kill_reason: str = ""       # "daily" (resets next day) | "total" (permanent)
    # Bot-scoped tracking anchor: when set (ISO), balance/equity/kill measure only the
    # bot's OWN P&L (magic 770001) since this moment — base capital + realized + floating
    # — so manual/other trading on the same account never moves the bot's risk engine.
    bot_track_since: str = ""


def _regime(m15) -> int:
    d = resample_daily(m15)[:-1]  # drop the still-forming current day (no repaint)
    if len(d) < 200:
        return 0
    c = [x.close for x in d]
    return 1 if ema(c, 50)[-1] > ema(c, 200)[-1] else -1


def _closed(tf):
    """Drop the still-forming last bucket so signals/stops use CLOSED bars only.
    The M15 feed always includes the current (forming) bar, so the last resampled
    bucket is always the in-progress period — evaluating it would repaint."""
    return tf[:-1] if len(tf) > 1 else []


def acquire_singleton_lock(name: str):
    """Exclusive cross-process lock so a SECOND instance can't run — two live
    traders (or two supervisors) would place duplicate broker orders at 2x risk
    and clobber the shared state file. Returns the held file handle (the caller
    MUST keep a reference for the process lifetime); exits the process if another
    instance already holds the lock."""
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
    _HELD_LOCKS.append(f)  # keep a hard ref so GC can't close the fd and release the lock
    return f


_HELD_LOCKS: list = []  # module-global so the lock's liveness never depends on the caller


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
        self.max_per_symbol = max_per_symbol  # 0 = unlimited; e.g. 2 = max 2 timeframes/instrument
        # paper mode keeps risk_pct; live mode divides the TOTAL risk budget
        # (passed in via --total-risk-budget, currently 14.4% from
        # portfolio.TOTAL_RISK_BUDGET) across up to max_concurrent positions so
        # aggregate open risk never exceeds it. Per-trade size is therefore
        # total_risk_budget / max_concurrent (= 0.80% at 14.4% / 18).
        self.executor = executor
        self.total_risk_budget = total_risk_budget
        self.max_concurrent = max_concurrent
        self.risk_pct = (total_risk_budget / max_concurrent) if executor is not None else risk_pct
        self.daily_stop_pct = daily_stop_pct
        self.total_stop_pct = total_stop_pct
        # prop-firm enforcement (live, from config) — off by default; gates the
        # annual kill-switch reset (H4) and selects static-vs-trailing total DD (M1)
        self.prop_mode = False
        self.prop_dd_type = "trailing"
        self.conviction_sizing = False  # size by multi-TF alignment (operator-toggled)
        self.conviction_cap = 3
        self.derisk_enabled = False     # cut size near the static floor (prop blow-risk guard)
        self.derisk_floor_pct = 0.06
        self.derisk_mult = 0.4
        self._floating_fail = 0  # consecutive floating-refresh failures (D-M3 fail-safe)
        self.bricks = {b.name: b for b in (bricks or PORTFOLIO_LIBRARY)}
        self.state_path = Path(state_path)
        self._equity: float | None = None  # live floating equity (transient, refreshed each cycle)
        self.bot_start_capital: float = balance  # live: bot's notional slice (from config)
        self._bot_realized: float = 0.0          # cached bot realized P&L (refreshed full cycle)
        self._bot_floating: float = 0.0          # cached bot floating P&L (last-good on MT5 error)
        self.record_trades_db = record_trades_db  # write the bot's OWN closed trades to market.trades
        self.state = self._load(balance)

    def _load(self, balance: float) -> PortfolioState:
        if not self.state_path.exists():
            return PortfolioState(balance=balance, peak=balance)  # cold start
        # A corrupt state file must NOT silently reset (that would erase the day's
        # drawdown and unblock the daily kill-switch). Refuse to trade instead — but
        # QUARANTINE the unparseable file first (D-M1) so the supervisor's restart
        # doesn't crash-loop forever on the SAME bad file: the next start finds no file,
        # cold-starts, and the live path recovers the bot's real drawdown from the
        # broker (_bot_transition → first_bot_deal_time). Still RAISES this run.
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
        # back-compat: an older state file has no day_start_equity (H2 field). Seed it from
        # the realized day-start baseline so the daily guard is sane on the deploy day until
        # the next midnight rollover anchors it to true start-of-day equity.
        if "day_start_equity" not in raw:
            st.day_start_equity = st.day_start_balance
        return st

    def _save(self) -> None:
        # atomic write: a crash mid-write must not leave a truncated/corrupt state
        # file (which _load refuses to trade on → supervisor crash-loop).
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.parent / (self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(asdict(self.state), indent=2, default=str), encoding="utf-8")
        tmp.replace(self.state_path)

    def _reload_config(self) -> None:
        """Live: re-read the operator config (dashboard-editable) every cycle so a
        change to risk / caps / kill-switch / prop applies to the RUNNING book without
        a restart. Paper/backtest keep the values they were constructed with. All
        values are already clamped to sane ranges by load_config (fail-safe)."""
        if self.executor is None:
            return
        cfg = load_config()
        self.risk_pct = cfg.per_trade_risk_pct
        self.total_risk_budget = cfg.total_risk_budget
        self.max_concurrent = cfg.max_concurrent
        self.max_per_symbol = cfg.max_per_symbol
        self.daily_stop_pct = cfg.effective_daily_stop_pct   # prop limits override when prop_mode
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
        # (F6) the bot's notional can't exceed the REAL account it trades in — cap a
        # fat-finger (e.g. $4M typed on a $64k account) so sizing can't blow past margin.
        # This account read is ONLY a sanity bound, never used for sizing (which stays
        # bot_start_capital + the bot's own P&L), so manual money still can't move risk.
        try:
            acct = self.executor.account_balance()
            if acct and self.bot_start_capital > acct:
                self.bot_start_capital = acct
        except Exception:  # pragma: no cover - MT5 dependent
            pass

    def _bot_transition(self, now: datetime, events: list[str]) -> None:
        """Switch to BOT-SCOPED capital. Reseeds balance/peak/day baseline to the bot
        notional and clears any account-derived latch. Does NOT touch entries/exits/
        trailing/sizing-% — only the capital base the risk engine measures against.

        SAFETY (audit C1): if the bot has ALREADY traded (broker shows prior magic
        deals), this is a re-transition after a lost/reset state file — anchor at the
        FIRST real deal so the bot's accumulated realized P&L (its drawdown) is
        recovered from the broker, instead of silently resetting to full notional and
        resuming into a possibly-blown account. True first start (no deals) anchors now."""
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
        # peak: on a RECOVERY (lost state file) reconstruct the true drawdown peak from the
        # broker's realized-equity curve — seeding peak=notional would reset the trailing
        # total kill-switch baseline to the drawn-down value and loosen it (audit B-M2).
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
        """Set state.balance / self._equity from the BOT's OWN P&L only (magic-scoped),
        never the shared account. ``full`` re-queries realized P&L from the broker; the
        fast guard reuses the cached realized and refreshes only floating. Fail-safe:
        a transient MT5 error keeps the last good values (never zeroes the base)."""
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
        except Exception:  # keep LAST-GOOD floating; a transient MT5 error must not wipe a
            self._floating_fail += 1  # bleeding floating loss to 0 and un-trip the daily guard.
            # but a PERSISTENT failure freezes floating at a stale value — count it so
            # _allow can fail-safe (block new entries) rather than trust stale floating (D-M3)
        self._equity = self.state.balance + self._bot_floating  # the daily guard mid-drawdown

    def _halted(self) -> bool:
        # prop STATIC drawdown (M1): measured from a fixed start (bot notional), not the
        # trailing peak. prop_dd_type is operator-selectable and was previously stored +
        # shown but never consumed — _halted always used trailing.
        if self.prop_mode and self.prop_dd_type == "static" and self.bot_start_capital > 0:
            return (self.bot_start_capital - self.state.balance) / self.bot_start_capital >= self.total_stop_pct
        if self.state.peak <= 0:  # defensive: no valid baseline — fail SAFE (treat as
            return True           # halted) rather than divide by zero on the kill predicate
        return (self.state.peak - self.state.balance) / self.state.peak >= self.total_stop_pct

    def _day_blocked(self) -> bool:
        # FTMO daily 5%: live, measure on EQUITY (balance + floating) vs the day-START
        # EQUITY — an open book bleeding unrealised loss must trip the guard BEFORE it
        # closes. The baseline is start-of-day EQUITY (day_start_equity), NOT realized
        # balance: using realized balance under-measures the day's loss by any floating
        # PROFIT carried over midnight (audit H2). Checking realized day_pnl alone is
        # blind to a correlated red day (open risk up to ~12.8% gross — past the 5%).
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
        """True if the last MT5 sync did not freshly fetch M15 for THIS symbol within
        stale_seconds. A single dead feed (one instrument de-selected / subscription
        lapse) must not trade or trail on frozen prices behind a fresh GLOBAL heartbeat.
        Back-compat: a sync that doesn't publish `per_symbol_ok` falls back to the
        global heartbeat only (returns False here)."""
        p = Path(self.sync_status_path)
        if not p.exists():
            return True
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            per = payload.get("per_symbol_ok")
            if per is None:
                return False  # older sync format — rely on the global heartbeat only
            last_ok = per.get(sym)
            if last_ok is None:
                return True   # map present but this symbol absent → its feed failed
            ts = datetime.fromisoformat(last_ok)
        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
            return True
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - ts).total_seconds() > self.stale_seconds

    def _enforce_kill_switch(self, events: list[str]) -> None:
        """On a daily/total breach: latch off and market-close EVERYTHING — and
        VERIFY it closed. If close_all() leaves a leg open at the broker (market
        closed / no liquidity / requote exhausted), KEEP it in state and retry
        every cycle until open_tickets() is empty; a leg is booked only once the
        broker confirms it's gone. Assuming close_all() succeeded (the old code)
        would pop every position locally and latch 'flat' while real positions
        bled past the limit, unmanaged."""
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
            # A daily latch that later deepened past the total −10% must be UPGRADED to
            # "total", else the midnight daily-clear (_rollover) would unlatch a genuine
            # total breach. Don't rely on same-tick re-latch to re-establish it.
            self.state.kill_reason = "total"
            events.append("KILL-SWITCH upgraded daily→total (drawdown breached 10%)")
        # latched: flatten and verify against the broker, retrying any leg left open
        if not any(p.get("ticket") for b in self.state.positions.values() for p in b.values()):
            return
        try:
            self.executor.close_all()
        except Exception as exc:  # close_all reads open_tickets — may raise on disconnect
            events.append(f"KILL-SWITCH: close_all failed ({type(exc).__name__}) — retrying next cycle")
        live = self._live_tickets(events)
        if live is None:  # broker unreachable — DON'T book legs flat on an unconfirmed read;
            return        # latch stays set, real positions stay protected by broker stops, retry
        for sym, bricks in list(self.state.positions.items()):
            for name, pos in list(bricks.items()):
                if pos.get("ticket") and pos["ticket"] not in live:
                    self._close(sym, name, pos["stop_loss"], datetime.now(timezone.utc), events)
        remaining = sum(1 for b in self.state.positions.values() for p in b.values() if p.get("ticket"))
        if remaining:
            events.append(f"KILL-SWITCH: {remaining} leg(s) STILL OPEN at broker — retrying next cycle")

    def equity_guard_check(self) -> dict:
        """Lightweight BETWEEN-cycle guard (run every ~30s): refresh balance/equity,
        do day/year rollover, and trip the kill-switch if the daily-5% (on equity
        incl. floating) or the total halt is breached — WITHOUT the full signal
        evaluation. Closes the 10-minute blind window where a fast correlated move
        (up to ~12.8% gross open risk at 0.8%/trade) could blow past the 5% daily
        limit between full cycles. ALWAYS returns a status dict (a heartbeat so the
        status file's updated_at stays fresh between full cycles)."""
        if self.executor is None:
            return self.status()
        self._reload_config()  # kill-switch limits stay fresh between full cycles too
        events: list[str] = []
        if not self.state.bot_track_since:
            self._bot_transition(datetime.now(timezone.utc), events)
        self._refresh_bot_equity(full=False)  # bot-scoped; reuse cached realized, fresh floating
        # (F2) at a day boundary in a guard tick, re-query realized BEFORE rebaselining so
        # the new day-start baseline isn't anchored to a stale (pre-close) balance
        if datetime.now(timezone.utc).strftime("%Y-%m-%d") != self.state.day:
            self._refresh_bot_equity(full=True)
        prev_day = self.state.day
        self._rollover()  # keep the daily baseline + latches correct across midnight
        n_closed = len(self.state.closed)
        self._reconcile(events)  # book any leg the broker closed since the last full cycle
        self._adopt_orphans(events)  # C1: re-track any broker leg missing from state
        # (C2) if a bot leg just closed, its realized isn't in the cached balance yet —
        # re-query so the kill-switch sees the realized loss now, not 600s later
        if len(self.state.closed) > n_closed:
            self._refresh_bot_equity(full=True)
        # accurate heartbeat: refresh realized day P&L like the full cycle does, so the
        # status file isn't stale between 600s cycles
        self.state.day_pnl = self.state.balance - self.state.day_start_balance
        if self.state.kill_latched or self._day_blocked() or self._halted():
            self._enforce_kill_switch(events)
        if events or self.state.day != prev_day:  # persist a kill/reconcile action or a rollover
            self._save()
        return self.status(events)

    def _rollover(self, now: datetime | None = None) -> None:
        """Day/year boundary housekeeping — called by BOTH the full cycle and the
        fast equity guard so the daily-5% baseline and the kill latches never go
        stale at midnight UTC. Without this, the guard (running between 600s full
        cycles) would measure the daily 5% against yesterday's baseline and leave a
        daily/total latch uncleared for up to a full cycle after the boundary."""
        today = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
        if today == self.state.day:
            return
        new_year = self.state.day[:4] != today[:4]
        self.state.day = today
        self.state.day_pnl = 0.0
        self.state.day_start_balance = self.state.balance
        # start-of-day EQUITY baseline (incl. floating) for the daily-5% guard (H2)
        self.state.day_start_equity = self._equity if self._equity is not None else self.state.balance
        if self.state.kill_reason == "daily":  # daily latch clears on a new day
            self.state.kill_latched = False
            self.state.kill_reason = ""
        # ANNUAL reset: the total-10% halt is a per-YEAR limit — Jan 1 rebaselines the
        # peak to current balance and clears a total halt (a chop year that tripped it
        # resumes next year). Most profitable handling; matches portfolio_backtest_report.
        # GATED on NOT prop_mode (H4): a prop firm's max-drawdown is absolute and does
        # NOT reset at the year boundary — clearing a prop total halt on Jan 1 would
        # resume trading into an already-blown account and is an instant rule violation.
        if new_year and not self.prop_mode:
            self.state.peak = self.state.balance
            if self.state.kill_reason == "total":
                self.state.kill_latched = False
                self.state.kill_reason = ""

    def evaluate(self, *, now: datetime | None = None) -> dict:
        events: list[str] = []
        self._reload_config()  # apply any dashboard edit to risk/caps/kill/prop this cycle
        # live: the bot sizes + measures kill-switch off ITS OWN notional (base + magic-
        # 770001 realized + floating), NOT the shared account balance — so manual / other
        # trading on the same account never moves the bot's risk.
        if self.executor is not None:
            if not self.state.bot_track_since:
                self._bot_transition(now or datetime.now(timezone.utc), events)
            self._refresh_bot_equity(full=True)
            self._reconcile(events)
            self._adopt_orphans(events)  # C1: re-track any broker leg missing from state
        self._rollover(now)
        if self.executor is not None:
            self.state.day_pnl = self.state.balance - self.state.day_start_balance
            if self._equity is not None:  # warn once floating day-loss passes half the 5% guard
                base = self.state.day_start_equity or self.state.day_start_balance
                day_eq_pnl = self._equity - base
                if day_eq_pnl <= -0.5 * self.daily_stop_pct * base:
                    events.append(f"⚠ floating дневной P&L ${day_eq_pnl:+.0f} (equity ${self._equity:.0f}) — "
                                  f"guard −{self.daily_stop_pct*100:.0f}% при ${-self.daily_stop_pct*base:.0f}")
            self._enforce_kill_switch(events)
        stale = self._data_stale() if self.executor is not None else False
        if stale:
            events.append("data stale — no manage/entry, broker stop + reconcile only")
        if self.catch_up and not self.state.caught_up and not stale:
            self._catch_up(events)
            self.state.caught_up = True
        # Manage every symbol that HOLDS a position (incl. ones removed from the active
        # set while still open — M3), but only OPEN new entries on the active symbols.
        manage_only = [s for s, b in self.state.positions.items() if b and s not in self.symbols]
        for sym in list(self.symbols) + manage_only:
            entries_ok = sym in self.symbols
            # per-symbol freshness: a single dead feed must not trade/trail on frozen
            # prices even when the global heartbeat is green (broker stop + _reconcile,
            # which already ran above, still protect any open leg on this symbol).
            sym_stale = stale or (self.executor is not None and self._symbol_stale(sym))
            try:
                m15 = db.load_ohlc(sym, "M15")
            except Exception as exc:  # pragma: no cover - DB dependent
                events.append(f"{sym}: data error {exc}")
                continue
            if len(m15) < 5000:
                continue
            if sym_stale and not stale:  # global staleness already announced once above
                events.append(f"{sym}: feed stale — broker stop only, no manage/entry")
            regime = _regime(m15)
            self.state.positions.setdefault(sym, {})
            for name, brick in self.bricks.items():
                tf = _closed(resample_timeframe(m15, brick.timeframe_hours))  # CLOSED bars only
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
        if self._floating_fail >= 3:  # blind to floating for ≥3 cycles — don't add risk
            return False              # while the daily-equity guard can't see a fresh loss (D-M3)
        if self.executor is not None and self._open_count() >= self.max_concurrent:
            return False  # cap concurrent positions so total risk stays within budget
        if self.max_per_symbol > 0 and len(self.state.positions.get(sym, {})) >= self.max_per_symbol:
            return False  # cap timeframes per instrument (avoid single-symbol concentration)
        if regime != 0 and (regime == 1) != (sig["direction"] == "BUY"):
            return False  # regime filter
        if name == "h1_swing":  # hierarchy: H1 confirms an open senior same-direction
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
            "entry_ts": datetime.now(timezone.utc).isoformat(),  # for the market.trades record
        }
        if self.executor is not None:  # live: place a real order with broker-side stop
            risk_money = self.state.balance * self.risk_pct
            direction = sig["direction"]
            conv_note = ""
            if self.conviction_sizing:
                # size by multi-TF alignment: count same-direction same-symbol positions
                # ALREADY open + this one (causal). risk-neutral mult (avg ~1); the hard-cap
                # below still bounds total open risk, so concentration can't exceed budget.
                opens = self.state.positions.get(sym, {})
                conv = 1 + sum(1 for p in opens.values() if p.get("direction") == direction)
                mult = conviction_mult(conv, self.conviction_cap)
                risk_money *= mult
                conv_note = f" conv={conv}x{mult:.2f}"
            # DE-RISK near the floor: once drawdown BELOW START reaches derisk_floor_pct,
            # cut size (validated: turns 0.8% into fewer prop blow-ups than fixed 0.6%). Uses
            # below-start (the STATIC prop floor distance), the binding metric for this account.
            if self.derisk_enabled and self.bot_start_capital > 0:
                dd_below_start = (self.bot_start_capital - self.state.balance) / self.bot_start_capital
                if dd_below_start >= self.derisk_floor_pct:
                    risk_money *= self.derisk_mult
                    conv_note += f" derisk{self.derisk_mult:.1f}@{dd_below_start*100:.0f}%"
            lot = self.executor.lot_for(sym, entry, stop0, risk_money, direction)
            if not lot:
                events.append(f"SKIP {sym}/{name}: lot sizing failed")
                return
            # HARD CAP: total open risk must never exceed total_risk_budget
            actual_risk = self.executor.risk_for(sym, entry, stop0, lot, direction)
            open_risk = self._open_risk_total()  # backfills any missing risk key (H3)
            if open_risk + actual_risk > self.total_risk_budget * self.state.balance:
                events.append(f"SKIP {sym}/{name}: would breach {self.total_risk_budget*100:.1f}% total "
                              f"(${open_risk:.0f}+${actual_risk:.0f}>${self.total_risk_budget*self.state.balance:.0f})")
                return
            res = self.executor.open(sym, sig["direction"], lot, stop0)
            if res is None:
                events.append(f"SKIP {sym}/{name}: order rejected")
                return
            # On a PARTIAL fill the broker books fewer lots than requested; book the
            # risk of the FILLED lot, not the intended lot (risk is linear in volume),
            # so the running open-risk sum reflects reality instead of over-counting.
            filled_lot = res["lot"]
            filled_risk = actual_risk * (filled_lot / lot) if lot else actual_risk
            pos["ticket"], pos["lot"], pos["entry_price"], pos["risk"] = (
                res["ticket"], filled_lot, res["price"], filled_risk)
            events.append(f"OPEN {sym}/{name} {sig['direction']} {res['lot']}lot @ {res['price']:.2f} "
                          f"risk ${actual_risk:.0f}{conv_note}" + (" [DRYRUN]" if res.get("dry_run") else ""))
            self.state.positions[sym][name] = pos
            self.state.last_entry[f"{sym}/{name}"] = sig["bar_time"]
            self._save()  # persist the ticket immediately — a crash now must not orphan it
            return
        events.append(f"OPEN {sym}/{name} {sig['direction']} @ {entry:.2f}")
        self.state.positions[sym][name] = pos
        self.state.last_entry[f"{sym}/{name}"] = sig["bar_time"]

    def _manage(self, sym: str, name: str, brick: Brick, tf, events: list[str]) -> None:
        pos = self.state.positions[sym][name]
        d = 1 if pos["direction"] == "BUY" else -1
        last = datetime.fromisoformat(pos["last_bar_time"])
        new_stop = pos["stop_loss"]  # candidate; only committed once confirmed
        for bar in tf:
            if bar.time <= last:
                continue
            # NO intrabar look-ahead (audit H8): test the bar against the stop from PRIOR
            # bars FIRST; only ratchet with THIS bar's extreme if it did not exit. Matches
            # the corrected backtest (daily_swing) so paper R == backtest R.
            hit = (bar.low <= new_stop) if d == 1 else (bar.high >= new_stop)
            if hit:
                exit_stop = new_stop  # the (pre-ratchet) level that was actually hit
                if self.executor is None:  # paper: we own the exit
                    pos["last_bar_time"] = bar.time.isoformat()
                    pos["stop_loss"] = exit_stop
                    self._close(sym, name, exit_stop, bar.time, events)
                    return
                # live: our trail is hit — close at market (broker stop may be lower)
                if self.executor.close(sym, pos["ticket"], pos["lot"], pos["direction"]):
                    pos["last_bar_time"] = bar.time.isoformat()
                    self._close(sym, name, exit_stop, bar.time, events)
                    self._save()
                    return
                # close FAILED (requote exhausted / market closed / no liquidity): do NOT
                # advance last_bar_time past this hit bar — leaving it lets the NEXT cycle
                # re-detect the hit and retry the close (the old code advanced the bar and
                # silently forgot the exit, stranding the position on a stale stop). Push
                # the tightened stop to the broker now so it enforces our level meanwhile.
                events.append(f"CLOSE FAILED {sym}/{name} — retrying next cycle; tightening broker stop")
                if pos.get("ticket") and exit_stop != pos["stop_loss"]:
                    if self.executor.modify_stop(sym, pos["ticket"], exit_stop):
                        pos["stop_loss"] = exit_stop
                return
            # not hit: ratchet the trail with THIS bar's extreme for FUTURE bars
            if d == 1:
                pos["peak"] = max(pos["peak"], bar.high)
                new_stop = max(new_stop, pos["peak"] - pos["atr"] * pos["trail"])
            else:
                pos["peak"] = min(pos["peak"], bar.low)
                new_stop = min(new_stop, pos["peak"] + pos["atr"] * pos["trail"])
            pos["last_bar_time"] = bar.time.isoformat()  # bar handled, no exit — commit it
        # no exit: push the trailed stop to the broker; only commit locally if it took
        # (else keep the old stop so the next cycle retries the modify)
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
        if self.executor is None and sd:  # paper: charge realistic round-trip cost so paper R matches backtest
            r -= transaction_cost_r(sym, pos["entry_price"], sd)
        pnl = self.state.balance * self.risk_pct * r
        if self.executor is None:  # paper: our sim balance tracks P&L
            self.state.balance += pnl
            self.state.day_pnl += pnl
            self.state.peak = max(self.state.peak, self.state.balance)
        # live: real account balance (synced in evaluate) is authoritative — don't double-count
        self.state.closed.append({"symbol": sym, "brick": name, "direction": pos["direction"],
                                  "exit_time": exit_time.isoformat(), "r": round(r, 2), "pnl": round(pnl, 2)})
        # persist the bot's OWN trade to the DB (best-effort; a DB hiccup must never
        # break the trading cycle). Only the bot's magic-770001 positions reach here.
        # Skipped during a kill-switch flatten (D-M2): a multi-leg emergency close must
        # not stall the loop on per-leg DB inserts — the ledger is rebuilt from the broker.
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
        """Broker open positions, or None if the broker is UNREACHABLE. open_tickets()
        now raises MT5Down on a disconnect (a flat account returns {}); returning None
        here lets reconcile/adopt/flatten SKIP this cycle instead of treating a
        disconnect as 'flat book' and false-closing every leg (audit C1/C2)."""
        try:
            return self.executor.open_tickets()
        except Exception as exc:
            if not any("broker unreachable" in e for e in events):
                events.append(f"broker unreachable ({type(exc).__name__}) — skip reconcile/adopt/flatten")
            return None

    def _reconcile(self, events: list[str]) -> None:
        """Live: book any position the broker already closed (stop hit between cycles)
        at its REAL fill price from deal history. The exit can differ a lot from the
        stored stop on a gap / manual close / margin stop-out, so booking at the stop
        (the old behaviour) silently corrupts the trade ledger and hides gap risk.
        Falls back to the stored stop only if the broker history isn't available yet."""
        live = self._live_tickets(events)
        if live is None:  # broker unreachable — do NOT book every leg closed (false-flat)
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
        """SAFETY NET (audit C1): bring any broker position carrying our magic that is
        MISSING from state back under tracking. Covers a crash between the broker fill
        and _save in _open, or a wrong-ticket binding — otherwise that real position is
        untrailed, uncounted in open-risk/concurrency, and invisible to everything but
        the magic-based close_all. We file it under a synthetic name at its CURRENT
        broker stop (risk-counted, reconciled, flattenable by the kill-switch) and ALERT
        loudly. It is deliberately NOT auto-trailed — the original brick/ATR is unknown
        and guessing could loosen protection; a human should reconcile it."""
        live = self._live_tickets(events)
        if live is None:  # broker unreachable — can't enumerate; skip (retry next cycle)
            return
        known = {p.get("ticket") for b in self.state.positions.values() for p in b.values() if p.get("ticket")}
        for tk, bp in live.items():
            if tk in known:
                continue
            sym = self.executor.our_symbol(bp.symbol) or bp.symbol
            direction = "BUY" if bp.type == 0 else "SELL"
            entry, sl, lot = float(bp.price_open), float(bp.sl), float(bp.volume)
            has_sl = sl != 0.0
            # an orphan with NO broker stop has effectively unbounded loss — counting it
            # as $0 open risk would let the hard-cap keep opening on top of it (B-M3).
            # Charge a worst-case one per-trade slice until a human reconciles it.
            risk = (self.executor.risk_for(sym, entry, sl, lot, direction) if has_sl
                    else self.risk_pct * self.state.balance)
            self.state.positions.setdefault(sym, {})[f"adopted_{tk}"] = {
                "direction": direction, "entry_price": entry, "stop0": sl if has_sl else entry,
                "stop_loss": sl if has_sl else entry, "atr": 0.0, "trail": 0.0, "peak": entry,
                "last_bar_time": datetime.now(timezone.utc).isoformat(),
                "ticket": tk, "lot": lot, "risk": risk, "adopted": True,
            }
            events.append(f"⚠ ADOPTED ORPHAN {sym}/#{tk} {direction} {lot}lot @ {entry:.2f} sl {sl:.2f} "
                          f"risk ${risk:.0f}" + ("" if has_sl else " — NO BROKER SL!")
                          + " — was missing from state (crash/mis-bind); reconcile manually")

    def _open_risk_total(self) -> float:
        """Sum of $ open risk across all positions. Backfills a missing `risk` key
        (e.g. a position loaded from a pre-`risk` state file) by recomputing it from
        the stored entry/stop0/lot, so the HARD-CAP can never be silently under-counted."""
        total = 0.0
        for sym, bricks in self.state.positions.items():
            for pos in bricks.values():
                r = pos.get("risk")
                # recompute a MISSING or ZERO risk — a transient order_calc_profit failure
                # returns 0.0; the old guard (`r is None`) cached that 0.0 permanently,
                # under-counting open risk forever and silently bypassing the cap (A-H2).
                if (r is None or not r) and pos.get("lot") and self.executor is not None:
                    r = self.executor.risk_for(sym, pos["entry_price"], pos["stop0"], pos["lot"], pos["direction"])
                    if r and r > 0:
                        pos["risk"] = r            # cache only a VALID positive risk
                    else:                          # computation still failing — count a
                        r = self.risk_pct * self.state.balance  # worst-case, retry next cycle
                total += r or 0.0
        return total

    def _synth_signal(self, sym: str, name: str, m15, direction: str) -> dict | None:
        """A catch-up entry at the CURRENT price with a fresh 5xATR stop —
        joins an already-running trend mid-way with a well-defined risk."""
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
        """One-shot: enter every trend that is ALREADY running right now (the
        backtest holds it but we launched after it started). Seniors first so
        H1 can confirm them; then the normal loop manages everything forward."""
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
        # REAL orders: key the lock on the LIVE IDENTITY (the magic), NOT the state-path
        # stem — two real traders launched with different --state-path share magic 770001
        # and would BOTH place orders at 2x risk (audit M1). A fixed name makes them contend.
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
                                 record_trades_db=(args.execution == "mt5"))  # only REAL live records to DB

    def _cycle() -> None:
        st = trader.evaluate()
        Path(args.status_path).parent.mkdir(parents=True, exist_ok=True)
        Path(args.status_path).write_text(json.dumps(st, indent=2, default=str), encoding="utf-8")
        print(f"portfolio open={st['open_positions']} closed={st['closed_count']} "
              f"balance=${st['balance']:,.0f} DD={st['drawdown_pct']}% halted={st['halted']} events={st['events']}", flush=True)

    if args.interval_seconds <= 0:
        _cycle()
        return

    if executor is None:  # paper: simple full-cycle loop, no between-cycle guard
        while True:
            try:
                _cycle()
            except Exception as exc:  # one bad cycle must not kill the trader
                print(f"portfolio cycle error={type(exc).__name__}: {exc}", flush=True)
            time.sleep(args.interval_seconds)

    # live: run the full evaluation every interval, but a lightweight equity-only
    # kill-switch check every GUARD_SECONDS so a fast correlated move can't blow
    # past the 5% daily limit in the gap between full cycles.
    guard_seconds = 30
    last_full = 0.0
    while True:
        try:
            now = time.monotonic()
            if now - last_full >= args.interval_seconds:
                _cycle()
                last_full = now
            else:
                st = trader.equity_guard_check()  # heartbeat every tick + acts on breach
                Path(args.status_path).write_text(json.dumps(st, indent=2, default=str), encoding="utf-8")
                if st["events"]:
                    print(f"[equity-guard] {st['events']}", flush=True)
        except Exception as exc:  # one bad tick must not kill the live trader
            print(f"portfolio cycle error={type(exc).__name__}: {exc}", flush=True)
        time.sleep(guard_seconds)


if __name__ == "__main__":  # pragma: no cover
    main()
