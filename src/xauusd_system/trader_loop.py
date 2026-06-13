from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _mkstemp_sibling(target: Path) -> tuple[int, str]:
    """Create a temp file in the same directory as ``target`` (for atomic rename)."""
    return tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )

from xauusd_system.config import AppConfig, load_runtime_app_config
from xauusd_system.ai.context import build_ai_memory_context
from xauusd_system.core.engine import TradingEngine
from xauusd_system.data.live_source import LiveDataSource
from xauusd_system.env import load_env_file
from xauusd_system.journal import TradeJournal
from xauusd_system.models import AccountState, ExecutionResult, TradingHorizon
from xauusd_system.mt5_account import MT5AccountReader
from xauusd_system.mt5_connector import MT5Connector
from xauusd_system.outcome_tracker import OutcomeTracker
from xauusd_system.position_manager import PositionManager
from xauusd_system.runtime_alerts import append_runtime_alert
from xauusd_system.data.market_hours import is_forex_open


PROMOTION_AUDIT_VERSION = "runtime-promotion-audit.v1"


@dataclass(frozen=True)
class TraderLoopConfig:
    symbol: str = "GOLD"
    horizon: TradingHorizon = TradingHorizon.LONG
    interval_seconds: int = 300
    demo_live: bool = False  # Compatibility name: this now means guarded live MT5 execution.
    enable_ai: bool = False
    manage_positions: bool = True
    track_outcomes: bool = True
    live_order_cooldown_seconds: int = 300
    live_order_reentry_points: float = 100.0
    breakeven_at_r: float = 0.50
    breakeven_buffer_r: float = 0.03
    lock_at_r: float = 1.00
    lock_profit_r: float = 0.25
    trail_start_r: float = 1.20
    trail_distance_r: float = 0.50
    partial_close_at_r: float = 0.50
    partial_close_fraction: float = 0.50
    basket_breakeven_at_r: float = 0.20
    basket_lock_at_r: float = 0.50
    basket_lock_profit_r: float = 0.05
    live_min_signal_score: float = 90.0
    min_live_quality_sample: int = 30
    min_live_quality_winrate_pct: float = 45.0
    min_live_quality_avg_pnl: float = 0.0
    monitor_status_path: str = "data/runtime/data_monitor_status.json"
    monitor_stale_seconds: int = 180
    # Live quality guard: only block on orphans opened within this many hours.
    # Historical orphans (from previous runs / cleanup events) don't permanently block live.
    live_orphan_window_hours: int = 24
    # Quality gate window: only count closed positions from last N hours for winrate/avg_pnl.
    # Historical bad track record from old strategy versions doesn't permanently block new
    # version's live execution. Set 0 to use full history (legacy behavior).
    live_quality_window_hours: int = 48
    # CRITICAL monitor jobs: a failure here blocks live entries (data integrity / price source / DB).
    # All other jobs (fundamentals, political_news, political) are advisory and degrade gracefully —
    # a failure adds a warning to controls but does NOT block live.
    critical_monitor_jobs: frozenset[str] = field(
        default_factory=lambda: frozenset({"prices", "calendar", "db_import"})
    )
    order_lock_path: str = "data/runtime/order_send.lock"
    order_lock_stale_seconds: int = 30
    approved_live_horizons: set[TradingHorizon] = field(default_factory=lambda: {TradingHorizon.LONG, TradingHorizon.SHORT})
    # Heartbeat status file path. Supervisor reads `updated_at` and kills
    # the process if it goes stale — protecting against MT5 deadlocks /
    # network waits where the process stays alive but stops trading. An
    # empty string disables heartbeat writes (for one-shot tests).
    status_path: str = ""
    # AI provider degradation alerting (P3 #16). Rolling 1-hour window of
    # AI agent provider tags. Once failure_pct exceeds the threshold and
    # we have at least min_samples observations, fire a runtime_alert.
    ai_failure_rate_alert_pct: float = 30.0
    ai_failure_rate_min_samples: int = 10
    # "Alive but not trading" detection (Claude audit 1.1). The supervisor
    # watchdog only catches a STALE heartbeat — a process that keeps writing
    # status but raises every iteration (e.g. MT5 'Authorization failed')
    # stays PID-alive and heartbeat-fresh while never recording a decision.
    # After this many consecutive failed run_once iterations *while the forex
    # market is open*, fire a critical runtime alert. Weekend / market-closed
    # failures are expected and never alert. 0 disables the check.
    not_trading_alert_threshold: int = 3
    # Directional lock (Claude audit 1.2). trader_long and trader_short are
    # separate processes; in the same tick both can pass their gates and fire
    # opposite-direction orders, leaving the account simultaneously long AND
    # short — a hedge consuming 2x the risk budget the risk engine sized for
    # one side. Holding the serialized order-send lock, the loop re-reads live
    # bot positions and refuses to open a side opposite to one already open.
    # Set False to allow hedging.
    enable_directional_lock: bool = True


class AutonomousTraderLoop:
    def __init__(
        self,
        app_config: AppConfig | None = None,
        loop_config: TraderLoopConfig | None = None,
    ) -> None:
        self.app_config = app_config or AppConfig()
        self.loop_config = loop_config or TraderLoopConfig()
        self.engine = TradingEngine(self.app_config)
        self.live_source = LiveDataSource(self.app_config)
        self.journal = TradeJournal()
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._run_count = 0
        self._last_heartbeat: dict[str, Any] = {}
        self._last_autotrading_alert_at: datetime | None = None
        # State edge-detection: only alert on transitions (allowed -> blocked
        # and blocked -> allowed) plus a periodic re-alert every hour while
        # the block persists. Avoids spamming runtime_alerts every 60-180s.
        self._last_known_trade_allowed: bool | None = None
        self._last_bot_orphan_alert_at: datetime | None = None
        self._last_bot_orphan_count: int = 0
        # AI provider failure tracking: rolling 1-hour window of (timestamp,
        # was_failure) tuples. Failure = provider in {"error", "mock"}
        # (excluding "disabled" which means the agent intentionally wasn't
        # called). Used by _monitor_ai_provider_health to detect sustained
        # OpenAI degradation before the operator notices via journal greps.
        self._ai_provider_window: list[tuple[datetime, bool]] = []
        self._last_ai_degraded_alert_at: datetime | None = None
        self._ai_degraded_active: bool = False
        # First-time-seen mock fallback: even a single AI agent silently
        # downgrading to MockLLMProvider (provider="mock") deserves an
        # immediate alert — the rolling 30% threshold doesn't fire on a
        # clean startup-time fallback that stays at a steady mock state.
        self._mock_provider_alerted: bool = False
        self._account_read_failure_active: bool = False
        self._account_read_failure_count: int = 0
        self._account_read_failure_alert_at: datetime | None = None
        # Per-job stale tracking. Key = job name, value = (last_alert_at,
        # was_stale). Used by _check_per_job_staleness to fire one alert
        # per transition + hourly re-alert while a job stays stale.
        self._monitor_job_state: dict[str, tuple[datetime | None, bool]] = {}
        # "Alive but not trading" tracking (audit 1.1). Counts consecutive
        # run_once iterations that raised before recording a decision; reset
        # on the first success. Latch makes the alert fire once per transition
        # plus hourly while the failure persists.
        self._consecutive_failed_runs: int = 0
        self._last_not_trading_alert_at: datetime | None = None

    def run_once(self) -> ExecutionResult:
        try:
            result = self._run_once_impl()
        except Exception as exc:
            self._consecutive_failed_runs += 1
            self._write_heartbeat(last_error=f"{type(exc).__name__}: {exc}")
            self._alert_if_not_trading(last_error=f"{type(exc).__name__}: {exc}")
            raise
        # A clean iteration recorded a decision — clear the not-trading latch.
        self._consecutive_failed_runs = 0
        self._last_not_trading_alert_at = None
        return result

    def _alert_if_not_trading(self, *, last_error: str) -> None:
        """Fire a critical alert when the loop is alive but never trades.

        Distinct from the supervisor's stale-heartbeat watchdog: this catches
        a process that keeps writing fresh heartbeats yet raises every
        iteration (the MT5 'Authorization failed' case) so it records no
        decisions. Suppressed when the forex market is closed — weekend
        failures are expected, not an incident. Edge-triggered with hourly
        re-alert to avoid spamming runtime_alerts every interval.
        """
        threshold = int(getattr(self.loop_config, "not_trading_alert_threshold", 0) or 0)
        if threshold <= 0 or self._consecutive_failed_runs < threshold:
            return
        now = datetime.now(timezone.utc)
        if not is_forex_open(now):
            return
        transitioned = self._last_not_trading_alert_at is None
        hourly_due = (
            self._last_not_trading_alert_at is not None
            and (now - self._last_not_trading_alert_at).total_seconds() >= 3600
        )
        if not (transitioned or hourly_due):
            return
        append_runtime_alert(
            "trader_not_trading",
            (
                f"trader_loop alive but not trading: {self._consecutive_failed_runs} "
                f"consecutive failed iterations while market open "
                f"(horizon={self.loop_config.horizon.value})"
            ),
            severity="critical",
            consecutive_failed_runs=self._consecutive_failed_runs,
            horizon=self.loop_config.horizon.value,
            symbol=self.loop_config.symbol,
            last_error=last_error,
        )
        print(
            f"trader_loop=not_trading consecutive={self._consecutive_failed_runs} "
            f"horizon={self.loop_config.horizon.value} last_error={last_error}",
            flush=True,
        )
        self._last_not_trading_alert_at = now

    def _run_once_impl(self) -> ExecutionResult:
        self.app_config = load_runtime_app_config(self.app_config)
        self.engine.config = self.app_config
        if self.loop_config.manage_positions:
            self._manage_existing_positions()
        if self.loop_config.track_outcomes and self.loop_config.horizon == TradingHorizon.LONG:
            try:
                outcomes = OutcomeTracker(self.journal, self.live_source).evaluate(symbol=self.loop_config.symbol)
            except Exception as exc:
                print(f"outcome_tracker error={type(exc).__name__}: {exc}", flush=True)
            else:
                if outcomes:
                    print(f"outcome_tracker recorded={outcomes}", flush=True)
        snapshot = self.live_source.snapshot(symbol=self.loop_config.symbol)
        account = self._account_state()
        self._monitor_terminal_trade_allowed(account)
        self._monitor_bot_positions_unprotected(account)
        ai_context = (
            build_ai_memory_context(
                snapshot=snapshot,
                account=account,
                horizon=self.loop_config.horizon,
                journal=self.journal,
            )
            if self.loop_config.enable_ai
            else ""
        )
        result = self.engine.evaluate_once(
            snapshot,
            account,
            enable_ai=self.loop_config.enable_ai,
            ai_context=ai_context,
            trading_horizon=self.loop_config.horizon,
        )
        result = self._with_promotion_audit(result)
        self._monitor_ai_provider_health(result)
        execution = result.execution
        if self.loop_config.demo_live and result.trade_request is not None:
            current_price = snapshot.tick.ask if result.signal.action.value == "BUY" else snapshot.tick.bid
            execution = (
                self._live_safety_guard(result, account)
                or self._live_guard(result.signal.action.value, current_price)
                or self._send_demo_order(result.trade_request)
            )
            result = _replace_execution(result, execution)
        decision_id = self.journal.record_decision(
            snapshot,
            result,
            source="autonomous-trader-loop",
            app_config=self.app_config,
        )
        print(
            f"decision_id={decision_id} symbol={snapshot.symbol} horizon={self.loop_config.horizon.value} "
            f"action={result.signal.action.value} score={result.signal.score} risk_allowed={result.risk.allowed} "
            f"reason={result.risk.reason} execution={execution.accepted} message={execution.message}",
            flush=True,
        )
        self._write_heartbeat(
            last_decision_id=decision_id,
            last_action=result.signal.action.value,
            last_signal_score=float(result.signal.score or 0.0),
            last_risk_allowed=bool(result.risk.allowed),
            last_execution_accepted=bool(execution.accepted),
        )
        return execution

    def _write_heartbeat(
        self,
        *,
        last_decision_id: int | None = None,
        last_action: str | None = None,
        last_signal_score: float | None = None,
        last_risk_allowed: bool | None = None,
        last_execution_accepted: bool | None = None,
        last_error: str | None = None,
    ) -> None:
        """Write a heartbeat status file the supervisor watchdog reads.

        Without this, a process stuck in MT5 / network would stay PID-alive
        but stop trading, and supervisor.check_once would never restart it.
        Heartbeats fire on both success and failure paths so a crash-looping
        run_once stays detectable via its `last_error` field.

        Atomic via tempfile + os.replace — concurrent reads from supervisor
        never observe a half-written file.
        """
        status_path = (self.loop_config.status_path or "").strip()
        if not status_path:
            return
        self._run_count += 1
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "started_at": self._started_at,
            "pid": os.getpid(),
            "symbol": self.loop_config.symbol,
            "horizon": self.loop_config.horizon.value,
            "interval_seconds": self.loop_config.interval_seconds,
            "demo_live": self.loop_config.demo_live,
            "run_count": self._run_count,
            "last_decision_id": last_decision_id,
            "last_action": last_action,
            "last_signal_score": last_signal_score,
            "last_risk_allowed": last_risk_allowed,
            "last_execution_accepted": last_execution_accepted,
            "last_error": last_error,
        }
        path = Path(status_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        serialized = json.dumps(payload, indent=2, default=str)
        try:
            fd, tmp_name = _mkstemp_sibling(path)
        except OSError as exc:
            print(f"trader_loop heartbeat write failed: {exc}", flush=True)
            return
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except OSError as exc:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            print(f"trader_loop heartbeat write failed: {exc}", flush=True)
            return
        self._last_heartbeat = payload

    def _manage_existing_positions(self) -> None:
        try:
            with PositionManager(
                self.loop_config.symbol,
                require_demo_account=False,
            ) as manager:
                protect_results = manager.protect_missing_sl_tp(execute=self.loop_config.demo_live)
                # Existing trades are not closed by portfolio risk or profit state here.
                # Their exit remains broker-side SL/TP; management may only improve SL/TP.
                # Audit-2 C-A: removed hidden `min(..., 0.50)` clamp that was
                # silently overriding the operator's `--partial-close-at-r`
                # flag. With the clamp in place, every winner had 50% of its
                # lot closed at +0.5R, so no single trade could realize > ~1R
                # (observed: 0/18 winners reached 1.2R, max realized R=0.95).
                # Now the operator's value is honored as-is — set the flag
                # explicitly in start_supervisor.ps1 / supervisor CLI.
                effective_partial_close_at_r = self.loop_config.partial_close_at_r
                management_results = manager.manage_by_r_multiple(
                    breakeven_at_r=self.loop_config.breakeven_at_r,
                    breakeven_buffer_r=self.loop_config.breakeven_buffer_r,
                    lock_at_r=self.loop_config.lock_at_r,
                    lock_profit_r=self.loop_config.lock_profit_r,
                    trail_start_r=self.loop_config.trail_start_r,
                    trail_distance_r=self.loop_config.trail_distance_r,
                    partial_close_at_r=effective_partial_close_at_r,
                    partial_close_fraction=self.loop_config.partial_close_fraction,
                    basket_breakeven_at_r=self.loop_config.basket_breakeven_at_r,
                    basket_lock_at_r=self.loop_config.basket_lock_at_r,
                    basket_lock_profit_r=self.loop_config.basket_lock_profit_r,
                    execute=self.loop_config.demo_live,
                )
        except Exception as exc:
            print(f"position_manager error={type(exc).__name__}: {exc}", flush=True)
            return
        for result in [*protect_results, *management_results]:
            print(
                f"position_manager action={result.action} ticket={result.ticket} "
                f"executed={result.executed} accepted={result.accepted} message={result.message}",
                flush=True,
            )
            if result.executed:
                self.journal.record_execution_event(
                    source="position-manager",
                    symbol=result.symbol or self.loop_config.symbol,
                    action=result.action,
                    lot_size=result.lot_size,
                    execution_accepted=result.accepted,
                    execution_order_id=result.order_id,
                    execution_message=f"ticket={result.ticket} {result.message}",
                    requested_price=result.requested_price,
                    filled_price=result.filled_price,
                    slippage=result.slippage,
                    latency_ms=result.latency_ms,
                    spread_at_send=result.spread_at_send,
                    order_send_retcode=result.order_send_retcode,
                    order_send_comment=result.order_send_comment,
                )

    def run_forever(self) -> None:
        print(
            f"trader_loop=started symbol={self.loop_config.symbol} horizon={self.loop_config.horizon.value} "
            f"interval_seconds={self.loop_config.interval_seconds} live_execution={self.loop_config.demo_live}",
            flush=True,
        )
        while True:
            try:
                self.run_once()
            except Exception as exc:
                print(f"trader_loop error={type(exc).__name__}: {exc}", flush=True)
            time.sleep(self.loop_config.interval_seconds)

    def _account_state(self) -> AccountState:
        try:
            with MT5AccountReader(self.loop_config.symbol, contract_size=self.app_config.symbol.contract_size) as reader:
                state = reader.account_state()
        except Exception as exc:
            print(f"account_state error={type(exc).__name__}: {exc}", flush=True)
            # A failed MT5 read silently masked AutoTrading-off and bot-orphan
            # detection because the fallback AccountState returned safe defaults
            # (terminal_trade_allowed=True, bot_positions_unprotected=0). Alert
            # once on transition so the operator notices the MT5 connection
            # is gone before they discover it through a missed-trade post-mortem.
            self._handle_account_read_failure(exc)
            return AccountState(
                balance=self.app_config.default_account_balance,
                equity=self.app_config.default_account_balance,
                is_demo=False,
            )
        # Reset the failure-alert latch on first success after a failure.
        if self._account_read_failure_active:
            append_runtime_alert(
                "mt5_account_read_recovered",
                "MT5 account_state read succeeded again after prior failures.",
                severity="info",
                horizon=self.loop_config.horizon.value,
                symbol=self.loop_config.symbol,
            )
            self._account_read_failure_active = False
            self._account_read_failure_count = 0
        return state

    def _handle_account_read_failure(self, exc: Exception) -> None:
        self._account_read_failure_count = (
            getattr(self, "_account_read_failure_count", 0) + 1
        )
        active = getattr(self, "_account_read_failure_active", False)
        last_alert_at = getattr(self, "_account_read_failure_alert_at", None)
        now = datetime.now(timezone.utc)
        stale_since_last_alert = (
            last_alert_at is None
            or (now - last_alert_at).total_seconds() >= 3600
        )
        if not active or stale_since_last_alert:
            append_runtime_alert(
                "mt5_account_read_failed",
                (
                    f"MT5 account_state read failed ({type(exc).__name__}: {exc}). "
                    "The fallback AccountState hides AutoTrading and bot-orphan "
                    "signals — verify MT5 is connected and the terminal is "
                    "responsive."
                ),
                severity="warning",
                horizon=self.loop_config.horizon.value,
                symbol=self.loop_config.symbol,
                error_type=type(exc).__name__,
                consecutive_failures=self._account_read_failure_count,
            )
            print(
                f"trader_loop=mt5_account_read_failed horizon={self.loop_config.horizon.value} "
                f"error={type(exc).__name__} consecutive={self._account_read_failure_count}",
                flush=True,
            )
            self._account_read_failure_alert_at = now
        self._account_read_failure_active = True

    def _monitor_terminal_trade_allowed(self, account: AccountState) -> None:
        """Alert when the operator toggles the MT5 AutoTrading button off.

        Without this surveillance the bot would only discover the off-state
        when an order_send is rejected with "AutoTrading disabled by client"
        — and only then if it actually tried to send. Long quiet periods
        between signals would let an unintentional off-state persist for
        hours. Edge-detect transitions and re-alert hourly while blocked
        so the operator sees both the moment it happens and a periodic
        reminder, without spamming every 60-180s tick.
        """
        allowed = bool(getattr(account, "terminal_trade_allowed", True))
        now = datetime.now(timezone.utc)
        previous = self._last_known_trade_allowed
        self._last_known_trade_allowed = allowed
        if not allowed:
            transitioned = previous is None or previous is True
            stale_since_last_alert = (
                self._last_autotrading_alert_at is None
                or (now - self._last_autotrading_alert_at).total_seconds() >= 3600
            )
            if transitioned or stale_since_last_alert:
                append_runtime_alert(
                    "autotrading_disabled",
                    (
                        "MT5 client-side AutoTrading is disabled — every "
                        "order_send and position modify will be rejected. "
                        "Enable the AutoTrading button in the terminal."
                    ),
                    severity="warning",
                    horizon=self.loop_config.horizon.value,
                    symbol=self.loop_config.symbol,
                )
                print(
                    f"trader_loop=autotrading_disabled horizon={self.loop_config.horizon.value} "
                    "symbol={} previous_state={}".format(
                        self.loop_config.symbol,
                        "True" if previous is True else "unknown",
                    ),
                    flush=True,
                )
                self._last_autotrading_alert_at = now
        else:
            if previous is False:
                append_runtime_alert(
                    "autotrading_restored",
                    "MT5 client-side AutoTrading restored.",
                    severity="info",
                    horizon=self.loop_config.horizon.value,
                    symbol=self.loop_config.symbol,
                )
                print(
                    f"trader_loop=autotrading_restored horizon={self.loop_config.horizon.value}",
                    flush=True,
                )
                self._last_autotrading_alert_at = None

    def _monitor_ai_provider_health(self, result: Any) -> None:
        """Surface sustained AI degradation as a runtime alert.

        AIJsonAgent silently downgrades to provider="error" (API exception)
        or provider="mock" (no OPENAI_API_KEY / SDK import failure) and the
        aggregator zeroes their weight. From the live signal's perspective
        that's a quiet capacity loss — the bot keeps trading, but with the
        ensemble's three AI agents effectively removed. Without an alert
        the operator only discovers it by reading individual journal
        payloads.

        We keep a rolling 1-hour ring of (timestamp, was_failure) samples,
        one per AI agent per evaluate_once call. When failure_rate exceeds
        ``ai_failure_rate_alert_pct`` (default 30%) and there are at least
        ``ai_failure_rate_min_samples`` observations, emit
        'ai_provider_degraded'. Restoration fires when the rate drops back
        below half the threshold.
        """
        if not self.loop_config.enable_ai:
            return
        threshold_pct = float(
            getattr(self.loop_config, "ai_failure_rate_alert_pct", 30.0)
        )
        min_samples = int(
            getattr(self.loop_config, "ai_failure_rate_min_samples", 10)
        )
        signal = getattr(result, "signal", None)
        agents = getattr(signal, "agent_decisions", None) if signal is not None else None
        if not agents:
            return
        now = datetime.now(timezone.utc)
        # Drop samples older than 1 hour.
        cutoff = now - timedelta(hours=1)
        self._ai_provider_window = [
            (ts, was_failure) for ts, was_failure in self._ai_provider_window if ts >= cutoff
        ]
        mock_seen_this_tick: list[str] = []
        for decision in agents:
            agent_name = getattr(decision, "agent", "") or ""
            if not agent_name.startswith("ai_"):
                continue
            metadata = getattr(decision, "metadata", None) or {}
            provider = metadata.get("provider")
            if provider == "disabled":
                continue
            self._ai_provider_window.append((now, provider != "openai"))
            if provider == "mock":
                mock_seen_this_tick.append(agent_name)
        # Mock fallback is silent unless we alert on the first observation.
        # A clean startup where OPENAI_API_KEY is invalid downgrades every
        # AI agent to mock from tick 1 — the rolling 30% rate triggers
        # eventually, but the operator deserves to know within seconds.
        if mock_seen_this_tick and not self._mock_provider_alerted:
            append_runtime_alert(
                "ai_provider_mock_fallback",
                (
                    "AI agents have silently fallen back to MockLLMProvider — "
                    "verify OPENAI_API_KEY is set, the model name "
                    f"({metadata.get('model') or 'unknown'}) is valid for the "
                    "responses API, and the openai SDK is importable. Affected "
                    f"agents: {', '.join(sorted(set(mock_seen_this_tick)))}."
                ),
                severity="warning",
                horizon=self.loop_config.horizon.value,
                agents=sorted(set(mock_seen_this_tick)),
            )
            print(
                f"trader_loop=ai_provider_mock_fallback horizon={self.loop_config.horizon.value} "
                f"agents={sorted(set(mock_seen_this_tick))}",
                flush=True,
            )
            self._mock_provider_alerted = True
        total = len(self._ai_provider_window)
        if total < min_samples:
            return
        failures = sum(1 for _, was_failure in self._ai_provider_window if was_failure)
        failure_pct = 100.0 * failures / total
        if failure_pct >= threshold_pct:
            stale_since_last_alert = (
                self._last_ai_degraded_alert_at is None
                or (now - self._last_ai_degraded_alert_at).total_seconds() >= 3600
            )
            transitioned = not self._ai_degraded_active
            if transitioned or stale_since_last_alert:
                append_runtime_alert(
                    "ai_provider_degraded",
                    (
                        f"AI provider failure rate {failure_pct:.1f}% over "
                        f"last {total} samples (threshold {threshold_pct:.1f}%). "
                        "AI agents contribute zero weight to the signal until "
                        "they recover — verify OPENAI_API_KEY, model name, "
                        "and rate-limit headroom."
                    ),
                    severity="warning",
                    horizon=self.loop_config.horizon.value,
                    failure_pct=round(failure_pct, 1),
                    samples=total,
                    failures=failures,
                )
                print(
                    f"trader_loop=ai_provider_degraded horizon={self.loop_config.horizon.value} "
                    f"failure_pct={failure_pct:.1f}% samples={total}",
                    flush=True,
                )
                self._last_ai_degraded_alert_at = now
            self._ai_degraded_active = True
        elif self._ai_degraded_active and failure_pct < threshold_pct / 2:
            append_runtime_alert(
                "ai_provider_recovered",
                (
                    f"AI provider failure rate fell to {failure_pct:.1f}% "
                    f"over last {total} samples — back below "
                    f"{threshold_pct / 2:.1f}% recovery threshold."
                ),
                severity="info",
                horizon=self.loop_config.horizon.value,
                failure_pct=round(failure_pct, 1),
                samples=total,
            )
            self._ai_degraded_active = False
            self._last_ai_degraded_alert_at = None

    def _monitor_bot_positions_unprotected(self, account: AccountState) -> None:
        """Alert when a bot-owned position is missing its SL.

        ``_is_bot_managed_position`` excludes positions with sl <= 0 from
        the standard risk-state view (operator design: unprotected positions
        are treated as manual and the bot does not touch them). That rule
        produces a dead-zone for bot-opened positions whose SL was later
        removed manually or by an MT5 modify failure: the risk engine no
        longer counts them, position_guard no longer closes them on
        breach, and the basket guard does not protect them. Surfacing the
        count edge-triggers an alert so the operator restores the SL or
        closes the position before it bleeds.
        """
        count = int(getattr(account, "bot_positions_unprotected", 0) or 0)
        previous = self._last_bot_orphan_count
        self._last_bot_orphan_count = count
        if count <= 0:
            if previous > 0:
                append_runtime_alert(
                    "bot_position_protection_restored",
                    f"All {previous} previously-unprotected bot positions now have an SL again.",
                    severity="info",
                    horizon=self.loop_config.horizon.value,
                    symbol=self.loop_config.symbol,
                )
                self._last_bot_orphan_alert_at = None
            return
        now = datetime.now(timezone.utc)
        transitioned = previous == 0 or count != previous
        stale_since_last_alert = (
            self._last_bot_orphan_alert_at is None
            or (now - self._last_bot_orphan_alert_at).total_seconds() >= 3600
        )
        if not (transitioned or stale_since_last_alert):
            return
        append_runtime_alert(
            "bot_position_unprotected",
            (
                f"{count} bot-owned position(s) have no SL — they are invisible "
                "to the risk engine and emergency-close logic. Restore the SL "
                "in MT5 or close the position manually."
            ),
            severity="warning",
            horizon=self.loop_config.horizon.value,
            symbol=self.loop_config.symbol,
            count=count,
        )
        print(
            f"trader_loop=bot_position_unprotected horizon={self.loop_config.horizon.value} "
            f"count={count}",
            flush=True,
        )
        self._last_bot_orphan_alert_at = now

    def _live_guard(self, action: str, current_price: float | None = None) -> ExecutionResult | None:
        if self.loop_config.live_order_cooldown_seconds <= 0:
            return None
        now = datetime.now(timezone.utc)
        journal_instance_id = getattr(self.journal, "instance_id", None)
        if journal_instance_id:
            decisions = self.journal.latest(limit=200, instance_id=journal_instance_id)
        else:
            decisions = self.journal.latest(limit=200)
        for index, decision in enumerate(decisions):
            if decision.get("symbol") != self.loop_config.symbol:
                continue
            if decision.get("action") != action:
                continue
            order_id = str(decision.get("execution_order_id") or "")
            if not decision.get("execution_accepted") or not order_id or order_id.startswith("MOCK-"):
                continue
            newer_decisions = [
                item
                for item in decisions[:index]
                if item.get("symbol") == self.loop_config.symbol
            ]
            same_zone = newer_decisions and all(item.get("action") == action for item in newer_decisions)
            created_at = datetime.fromisoformat(str(decision["created_at"]).replace("Z", "+00:00"))
            age_seconds = (now - created_at).total_seconds()
            if age_seconds < self.loop_config.live_order_cooldown_seconds:
                remaining = int(self.loop_config.live_order_cooldown_seconds - age_seconds)
                return ExecutionResult(False, None, f"live order cooldown active for {action}: wait {remaining}s")
            if same_zone and not self._reentry_price_moved(decision, current_price):
                return ExecutionResult(False, None, f"signal zone already traded for {action}")
            return None
        return None

    def _live_safety_guard(self, result, account: AccountState) -> ExecutionResult | None:
        hard_cap = self._hard_risk_cap_guard(account)
        if hard_cap is not None:
            return hard_cap
        stale = self._monitor_fresh_guard()
        if stale is not None:
            return stale
        score = abs(float(result.signal.score or 0.0))
        # Runtime risk config is the source of truth; CLI default acts as a
        # cold-start floor for tests / one-shot runs without a runtime file.
        runtime_min = float(getattr(self.app_config.risk, "live_min_signal_score", 0.0) or 0.0)
        live_min = runtime_min if runtime_min > 0 else float(self.loop_config.live_min_signal_score)
        if score < live_min:
            return self._blocked_live_order(
                "live_min_score",
                (
                    "live safety guard: score below live minimum "
                    f"score={score:.2f} min={live_min:.2f}"
                ),
                score=score,
            )
        quality = self._live_quality_guard()
        if quality is not None:
            return quality
        promo = self._profit_lab_promotion_guard()
        if promo is not None:
            return promo
        return None

    def _profit_lab_promotion_guard(self) -> ExecutionResult | None:
        """Reject live entries if Profit Lab has no promoted candidates.

        Codex audit P0: until a mined setup survives rolling validation
        with target winrate after costs, the live aggregator is trading
        on unproven edge. Gate is off by default (require_profit_lab_promotion
        = False) so legacy behavior is preserved; set True in the dashboard
        to enforce.
        """
        if not getattr(self.app_config.risk, "require_profit_lab_promotion", False):
            return None
        artifact_path = Path("artifacts/profit_lab.json")
        if not artifact_path.exists():
            return self._blocked_live_order(
                "profit_lab_missing",
                "profit lab veto: artifacts/profit_lab.json missing — run /research/profit-lab",
            )
        try:
            payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return self._blocked_live_order(
                "profit_lab_unreadable",
                f"profit lab veto: artifact unreadable ({type(exc).__name__})",
            )
        max_age = int(getattr(self.app_config.risk, "profit_lab_max_age_hours", 0) or 0)
        if max_age > 0:
            generated_at = payload.get("generated_at")
            if isinstance(generated_at, str):
                try:
                    ts = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
                except ValueError:
                    ts = None
                if ts is not None:
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    age_hours = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
                    if age_hours > max_age:
                        return self._blocked_live_order(
                            "profit_lab_stale",
                            (
                                f"profit lab veto: report stale "
                                f"age={age_hours:.1f}h > max={max_age}h"
                            ),
                        )
        promote_count = int(payload.get("promote_count", 0) or 0)
        if promote_count <= 0:
            return self._blocked_live_order(
                "profit_lab_no_promotion",
                (
                    "profit lab veto: 0 promoted candidates "
                    f"(global={payload.get('global_candidate_count', 0)}, "
                    f"tested={payload.get('tested_candidate_count', 0)})"
                ),
            )
        return None

    def _with_promotion_audit(self, result):
        signal = result.signal
        forecast = dict(signal.forecast)
        forecast["promotion_audit"] = self._promotion_audit(result)
        return replace(result, signal=replace(signal, forecast=forecast))

    def _promotion_audit(self, result) -> dict[str, Any]:
        forecast = result.signal.forecast if isinstance(result.signal.forecast, dict) else {}
        setup_identity = forecast.get("setup_identity") if isinstance(forecast.get("setup_identity"), dict) else {}
        setup_id = str(setup_identity.get("setup_id") or "")
        artifact_path = Path("artifacts/promotion_gate.json")
        payload, artifact = _read_json_artifact(artifact_path)
        audit: dict[str, Any] = {
            "contract_version": PROMOTION_AUDIT_VERSION,
            "enforced": bool(getattr(self.app_config.risk, "require_profit_lab_promotion", False)),
            "setup_id": setup_id,
            "setup_key": setup_identity.get("setup_key", {}),
            "action": result.signal.action.value,
            "score": result.signal.score,
            "artifact": artifact,
            "status": "artifact_unavailable",
            "promotion_allowed_live": False,
            "rationale": "",
            "blockers": [],
            "warnings": [],
        }
        if payload is None:
            audit["status"] = str(artifact.get("status") or "artifact_unavailable")
            audit["rationale"] = str(artifact.get("message") or "")
            return audit
        audit["summary"] = payload.get("summary", {}) if isinstance(payload.get("summary"), dict) else {}
        if not setup_id:
            audit["status"] = "setup_identity_missing"
            audit["rationale"] = "signal has no setup_identity.setup_id"
            return audit
        setup = _find_promotion_setup(payload, setup_id)
        if setup is None:
            audit["status"] = "setup_not_found"
            audit["rationale"] = "current setup_id not present in promotion gate artifact"
            return audit
        audit.update(
            {
                "status": str(setup.get("status") or "unknown"),
                "promotion_allowed_live": bool(setup.get("promotion_allowed_live")),
                "risk_tier": setup.get("risk_tier"),
                "rationale": str(setup.get("rationale") or ""),
                "blockers": _string_list(setup.get("blockers")),
                "warnings": _string_list(setup.get("warnings")),
                "strategy_lab_verdict": setup.get("strategy_lab_verdict"),
                "strategy_lab_rationale": setup.get("strategy_lab_rationale"),
            }
        )
        return audit

    def _hard_risk_cap_guard(self, account: AccountState) -> ExecutionResult | None:
        risk = self.app_config.risk
        # Hard live caps act as last-resort runaway-config protection.
        # Percentage-based caps (risk_per_trade_pct, max_*_loss_pct) protect ANY balance
        # because they scale automatically with equity. Absolute lot caps need balance-aware
        # thresholds; the dashboard / runtime config is authoritative for normal operation.
        # Lot caps raised to support $200k+ demo accounts (berserk preset). For smaller
        # accounts the slot-budget logic naturally limits actual lot size.
        checks = [
            ("risk_per_trade_pct", risk.risk_per_trade_pct, 3.0),
            ("max_total_open_risk_pct", risk.max_total_open_risk_pct, 10.0),
            ("max_daily_loss_pct", risk.max_daily_loss_pct, 10.0),
            ("max_floating_loss_pct", risk.max_floating_loss_pct, 10.0),
            ("max_lot_size", risk.max_lot_size, 1.0),
            ("max_total_open_lot_size", risk.max_total_open_lot_size, 3.0),
        ]
        for name, value, limit in checks:
            if float(value) > float(limit):
                return self._blocked_live_order(
                    "hard_risk_cap",
                    f"live safety guard: {name}={value} exceeds hard real-live cap {limit}",
                    field=name,
                    value=value,
                    limit=limit,
                )
        return None

    def _monitor_fresh_guard(self) -> ExecutionResult | None:
        path = Path(self.loop_config.monitor_status_path)
        if not path.exists():
            return self._blocked_live_order("monitor_stale", f"live safety guard: monitor status missing {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return self._blocked_live_order("monitor_stale", f"live safety guard: monitor status unreadable: {exc}")
        updated_at = _parse_utc(payload.get("updated_at"))
        if updated_at is None:
            return self._blocked_live_order("monitor_stale", "live safety guard: monitor status has no updated_at")
        age_seconds = (datetime.now(timezone.utc) - updated_at).total_seconds()
        if age_seconds > self.loop_config.monitor_stale_seconds:
            return self._blocked_live_order(
                "monitor_stale",
                (
                    "live safety guard: monitor status stale "
                    f"age={int(age_seconds)}s limit={self.loop_config.monitor_stale_seconds}s"
                ),
                age_seconds=age_seconds,
            )
        jobs = payload.get("jobs")
        if isinstance(jobs, dict):
            failed = [name for name, job in jobs.items() if isinstance(job, dict) and job.get("ok") is False]
            if failed:
                critical_failed = sorted(name for name in failed if name in self.loop_config.critical_monitor_jobs)
                degraded_failed = sorted(name for name in failed if name not in self.loop_config.critical_monitor_jobs)
                if critical_failed:
                    return self._blocked_live_order(
                        "monitor_job_failed",
                        f"live safety guard: critical monitor jobs failed: {', '.join(critical_failed)}",
                        failed_jobs=critical_failed,
                        degraded_jobs=degraded_failed,
                    )
                # degraded-only failures — log as warning via journal but do NOT block live.
                # (warning surfaces via dashboard/alerts; live continues with cached advisory data.)
            # Per-job age check: ok=True alone is not enough — a job that
            # last ran an hour ago for a 5-minute schedule (data_monitor
            # silently lost its scheduler) leaves ok=True forever. Compare
            # last_run against the job's configured interval × tolerance and
            # surface stale jobs as advisory alerts (no block; operator
            # still trades on the cached value but at least sees the gap).
            schedule = payload.get("schedule") or {}
            stale_critical = self._check_per_job_staleness(jobs, schedule)
            if stale_critical:
                return self._blocked_live_order(
                    "monitor_job_stale",
                    f"live safety guard: critical monitor jobs stale: {', '.join(stale_critical)}",
                    stale_jobs=stale_critical,
                )
        return None

    def _check_per_job_staleness(
        self,
        jobs: dict[str, Any],
        schedule: dict[str, Any],
    ) -> list[str]:
        """Check each monitor job against its configured interval and emit
        alerts on transitions. Returns the list of critical jobs that are
        currently stale so the caller can block live execution.

        Tolerance is 3× the configured interval — a job is "stale" only
        after it has missed three scheduled runs. That avoids flapping when
        the scheduler thread is briefly delayed under load.
        """
        now = datetime.now(timezone.utc)
        stale_critical: list[str] = []
        for name, job in jobs.items():
            if not isinstance(job, dict):
                continue
            interval_key = f"{name}_seconds"
            interval = schedule.get(interval_key)
            try:
                interval = int(interval) if interval is not None else None
            except (TypeError, ValueError):
                interval = None
            if not interval or interval <= 0:
                continue
            last_run = _parse_utc(job.get("last_run"))
            if last_run is None:
                continue
            age_seconds = (now - last_run).total_seconds()
            tolerance = max(interval * 3, interval + 60)
            is_stale = age_seconds > tolerance
            previous_alert_at, previous_stale = self._monitor_job_state.get(
                name, (None, False)
            )
            is_critical = name in self.loop_config.critical_monitor_jobs
            if is_stale:
                if is_critical:
                    stale_critical.append(name)
                transitioned = not previous_stale
                stale_since_last_alert = (
                    previous_alert_at is None
                    or (now - previous_alert_at).total_seconds() >= 3600
                )
                if transitioned or stale_since_last_alert:
                    severity = "warning" if is_critical else "info"
                    kind = (
                        "monitor_job_stale_critical"
                        if is_critical
                        else "monitor_job_stale_advisory"
                    )
                    append_runtime_alert(
                        kind,
                        (
                            f"data_monitor job '{name}' last ran "
                            f"{int(age_seconds)}s ago — exceeds "
                            f"{tolerance}s tolerance (interval {interval}s × 3)."
                        ),
                        severity=severity,
                        horizon=self.loop_config.horizon.value,
                        job=name,
                        age_seconds=int(age_seconds),
                        interval_seconds=interval,
                        critical=is_critical,
                    )
                    self._monitor_job_state[name] = (now, True)
                else:
                    self._monitor_job_state[name] = (previous_alert_at, True)
            else:
                if previous_stale:
                    append_runtime_alert(
                        "monitor_job_recovered",
                        f"data_monitor job '{name}' is fresh again "
                        f"(age={int(age_seconds)}s).",
                        severity="info",
                        horizon=self.loop_config.horizon.value,
                        job=name,
                    )
                self._monitor_job_state[name] = (None, False)
        return sorted(stale_critical)

    def _live_quality_guard(self) -> ExecutionResult | None:
        journal_instance_id = getattr(self.journal, "instance_id", None)
        if journal_instance_id:
            quality = self.journal.broker_reconciliation(current_only=True, instance_id=journal_instance_id)
        else:
            quality = self.journal.broker_reconciliation(current_only=True)
        if not isinstance(quality, dict):
            return None
        orphan_entries = int(quality.get("orphan_entry_count") or 0)
        if orphan_entries > 0:
            # Only block on RECENT orphans (last 24h). Historical orphans from old runs
            # or pre-cleanup state should not permanently block live.
            # See bridge.md 2026-05-15 — Farhad acknowledged historical orphans, only
            # new ones (next 24h) signal a real safety concern.
            recent_orphan_window_hours = self.loop_config.live_orphan_window_hours
            cutoff = datetime.now(timezone.utc) - timedelta(hours=recent_orphan_window_hours)
            recent_orphans = quality.get("recent_orphan_entries") or []
            new_orphans = []
            for orphan in recent_orphans:
                opened_at = orphan.get("opened_at")
                if not opened_at:
                    continue
                parsed = _parse_utc(opened_at)
                if parsed is not None and parsed >= cutoff:
                    new_orphans.append(orphan)
            if new_orphans:
                return self._blocked_live_order(
                    "broker_reconciliation_orphans",
                    (
                        f"broker reconciliation blocked live order: "
                        f"{len(new_orphans)} NEW strict bot entries in last "
                        f"{recent_orphan_window_hours}h have no journal decision "
                        f"(historical orphans={orphan_entries - len(new_orphans)} ignored)"
                    ),
                    new_orphan_count=len(new_orphans),
                    historical_orphan_count=orphan_entries - len(new_orphans),
                    orphan_pnl=quality.get("orphan_pnl"),
                )
        # Quality gate: filter closed positions to RECENT window только.
        # Historical bad winrate from pre-fix runs shouldn't permanently block current
        # version's live execution (similar logic to orphan window above).
        window_hours = self.loop_config.live_quality_window_hours
        if window_hours > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)
            try:
                with self.journal._connect() as conn:
                    conn.row_factory = __import__("sqlite3").Row
                    rows = conn.execute(
                        """
                        SELECT position_id, profit, commission, swap, deal_time, entry
                        FROM deal_events
                        WHERE entry = 'OUT' AND magic = 260427 AND comment LIKE '%xauusd%'
                          AND deal_time >= ?
                          AND instance_id = ?
                        """,
                        (cutoff.isoformat(), journal_instance_id or "local"),
                    ).fetchall()
                pnl_by_pos: dict[str, float] = {}
                for r in rows:
                    pid = r["position_id"]
                    pnl_by_pos[pid] = pnl_by_pos.get(pid, 0.0) + float(
                        (r["profit"] or 0) + (r["commission"] or 0) + (r["swap"] or 0)
                    )
                recent_closed = list(pnl_by_pos.values())
                closed_positions = len(recent_closed)
                if closed_positions == 0:
                    winrate = 0.0
                    avg_pnl = 0.0
                else:
                    wins = sum(1 for p in recent_closed if p > 0)
                    winrate = 100.0 * wins / closed_positions
                    avg_pnl = sum(recent_closed) / closed_positions
            except Exception:
                # On query error, fall back to full history (safer to over-block than miss data)
                closed_positions = int(quality.get("closed_positions") or 0)
                winrate = float(quality.get("winrate_closed_pct") or 0.0)
                avg_pnl = float(quality.get("avg_closed_pnl") or 0.0)
        else:
            closed_positions = int(quality.get("closed_positions") or 0)
            winrate = float(quality.get("winrate_closed_pct") or 0.0)
            avg_pnl = float(quality.get("avg_closed_pnl") or 0.0)

        if closed_positions < self.loop_config.min_live_quality_sample:
            # Insufficient recent sample → quality check skipped (data point of view: not enough
            # signal to block on quality alone; orphan gate still active above).
            return None
        if winrate < self.loop_config.min_live_quality_winrate_pct or avg_pnl < self.loop_config.min_live_quality_avg_pnl:
            return self._blocked_live_order(
                "broker_live_quality_gate",
                (
                    f"broker live quality gate blocked order (window={window_hours}h): "
                    f"closed_positions={closed_positions} winrate={winrate:.2f}% avg_pnl={avg_pnl:.2f}"
                ),
                closed_positions=closed_positions,
                winrate_pct=winrate,
                avg_closed_pnl=avg_pnl,
                window_hours=window_hours,
            )
        return None

    def _blocked_live_order(self, category: str, message: str, **details) -> ExecutionResult:
        append_runtime_alert(category, message, severity="warning", symbol=self.loop_config.symbol, **details)
        return ExecutionResult(False, None, message)

    def _reentry_price_moved(self, decision: dict[str, object], current_price: float | None) -> bool:
        if current_price is None:
            return False
        reference_price = decision.get("filled_price") or decision.get("requested_price") or decision.get("price")
        if reference_price is None:
            return False
        move_points = abs(float(current_price) - float(reference_price)) / self.app_config.symbol.point
        return move_points >= self.loop_config.live_order_reentry_points

    def _send_demo_order(self, trade_request) -> ExecutionResult:
        if self.loop_config.horizon not in self.loop_config.approved_live_horizons:
            return ExecutionResult(
                False,
                None,
                f"{self.loop_config.horizon.value} is research-only; approved live horizons: "
                f"{sorted(item.value for item in self.loop_config.approved_live_horizons)}",
            )
        if not self.app_config.risk.live_trading_enabled:
            return ExecutionResult(False, None, "live execution requested but live_trading_enabled is false")
        lock = _OrderSendLock(Path(self.loop_config.order_lock_path), self.loop_config.order_lock_stale_seconds)
        if not lock.acquire():
            message = "live order lock active: another trader loop is sending an order"
            append_runtime_alert("order_lock_active", message, severity="warning", symbol=self.loop_config.symbol)
            return ExecutionResult(False, None, message)
        # Directional lock: re-read live positions while holding the send lock
        # (mutual exclusion) so a same-tick opposite order from the sibling
        # trader is already visible and we refuse to stack a hedge.
        veto = self._directional_lock_veto(trade_request.action)
        if veto is not None:
            lock.release()
            return veto
        connector = MT5Connector(self.app_config.symbol.symbol_candidates)
        try:
            connector.connect()
            return connector.send_order(
                trade_request,
                max_retries=int(getattr(self.app_config.risk, "mt5_send_max_retries", 0) or 0),
                deviation_step_points=int(
                    getattr(self.app_config.risk, "mt5_retry_deviation_step_points", 5) or 5
                ),
            )
        except Exception as exc:
            message = f"mt5 execution exception: {type(exc).__name__}: {exc}"
            append_runtime_alert("mt5_execution_exception", message, severity="error", symbol=self.loop_config.symbol)
            return ExecutionResult(False, None, message)
        finally:
            connector.shutdown()
            lock.release()

    def _open_bot_position_directions(self) -> set[str]:
        """Live set of currently-open bot position directions. Returns an
        empty set on any read failure so a transient MT5 hiccup never produces
        a false veto — the order-send lock and risk gates still apply."""
        try:
            with MT5AccountReader(
                self.loop_config.symbol, contract_size=self.app_config.symbol.contract_size
            ) as reader:
                return reader.open_bot_position_directions()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"trader_loop=directional_lock_read_error error={type(exc).__name__}: {exc}", flush=True)
            return set()

    def _directional_lock_veto(self, action: Any) -> ExecutionResult | None:
        """Veto an order that would open a position opposite to one already
        held by the bot (no-hedge rule). Returns an ExecutionResult to abort,
        or None to allow."""
        if not getattr(self.loop_config, "enable_directional_lock", True):
            return None
        intended = getattr(action, "value", str(action)).upper()
        if intended not in {"BUY", "SELL"}:
            return None
        opposite = "SELL" if intended == "BUY" else "BUY"
        if opposite in self._open_bot_position_directions():
            message = (
                f"directional lock: a {opposite} bot position is already open; "
                f"refusing to open opposite {intended} (no-hedge)"
            )
            append_runtime_alert(
                "directional_lock",
                message,
                severity="warning",
                symbol=self.loop_config.symbol,
                intended=intended,
                opposite=opposite,
                horizon=self.loop_config.horizon.value,
            )
            print(f"trader_loop=directional_lock_veto intended={intended} opposite_open={opposite}", flush=True)
            return ExecutionResult(False, None, message)
        return None


def _replace_execution(result, execution: ExecutionResult):
    from dataclasses import replace

    return replace(result, execution=execution)


def _read_json_artifact(path: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    meta: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "status": "missing",
        "message": "",
    }
    if not path.exists():
        meta["message"] = f"{path} missing"
        return None, meta
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        meta.update({"status": "unreadable", "message": f"{type(exc).__name__}: {exc}"})
        return None, meta
    if not isinstance(payload, dict):
        meta.update({"status": "invalid", "message": "artifact root is not an object"})
        return None, meta
    generated_at = payload.get("generated_at")
    age_hours = _age_hours(generated_at)
    meta.update(
        {
            "status": "loaded",
            "generated_at": generated_at,
            "age_hours": round(age_hours, 3) if age_hours is not None else None,
            "contract_version": payload.get("contract_version"),
        }
    )
    return payload, meta


def _find_promotion_setup(payload: dict[str, Any], setup_id: str) -> dict[str, Any] | None:
    setups = payload.get("setups")
    if not isinstance(setups, list):
        return None
    for setup in setups:
        if isinstance(setup, dict) and str(setup.get("setup_id") or "") == setup_id:
            return setup
    return None


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item)]


def _age_hours(value: object) -> float | None:
    parsed = _parse_utc(value)
    if parsed is None:
        return None
    return (datetime.now(timezone.utc) - parsed).total_seconds() / 3600.0


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Autonomous guarded live trader loop for XAUUSD/GOLD.")
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--horizon", choices=[item.value for item in TradingHorizon], default=TradingHorizon.LONG.value)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--enable-ai", action="store_true")
    parser.add_argument("--demo-live", action="store_true", help="Compatibility flag: send approved guarded live MT5 orders if live_trading_enabled is true.")
    parser.add_argument("--live-execution", action="store_true", help="Send approved guarded live MT5 orders if live_trading_enabled is true.")
    parser.add_argument("--live-order-cooldown-seconds", type=int, default=300)
    parser.add_argument("--live-order-reentry-points", type=float, default=100.0)
    parser.add_argument("--breakeven-at-r", type=float, default=0.50)
    parser.add_argument("--breakeven-buffer-r", type=float, default=0.03)
    parser.add_argument("--lock-at-r", type=float, default=1.00)
    parser.add_argument("--lock-profit-r", type=float, default=0.25)
    parser.add_argument("--trail-start-r", type=float, default=1.20)
    parser.add_argument("--trail-distance-r", type=float, default=0.50)
    parser.add_argument("--partial-close-at-r", type=float, default=0.50)
    parser.add_argument("--partial-close-fraction", type=float, default=0.50)
    parser.add_argument("--basket-breakeven-at-r", type=float, default=0.20)
    parser.add_argument("--basket-lock-at-r", type=float, default=0.50)
    parser.add_argument("--basket-lock-profit-r", type=float, default=0.05)
    parser.add_argument("--live-min-signal-score", type=float, default=90.0)
    parser.add_argument("--min-live-quality-sample", type=int, default=30)
    parser.add_argument("--min-live-quality-winrate-pct", type=float, default=45.0)
    parser.add_argument("--min-live-quality-avg-pnl", type=float, default=0.0)
    parser.add_argument("--monitor-stale-seconds", type=int, default=180)
    parser.add_argument("--order-lock-stale-seconds", type=int, default=30)
    parser.add_argument("--no-manage-positions", action="store_true")
    parser.add_argument("--no-track-outcomes", action="store_true")
    parser.add_argument(
        "--status-path",
        default="",
        help="Heartbeat status file. Supervisor watchdog uses this to detect a hung but pid-alive trader_loop.",
    )
    args = parser.parse_args()
    risk_config = AppConfig().risk
    demo_live_enabled = _env_flag("LIVE_TRADING") or _env_flag("DEMO_LIVE_TRADING")
    app_config = AppConfig(risk=replace(risk_config, live_trading_enabled=demo_live_enabled))

    loop = AutonomousTraderLoop(
        app_config=app_config,
        loop_config=TraderLoopConfig(
            symbol=args.symbol,
            horizon=TradingHorizon(args.horizon),
            interval_seconds=args.interval_seconds,
            demo_live=args.demo_live or args.live_execution or demo_live_enabled,
            enable_ai=args.enable_ai,
            manage_positions=not args.no_manage_positions,
            track_outcomes=not args.no_track_outcomes,
            live_order_cooldown_seconds=args.live_order_cooldown_seconds,
            live_order_reentry_points=args.live_order_reentry_points,
            breakeven_at_r=args.breakeven_at_r,
            breakeven_buffer_r=args.breakeven_buffer_r,
            lock_at_r=args.lock_at_r,
            lock_profit_r=args.lock_profit_r,
            trail_start_r=args.trail_start_r,
            trail_distance_r=args.trail_distance_r,
            partial_close_at_r=args.partial_close_at_r,
            partial_close_fraction=args.partial_close_fraction,
            basket_breakeven_at_r=args.basket_breakeven_at_r,
            basket_lock_at_r=args.basket_lock_at_r,
            basket_lock_profit_r=args.basket_lock_profit_r,
            live_min_signal_score=args.live_min_signal_score,
            min_live_quality_sample=args.min_live_quality_sample,
            min_live_quality_winrate_pct=args.min_live_quality_winrate_pct,
            min_live_quality_avg_pnl=args.min_live_quality_avg_pnl,
            monitor_stale_seconds=args.monitor_stale_seconds,
            order_lock_stale_seconds=args.order_lock_stale_seconds,
            status_path=args.status_path,
        )
    )
    if args.once:
        loop.run_once()
    else:
        loop.run_forever()


def _env_flag(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def _parse_utc(value: object) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class _OrderSendLock:
    def __init__(self, path: Path, stale_seconds: int) -> None:
        self.path = path
        self.stale_seconds = stale_seconds
        self.acquired = False
        self.lock_id = uuid.uuid4().hex

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "lock_id": self.lock_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        while True:
            try:
                descriptor = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self._is_stale():
                    try:
                        self.path.unlink()
                    except OSError:
                        return False
                    continue
                return False
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, indent=2))
            self.acquired = True
            return True

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("lock_id") != self.lock_id:
                self.acquired = False
                return
            self.path.unlink(missing_ok=True)
        except (OSError, json.JSONDecodeError):
            pass
        self.acquired = False

    def _is_stale(self) -> bool:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        created_at = _parse_utc(payload.get("created_at") if isinstance(payload, dict) else None)
        if created_at is None:
            return False
        return (datetime.now(timezone.utc) - created_at).total_seconds() > self.stale_seconds


if __name__ == "__main__":
    main()
