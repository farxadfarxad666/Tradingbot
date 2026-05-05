from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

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


@dataclass(frozen=True)
class TraderLoopConfig:
    symbol: str = "GOLD"
    horizon: TradingHorizon = TradingHorizon.LONG
    interval_seconds: int = 300
    demo_live: bool = False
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
    approved_live_horizons: set[TradingHorizon] = field(default_factory=lambda: {TradingHorizon.LONG, TradingHorizon.SHORT})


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

    def run_once(self) -> ExecutionResult:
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
        execution = result.execution
        if self.loop_config.demo_live and result.trade_request is not None:
            current_price = snapshot.tick.ask if result.signal.action.value == "BUY" else snapshot.tick.bid
            execution = self._live_guard(result.signal.action.value, current_price) or self._send_demo_order(result.trade_request)
            result = _replace_execution(result, execution)
        decision_id = self.journal.record_decision(snapshot, result, source="autonomous-trader-loop")
        print(
            f"decision_id={decision_id} symbol={snapshot.symbol} horizon={self.loop_config.horizon.value} "
            f"action={result.signal.action.value} score={result.signal.score} risk_allowed={result.risk.allowed} "
            f"reason={result.risk.reason} execution={execution.accepted} message={execution.message}",
            flush=True,
        )
        return execution

    def _manage_existing_positions(self) -> None:
        try:
            with PositionManager(
                self.loop_config.symbol,
                require_demo_account=self.app_config.risk.require_demo_account,
            ) as manager:
                protect_results = manager.protect_missing_sl_tp(execute=self.loop_config.demo_live)
                # Existing trades are not closed by portfolio risk or profit state here.
                # Their exit remains broker-side SL/TP; management may only improve SL/TP.
                effective_partial_close_at_r = min(self.loop_config.partial_close_at_r, 0.50)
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
            f"interval_seconds={self.loop_config.interval_seconds} demo_live={self.loop_config.demo_live}",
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
                return reader.account_state()
        except Exception as exc:
            print(f"account_state error={type(exc).__name__}: {exc}", flush=True)
            return AccountState(
                balance=self.app_config.default_account_balance,
                equity=self.app_config.default_account_balance,
                is_demo=False,
            )

    def _live_guard(self, action: str, current_price: float | None = None) -> ExecutionResult | None:
        if self.loop_config.live_order_cooldown_seconds <= 0:
            return None
        now = datetime.now(timezone.utc)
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
                f"{self.loop_config.horizon.value} is research-only; approved demo-live horizons: "
                f"{sorted(item.value for item in self.loop_config.approved_live_horizons)}",
            )
        if not self.app_config.risk.live_trading_enabled:
            return ExecutionResult(False, None, "demo_live requested but live_trading_enabled is false")
        connector = MT5Connector(self.app_config.symbol.symbol_candidates)
        try:
            connector.connect()
            return connector.send_order(trade_request)
        except Exception as exc:
            return ExecutionResult(False, None, f"mt5 execution exception: {type(exc).__name__}: {exc}")
        finally:
            connector.shutdown()


def _replace_execution(result, execution: ExecutionResult):
    from dataclasses import replace

    return replace(result, execution=execution)


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Autonomous demo-first trader loop for XAUUSD/GOLD.")
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--horizon", choices=[item.value for item in TradingHorizon], default=TradingHorizon.LONG.value)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--enable-ai", action="store_true")
    parser.add_argument("--demo-live", action="store_true", help="Send approved orders to demo MT5 if live_trading_enabled is true.")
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
    parser.add_argument("--no-manage-positions", action="store_true")
    parser.add_argument("--no-track-outcomes", action="store_true")
    args = parser.parse_args()
    risk_config = AppConfig().risk
    demo_live_enabled = _env_flag("DEMO_LIVE_TRADING")
    app_config = AppConfig(risk=replace(risk_config, live_trading_enabled=demo_live_enabled))

    loop = AutonomousTraderLoop(
        app_config=app_config,
        loop_config=TraderLoopConfig(
            symbol=args.symbol,
            horizon=TradingHorizon(args.horizon),
            interval_seconds=args.interval_seconds,
            demo_live=args.demo_live or demo_live_enabled,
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
        )
    )
    if args.once:
        loop.run_once()
    else:
        loop.run_forever()


def _env_flag(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    main()
