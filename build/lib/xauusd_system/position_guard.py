"""Emergency position-close monitor.

Runs as an independent supervisor service. Every `tick-seconds` polls open MT5
positions for the configured symbol and force-closes any whose floating P&L
falls below ``-max_single_loss_usd * floating_loss_multiplier``. This protects
against gap/slippage scenarios where the entry-time lot-sizing cap was honored
but the realized loss still blew through the cap (e.g. weekend gap, news
slippage past the stop).

Design notes
------------
* Independent process from trader_loop. trader_loop owns SL/TP placement and
  pyramid logic; position_guard is only a last-line emergency.
* Reads ``max_single_loss_usd`` from runtime ``risk_config.json`` each tick so
  operator edits are picked up without restart.
* Writes a heartbeat file at ``data/runtime/position_guard_status.json`` so the
  supervisor's stale-heartbeat watchdog can restart it on hang.
* Skip-disabled: if ``max_single_loss_usd <= 0`` the guard sleeps but does not
  close anything. This keeps the service alive for observability without
  forcing the operator to use the cap.
"""
from __future__ import annotations

import argparse
import json
import signal
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.env import load_env_file
from xauusd_system.position_manager import PositionManager, PositionSnapshot


DEFAULT_TICK_SECONDS = 30
DEFAULT_FLOATING_LOSS_MULTIPLIER = 1.1
DEFAULT_BASKET_LOSS_MULTIPLIER = 0.9  # Audit-2 C-B: close all when basket loss >= 90% of portfolio cap
DEFAULT_RISK_CONFIG_PATH = "data/runtime/risk_config.json"
DEFAULT_STATUS_PATH = "data/runtime/position_guard_status.json"
DEFAULT_LOG_PATH = "data/runtime/logs/position_guard.log"


@dataclass
class GuardConfig:
    symbol: str = "GOLD"
    tick_seconds: int = DEFAULT_TICK_SECONDS
    floating_loss_multiplier: float = DEFAULT_FLOATING_LOSS_MULTIPLIER
    basket_loss_multiplier: float = DEFAULT_BASKET_LOSS_MULTIPLIER
    # Account equity is required to translate `max_total_open_risk_pct` into a
    # $ basket threshold. The guard cannot query MT5 account_info without a
    # live connection (which it briefly opens via PositionManager). If we
    # cannot read equity, fall back to per-position-only mode.
    risk_config_path: str = DEFAULT_RISK_CONFIG_PATH
    status_path: str = DEFAULT_STATUS_PATH
    log_path: str = DEFAULT_LOG_PATH
    dry_run: bool = False


@dataclass
class GuardState:
    started_at: str = ""
    last_tick_at: str = ""
    last_max_single_loss_usd: float = 0.0
    last_threshold_usd: float = 0.0
    last_basket_threshold_usd: float = 0.0
    last_basket_floating_pnl: float = 0.0
    last_positions_count: int = 0
    closes_total: int = 0
    closes_today: int = 0
    last_close: dict[str, Any] | None = None
    last_close_kind: str | None = None  # "single" | "basket"
    last_error: str | None = None
    today: str = ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _load_risk_settings(path: Path) -> dict[str, float]:
    """Return the runtime risk knobs the guard needs.

    Audit-2 C-B: in addition to the per-position cap, the guard now needs
    `max_total_open_risk_pct` to derive the basket loss threshold from live
    account equity.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"max_single_loss_usd": 0.0, "max_total_open_risk_pct": 0.0}
    risk = payload.get("risk") if isinstance(payload, dict) else None
    if not isinstance(risk, dict):
        return {"max_single_loss_usd": 0.0, "max_total_open_risk_pct": 0.0}
    def _f(key: str) -> float:
        try:
            return float(risk.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return {
        "max_single_loss_usd": _f("max_single_loss_usd"),
        "max_total_open_risk_pct": _f("max_total_open_risk_pct"),
    }


def _load_max_single_loss(path: Path) -> float:
    """Back-compat shim: tests use this name. Returns `max_single_loss_usd`."""
    return _load_risk_settings(path)["max_single_loss_usd"]


def _format_position(pos: PositionSnapshot) -> str:
    return (
        f"ticket={pos.ticket} side={pos.side} vol={pos.volume} "
        f"open={pos.price_open} cur={pos.price_current} sl={pos.sl} tp={pos.tp} "
        f"profit={pos.profit}"
    )


class _StatusWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, state: GuardState, *, running: bool = True) -> None:
        payload = {
            "running": running,
            "updated_at": _now_iso(),
            "state": asdict(state),
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)


class _Logger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def info(self, msg: str) -> None:
        line = f"{_now_iso()} INFO  {msg}\n"
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass
        print(msg, flush=True)

    def error(self, msg: str) -> None:
        line = f"{_now_iso()} ERROR {msg}\n"
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass
        print(msg, flush=True)


def run_loop(config: GuardConfig) -> None:
    logger = _Logger(Path(config.log_path))
    status_writer = _StatusWriter(Path(config.status_path))
    risk_path = Path(config.risk_config_path)
    state = GuardState(started_at=_now_iso(), today=_today_utc())

    stopping = False

    def _handle_stop(signum, frame) -> None:  # noqa: ARG001
        nonlocal stopping
        stopping = True
        logger.info(f"position_guard=stopping signal={signum}")

    try:
        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)
    except (ValueError, OSError):
        pass

    logger.info(
        f"position_guard=started symbol={config.symbol} tick_seconds={config.tick_seconds} "
        f"multiplier={config.floating_loss_multiplier} dry_run={config.dry_run}"
    )
    status_writer.write(state, running=True)

    while not stopping:
        try:
            _tick(config, state, logger, status_writer, risk_path)
        except Exception as exc:  # noqa: BLE001
            state.last_error = f"{type(exc).__name__}: {exc}"
            logger.error(f"position_guard=tick_error {state.last_error}")
            status_writer.write(state, running=True)
        # Respect stopping flag during sleep
        slept = 0.0
        while not stopping and slept < config.tick_seconds:
            time.sleep(min(1.0, config.tick_seconds - slept))
            slept += 1.0

    status_writer.write(state, running=False)
    logger.info("position_guard=stopped")


def _account_equity(manager: PositionManager) -> float:
    """Read MT5 account equity. Returns 0.0 when not available."""
    mt5 = getattr(manager, "mt5", None)
    if mt5 is None:
        return 0.0
    info_fn = getattr(mt5, "account_info", None)
    if not callable(info_fn):
        return 0.0
    try:
        info = info_fn()
    except Exception:
        return 0.0
    if info is None:
        return 0.0
    try:
        return float(getattr(info, "equity", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _close_one(
    manager: PositionManager,
    pos: PositionSnapshot,
    *,
    state: GuardState,
    logger: _Logger,
    threshold_usd: float,
    kind: str,
    dry_run: bool,
) -> None:
    result = manager._close_position(  # noqa: SLF001
        pos,
        execute=not dry_run,
        comment=f"xauusd emergency_close {kind} floating={pos.profit:.2f}",
    )
    state.closes_total += 1
    state.closes_today += 1
    state.last_close = {
        "at": _now_iso(),
        "ticket": pos.ticket,
        "side": pos.side,
        "volume": pos.volume,
        "profit_at_close": pos.profit,
        "threshold": threshold_usd,
        "kind": kind,
        "accepted": result.accepted,
        "message": result.message,
        "retcode": result.order_send_retcode,
        "dry_run": dry_run,
    }
    state.last_close_kind = kind
    logger.info(
        f"position_guard=close_attempt kind={kind} ticket={pos.ticket} "
        f"accepted={result.accepted} retcode={result.order_send_retcode} "
        f"profit={pos.profit:.2f}"
    )


def _tick(
    config: GuardConfig,
    state: GuardState,
    logger: _Logger,
    status_writer: _StatusWriter,
    risk_path: Path,
) -> None:
    state.last_tick_at = _now_iso()
    today = _today_utc()
    if today != state.today:
        state.today = today
        state.closes_today = 0

    settings = _load_risk_settings(risk_path)
    max_loss = settings["max_single_loss_usd"]
    max_total_open_pct = settings["max_total_open_risk_pct"]
    state.last_max_single_loss_usd = max_loss

    per_position_enabled = max_loss > 0
    basket_enabled = max_total_open_pct > 0 and config.basket_loss_multiplier > 0

    if not per_position_enabled and not basket_enabled:
        state.last_threshold_usd = 0.0
        state.last_basket_threshold_usd = 0.0
        state.last_positions_count = 0
        status_writer.write(state, running=True)
        return

    per_position_threshold = -abs(max_loss) * config.floating_loss_multiplier if per_position_enabled else 0.0
    state.last_threshold_usd = per_position_threshold

    try:
        with PositionManager(symbol=config.symbol) as manager:
            positions = manager.positions(managed_only=True)
            state.last_positions_count = len(positions)
            if not positions:
                state.last_basket_floating_pnl = 0.0
                state.last_basket_threshold_usd = 0.0
                status_writer.write(state, running=True)
                return

            basket_floating = sum(float(p.profit or 0.0) for p in positions)
            state.last_basket_floating_pnl = basket_floating

            # Audit-2 C-B: derive basket threshold from runtime risk_config
            # and live account equity. Skip silently if either is missing.
            basket_threshold = 0.0
            if basket_enabled:
                equity = _account_equity(manager)
                if equity > 0:
                    portfolio_cap_usd = equity * (max_total_open_pct / 100.0)
                    basket_threshold = -portfolio_cap_usd * config.basket_loss_multiplier
            state.last_basket_threshold_usd = basket_threshold

            # Basket-level emergency: distributed bleed across many small
            # legs that wouldn't trip any per-position check. Sort positions
            # worst-first and close until basket above threshold.
            if basket_threshold < 0 and basket_floating <= basket_threshold:
                sorted_positions = sorted(positions, key=lambda p: float(p.profit or 0.0))
                logger.info(
                    f"position_guard=basket_violation basket_pnl={basket_floating:.2f} "
                    f"basket_threshold={basket_threshold:.2f} positions={len(positions)}"
                )
                remaining = basket_floating
                for pos in sorted_positions:
                    if remaining > basket_threshold:
                        break
                    _close_one(
                        manager,
                        pos,
                        state=state,
                        logger=logger,
                        threshold_usd=basket_threshold,
                        kind="basket",
                        dry_run=config.dry_run,
                    )
                    # Optimistically remove the closed position's loss from the basket
                    # (the next tick will re-read MT5 truth, this is just to avoid
                    # over-closing inside one tick).
                    remaining = remaining - float(pos.profit or 0.0)
                status_writer.write(state, running=True)
                return

            # Per-position emergency: any single position's loss exceeds cap × 1.1.
            if per_position_enabled:
                violators = [pos for pos in positions if float(pos.profit or 0.0) <= per_position_threshold]
                if violators:
                    violators.sort(key=lambda p: float(p.profit or 0.0))
                    logger.info(
                        f"position_guard=violators_found count={len(violators)} "
                        f"threshold={per_position_threshold:.2f} "
                        f"worst={_format_position(violators[0])}"
                    )
                    for pos in violators:
                        _close_one(
                            manager,
                            pos,
                            state=state,
                            logger=logger,
                            threshold_usd=per_position_threshold,
                            kind="single",
                            dry_run=config.dry_run,
                        )
    finally:
        status_writer.write(state, running=True)


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(
        description="XAUUSD position guard: emergency-close positions whose "
        "floating loss exceeds the configured single-trade cap."
    )
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--tick-seconds", type=int, default=DEFAULT_TICK_SECONDS)
    parser.add_argument(
        "--floating-loss-multiplier",
        type=float,
        default=DEFAULT_FLOATING_LOSS_MULTIPLIER,
        help="Close positions when floating P&L < -max_single_loss_usd * this multiplier.",
    )
    parser.add_argument("--risk-config-path", default=DEFAULT_RISK_CONFIG_PATH)
    parser.add_argument("--status-path", default=DEFAULT_STATUS_PATH)
    parser.add_argument("--log-path", default=DEFAULT_LOG_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Detect violators but do not send close orders.")
    parser.add_argument("--once", action="store_true", help="Run a single tick and exit. For tests.")
    args = parser.parse_args()

    config = GuardConfig(
        symbol=args.symbol,
        tick_seconds=max(5, int(args.tick_seconds)),
        floating_loss_multiplier=max(1.0, float(args.floating_loss_multiplier)),
        risk_config_path=args.risk_config_path,
        status_path=args.status_path,
        log_path=args.log_path,
        dry_run=bool(args.dry_run),
    )

    if args.once:
        logger = _Logger(Path(config.log_path))
        status_writer = _StatusWriter(Path(config.status_path))
        state = GuardState(started_at=_now_iso(), today=_today_utc())
        try:
            _tick(config, state, logger, status_writer, Path(config.risk_config_path))
        finally:
            status_writer.write(state, running=False)
        return

    run_loop(config)


if __name__ == "__main__":
    main()
