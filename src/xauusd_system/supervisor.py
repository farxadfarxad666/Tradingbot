from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from xauusd_system.env import load_env_file


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    args: list[str]
    restart_delay_seconds: int = 5


@dataclass
class ServiceRuntime:
    spec: ServiceSpec
    process: subprocess.Popen | None = None
    log_handle: TextIO | None = None
    started_at: str | None = None
    restarts: int = 0
    last_exit_code: int | None = None
    last_error: str | None = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None


@dataclass
class SupervisorConfig:
    symbol: str = "GOLD"
    from_date: str = "2021-04-27"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    trader_interval_seconds: int = 60
    monitor_tick_seconds: int = 30
    status_path: str = "data/runtime/supervisor_status.json"
    lock_path: str = "data/runtime/supervisor.lock"
    log_dir: str = "data/runtime/logs"
    demo_live: bool = False
    enable_ai: bool = False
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
    dry_run: bool = False
    data_monitor_status_path: str = "data/runtime/data_monitor_status.json"
    data_monitor_stale_seconds: int = 180
    heartbeat_grace_seconds: int = 90
    skip_data_monitor: bool = False
    skip_position_guard: bool = False
    position_guard_tick_seconds: int = 30
    position_guard_floating_loss_multiplier: float = 1.1
    position_guard_status_path: str = "data/runtime/position_guard_status.json"
    position_guard_stale_seconds: int = 180
    trader_long_status_path: str = "data/runtime/trader_long_status.json"
    trader_short_status_path: str = "data/runtime/trader_short_status.json"
    # Stale threshold for trader heartbeats. Must be > 2 × trader_interval_seconds
    # so a slow-but-healthy run_once doesn't get killed mid-cycle. With the
    # default interval=60 / 180, 600s is safe; set 0 to disable the watchdog.
    trader_stale_seconds: int = 600


class ProcessSupervisor:
    def __init__(self, config: SupervisorConfig | None = None) -> None:
        self.config = config or SupervisorConfig()
        self.status_path = Path(self.config.status_path)
        self.lock_path = Path(self.config.lock_path)
        self.log_dir = Path(self.config.log_dir)
        self.services = [ServiceRuntime(spec) for spec in self._service_specs()]
        self._stopping = False
        self._lock_acquired = False

    def _service_specs(self) -> list[ServiceSpec]:
        trader_long = [
            sys.executable,
            "-m",
            "xauusd_system.trader_loop",
            "--symbol",
            self.config.symbol,
            "--horizon",
            "LONG",
            "--interval-seconds",
            str(self.config.trader_interval_seconds),
            "--live-order-cooldown-seconds",
            str(self.config.live_order_cooldown_seconds),
            "--live-order-reentry-points",
            str(self.config.live_order_reentry_points),
            "--breakeven-at-r",
            str(self.config.breakeven_at_r),
            "--breakeven-buffer-r",
            str(self.config.breakeven_buffer_r),
            "--lock-at-r",
            str(self.config.lock_at_r),
            "--lock-profit-r",
            str(self.config.lock_profit_r),
            "--trail-start-r",
            str(self.config.trail_start_r),
            "--trail-distance-r",
            str(self.config.trail_distance_r),
            "--partial-close-at-r",
            str(self.config.partial_close_at_r),
            "--partial-close-fraction",
            str(self.config.partial_close_fraction),
            "--basket-breakeven-at-r",
            str(self.config.basket_breakeven_at_r),
            "--basket-lock-at-r",
            str(self.config.basket_lock_at_r),
            "--basket-lock-profit-r",
            str(self.config.basket_lock_profit_r),
            "--status-path",
            self.config.trader_long_status_path,
        ]
        trader_short = [
            sys.executable,
            "-m",
            "xauusd_system.trader_loop",
            "--symbol",
            self.config.symbol,
            "--horizon",
            "SHORT",
            "--interval-seconds",
            str(self.config.trader_interval_seconds),
            "--live-order-cooldown-seconds",
            str(self.config.live_order_cooldown_seconds),
            "--live-order-reentry-points",
            str(self.config.live_order_reentry_points),
            "--breakeven-at-r",
            str(self.config.breakeven_at_r),
            "--breakeven-buffer-r",
            str(self.config.breakeven_buffer_r),
            "--lock-at-r",
            str(self.config.lock_at_r),
            "--lock-profit-r",
            str(self.config.lock_profit_r),
            "--trail-start-r",
            str(self.config.trail_start_r),
            "--trail-distance-r",
            str(self.config.trail_distance_r),
            "--partial-close-at-r",
            str(self.config.partial_close_at_r),
            "--partial-close-fraction",
            str(self.config.partial_close_fraction),
            "--basket-breakeven-at-r",
            str(self.config.basket_breakeven_at_r),
            "--basket-lock-at-r",
            str(self.config.basket_lock_at_r),
            "--basket-lock-profit-r",
            str(self.config.basket_lock_profit_r),
            "--status-path",
            self.config.trader_short_status_path,
        ]
        if self.config.demo_live:
            trader_long.append("--live-execution")
            trader_short.append("--live-execution")
        if self.config.enable_ai:
            trader_long.append("--enable-ai")
            trader_short.append("--enable-ai")
        specs = [
            ServiceSpec(
                "api",
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "xauusd_system.api.server:app",
                    "--host",
                    self.config.api_host,
                    "--port",
                    str(self.config.api_port),
                ],
            ),
        ]
        if not self.config.skip_data_monitor:
            specs.append(
                ServiceSpec(
                    "data_monitor",
                    [
                        sys.executable,
                        "-m",
                        "xauusd_system.monitor",
                        "--symbol",
                        self.config.symbol,
                        "--from-date",
                        self.config.from_date,
                        "--tick-seconds",
                        str(self.config.monitor_tick_seconds),
                    ],
                )
            )
        specs.append(ServiceSpec("trader_long", trader_long))
        specs.append(ServiceSpec("trader_short", trader_short))
        if not self.config.skip_position_guard:
            specs.append(
                ServiceSpec(
                    "position_guard",
                    [
                        sys.executable,
                        "-m",
                        "xauusd_system.position_guard",
                        "--symbol",
                        self.config.symbol,
                        "--tick-seconds",
                        str(self.config.position_guard_tick_seconds),
                        "--floating-loss-multiplier",
                        str(self.config.position_guard_floating_loss_multiplier),
                        "--status-path",
                        self.config.position_guard_status_path,
                    ],
                )
            )
        return specs

    def run_forever(self, *, poll_seconds: int = 5) -> None:
        print("supervisor=started")
        self.acquire_lock()
        try:
            self.start_all()
            while not self._stopping:
                self.check_once()
                time.sleep(poll_seconds)
        except KeyboardInterrupt:
            print("supervisor=stopping")
        finally:
            self.stop_all()
            self.write_status()
            self.release_lock()

    def run_once(self) -> None:
        print("supervisor=once")
        self.acquire_lock()
        try:
            self.start_all()
            if self.config.dry_run:
                self.write_status()
                return
            self.check_once()
            self.stop_all()
            self.write_status()
        finally:
            self.release_lock()

    def acquire_lock(self) -> None:
        if self._lock_acquired:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pid": os.getpid(), "created_at": _utc_now(), "status_path": str(self.status_path)}
        while True:
            try:
                descriptor = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                owner = _read_lock(self.lock_path)
                owner_pid = owner.get("pid")
                if _pid_is_running(owner_pid):
                    raise RuntimeError(f"supervisor already running: pid={owner_pid} lock={self.lock_path}")
                self.lock_path.unlink(missing_ok=True)
                continue
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, indent=2))
            self._lock_acquired = True
            return

    def release_lock(self) -> None:
        if not self._lock_acquired:
            return
        owner = _read_lock(self.lock_path)
        if owner.get("pid") == os.getpid():
            self.lock_path.unlink(missing_ok=True)
        self._lock_acquired = False

    def start_all(self) -> None:
        for service in self.services:
            self.start_service(service)
        self.write_status()

    def check_once(self) -> None:
        self._check_heartbeats()
        for service in self.services:
            if service.running:
                continue
            if service.process is not None:
                service.last_exit_code = service.process.poll()
            if service.last_exit_code is not None:
                print(f"supervisor=restart service={service.spec.name} exit_code={service.last_exit_code}")
                time.sleep(service.spec.restart_delay_seconds)
            self.start_service(service)
        self.write_status()

    def _check_heartbeats(self) -> None:
        """Kill services whose heartbeat file has gone stale.

        Crash-loop protection is handled by `check_once` via `process.poll()`,
        but a hung-but-alive process (MT5 deadlock, network wait) leaves the
        OS-level state happy while jobs stop running. Heartbeat files surface
        that drift, and we restart the offender so the live safety guard
        does not block valid signals for hours.
        """
        if not self.config.skip_data_monitor:
            self._heartbeat_check(
                service_name="data_monitor",
                status_path=Path(self.config.data_monitor_status_path),
                stale_seconds=self.config.data_monitor_stale_seconds,
            )
        if not self.config.skip_position_guard:
            self._heartbeat_check(
                service_name="position_guard",
                status_path=Path(self.config.position_guard_status_path),
                stale_seconds=self.config.position_guard_stale_seconds,
            )
        # Trader_loop watchdog: protects against MT5 / network deadlocks
        # where the process stays pid-alive but stops producing decisions.
        self._heartbeat_check(
            service_name="trader_long",
            status_path=Path(self.config.trader_long_status_path),
            stale_seconds=self.config.trader_stale_seconds,
        )
        self._heartbeat_check(
            service_name="trader_short",
            status_path=Path(self.config.trader_short_status_path),
            stale_seconds=self.config.trader_stale_seconds,
        )

    def _heartbeat_check(
        self,
        *,
        service_name: str,
        status_path: Path,
        stale_seconds: int,
    ) -> None:
        if stale_seconds <= 0:
            return
        service = next((s for s in self.services if s.spec.name == service_name), None)
        if service is None or not service.running:
            return
        if service.started_at:
            try:
                started = datetime.fromisoformat(service.started_at)
            except ValueError:
                started = None
            if started is not None:
                if started.tzinfo is None:
                    started = started.replace(tzinfo=timezone.utc)
                if (datetime.now(timezone.utc) - started).total_seconds() < self.config.heartbeat_grace_seconds:
                    return
        try:
            payload = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        updated_at = payload.get("updated_at") if isinstance(payload, dict) else None
        if not isinstance(updated_at, str):
            return
        try:
            ts = datetime.fromisoformat(updated_at)
        except ValueError:
            return
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - ts).total_seconds()
        if age < stale_seconds:
            return
        pid = service.process.pid if service.process is not None else None
        print(
            f"supervisor=heartbeat_stale service={service_name} age={age:.0f}s "
            f"threshold={stale_seconds}s pid={pid} — killing",
            flush=True,
        )
        self._kill_service(service)

    def _kill_service(self, service: ServiceRuntime) -> None:
        process = service.process
        if process is None:
            return
        _terminate_process(process)
        deadline = time.time() + 5
        while process.poll() is None and time.time() < deadline:
            time.sleep(0.2)
        if process.poll() is None:
            process.kill()
        service.last_exit_code = process.poll()
        service.last_error = "killed by heartbeat watchdog"
        self._close_log(service)
        service.process = None

    def start_service(self, service: ServiceRuntime) -> None:
        if service.running:
            return
        if self.config.dry_run:
            service.started_at = _utc_now()
            service.last_error = None
            print(f"supervisor=dry_run service={service.spec.name} command={_command_text(service.spec.args)}")
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{service.spec.name}.log"
        service.log_handle = log_path.open("a", encoding="utf-8")
        env = _child_env(demo_live=self.config.demo_live)
        try:
            service.process = subprocess.Popen(
                service.spec.args,
                cwd=Path.cwd(),
                env=env,
                stdout=service.log_handle,
                stderr=subprocess.STDOUT,
                creationflags=_creation_flags(),
            )
        except Exception as exc:
            service.last_error = f"{type(exc).__name__}: {exc}"
            service.process = None
            self._close_log(service)
            print(f"supervisor=error service={service.spec.name} error={service.last_error}")
            return
        service.started_at = _utc_now()
        service.restarts += 1
        service.last_error = None
        service.last_exit_code = None
        print(f"supervisor=started_service service={service.spec.name} pid={service.process.pid}")

    def stop_all(self) -> None:
        self._stopping = True
        for service in self.services:
            process = service.process
            if process is not None and process.poll() is None:
                _terminate_process(process)
        deadline = time.time() + 10
        for service in self.services:
            process = service.process
            if process is None:
                self._close_log(service)
                continue
            while process.poll() is None and time.time() < deadline:
                time.sleep(0.2)
            if process.poll() is None:
                process.kill()
            service.last_exit_code = process.poll()
            self._close_log(service)

    def write_status(self) -> None:
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": _utc_now(),
            "services": {
                service.spec.name: {
                    "running": service.running,
                    "pid": service.process.pid if service.process is not None else None,
                    "started_at": service.started_at,
                    "restarts": service.restarts,
                    "last_exit_code": service.last_exit_code,
                    "last_error": service.last_error,
                    "command": service.spec.args,
                }
                for service in self.services
            },
            "config": asdict(self.config),
        }
        self.status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _close_log(self, service: ServiceRuntime) -> None:
        if service.log_handle is not None:
            service.log_handle.close()
            service.log_handle = None


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Keep XAUUSD API, data monitor, and trader loops running.")
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--from-date", default="2021-04-27")
    parser.add_argument("--api-host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--trader-interval-seconds", type=int, default=60)
    parser.add_argument("--monitor-tick-seconds", type=int, default=30)
    parser.add_argument("--poll-seconds", type=int, default=5)
    parser.add_argument("--status-path", default="data/runtime/supervisor_status.json")
    parser.add_argument("--lock-path", default="data/runtime/supervisor.lock")
    parser.add_argument("--log-dir", default="data/runtime/logs")
    parser.add_argument("--demo-live", action="store_true", help="Compatibility flag: allow child trader loops to send guarded live MT5 orders.")
    parser.add_argument("--live-execution", action="store_true", help="Allow child trader loops to send guarded live MT5 orders.")
    parser.add_argument("--enable-ai", action="store_true", help="Enable AI agents in child trader loops.")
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
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--data-monitor-status-path",
        default="data/runtime/data_monitor_status.json",
        help="Heartbeat file for the data_monitor watchdog.",
    )
    parser.add_argument(
        "--data-monitor-stale-seconds",
        type=int,
        default=180,
        help="Restart data_monitor if its heartbeat is older than this. 0 disables the watchdog.",
    )
    parser.add_argument(
        "--heartbeat-grace-seconds",
        type=int,
        default=90,
        help="Give a freshly started service this many seconds before the heartbeat watchdog can act.",
    )
    parser.add_argument(
        "--skip-data-monitor",
        action="store_true",
        help="Do not start the data_monitor child. Reader VMs read external data from the central Postgres written by the writer instance.",
    )
    parser.add_argument(
        "--skip-position-guard",
        action="store_true",
        help="Do not start the position_guard child. Disable if MT5 is not available on this VM.",
    )
    parser.add_argument(
        "--position-guard-tick-seconds",
        type=int,
        default=30,
        help="Polling interval for position_guard floating-loss checks.",
    )
    parser.add_argument(
        "--position-guard-floating-loss-multiplier",
        type=float,
        default=1.1,
        help="Close worst position when floating P&L < -max_single_loss_usd * this multiplier.",
    )
    parser.add_argument(
        "--position-guard-status-path",
        default="data/runtime/position_guard_status.json",
        help="Heartbeat file for the position_guard watchdog.",
    )
    parser.add_argument(
        "--position-guard-stale-seconds",
        type=int,
        default=180,
        help="Restart position_guard if its heartbeat is older than this. 0 disables the watchdog.",
    )
    parser.add_argument(
        "--trader-long-status-path",
        default="data/runtime/trader_long_status.json",
        help="Heartbeat file for the trader_long watchdog.",
    )
    parser.add_argument(
        "--trader-short-status-path",
        default="data/runtime/trader_short_status.json",
        help="Heartbeat file for the trader_short watchdog.",
    )
    parser.add_argument(
        "--trader-stale-seconds",
        type=int,
        default=600,
        help="Restart a trader_loop if its heartbeat is older than this. Set well above trader-interval-seconds × 2. 0 disables the watchdog.",
    )
    args = parser.parse_args()

    supervisor = ProcessSupervisor(
        SupervisorConfig(
            symbol=args.symbol,
            from_date=args.from_date,
            api_host=args.api_host,
            api_port=args.api_port,
            trader_interval_seconds=args.trader_interval_seconds,
            monitor_tick_seconds=args.monitor_tick_seconds,
            status_path=args.status_path,
            lock_path=args.lock_path,
            log_dir=args.log_dir,
            demo_live=args.demo_live or args.live_execution,
            enable_ai=args.enable_ai,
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
            dry_run=args.dry_run,
            data_monitor_status_path=args.data_monitor_status_path,
            data_monitor_stale_seconds=args.data_monitor_stale_seconds,
            heartbeat_grace_seconds=args.heartbeat_grace_seconds,
            skip_data_monitor=args.skip_data_monitor,
            skip_position_guard=args.skip_position_guard,
            position_guard_tick_seconds=args.position_guard_tick_seconds,
            position_guard_floating_loss_multiplier=args.position_guard_floating_loss_multiplier,
            position_guard_status_path=args.position_guard_status_path,
            position_guard_stale_seconds=args.position_guard_stale_seconds,
            trader_long_status_path=args.trader_long_status_path,
            trader_short_status_path=args.trader_short_status_path,
            trader_stale_seconds=args.trader_stale_seconds,
        )
    )
    if args.once:
        supervisor.run_once()
    else:
        supervisor.run_forever(poll_seconds=args.poll_seconds)


def _child_env(*, demo_live: bool) -> dict[str, str]:
    env = os.environ.copy()
    env["DEMO_LIVE_TRADING"] = "true" if demo_live else "false"
    env["LIVE_TRADING"] = "true" if demo_live else "false"
    env["PYTHONUNBUFFERED"] = "1"
    src = str(Path.cwd() / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src if not existing else os.pathsep.join([src, existing])
    return env


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _terminate_process(process: subprocess.Popen) -> None:
    if os.name == "nt":
        process.terminate()
    else:
        process.send_signal(signal.SIGTERM)


def _command_text(args: list[str]) -> str:
    return " ".join(args)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_lock(path: Path) -> dict[str, object]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _pid_is_running(pid: object) -> bool:
    # Fail-SAFE liveness check: when we cannot prove the pid is GONE we must
    # assume it is still running. Otherwise a second supervisor would steal the
    # singleton lock from a live one, producing duplicate trader stacks (the
    # root cause of the runaway-duplication incident). Return False only when
    # the OS confirms the process no longer exists.
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True  # exists-but-no-permission / uncertain -> assume running
        return True

    try:
        import ctypes

        error_invalid_parameter = 87  # OpenProcess code meaning the pid does not exist
        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            # Only "pid not found" proves the process is gone; access-denied or
            # any other failure means it exists -> assume running.
            return kernel32.GetLastError() != error_invalid_parameter
        exit_code = ctypes.c_ulong()
        try:
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return True  # uncertain -> assume running
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return True  # uncertain -> assume running (never free the lock on error)


if __name__ == "__main__":
    main()
