"""Out-of-process supervisor restart helper.

The dashboard's `/supervisor/restart` endpoint spawns this script as a
detached process. The script then kills the current supervisor + every
child service, clears the lock file, and respawns the supervisor with
the same CLI arguments it was started with (recovered from
`data/runtime/supervisor_status.json`).

Running this out-of-process keeps the API alive long enough to return a
202 to the caller, and survives killing its own parent because the
spawned process is detached on Windows.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


_STATUS_PATH = Path("data/runtime/supervisor_status.json")
_LOCK_PATH = Path("data/runtime/supervisor.lock")
_LOG_DIR = Path("data/runtime/logs")
_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000


def _wait_until_dead(pid: int, timeout: float = 5.0) -> bool:
    import ctypes

    if os.name != "nt":
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except OSError:
                return True
            time.sleep(0.2)
        return False

    kernel32 = ctypes.windll.kernel32
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    deadline = time.time() + timeout
    while time.time() < deadline:
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return True
        exit_code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        kernel32.CloseHandle(handle)
        if not ok or exit_code.value != STILL_ACTIVE:
            return True
        time.sleep(0.2)
    return False


def _kill_pid(pid: int) -> str:
    """Force-kill a pid. Windows-correct: taskkill is authoritative.

    Earlier versions used `os.kill(pid, 0)` as a liveness probe before
    taskkill, but on Windows signal 0 is undefined and the call either
    no-ops or raises EINVAL regardless of whether the process exists, so
    the probe wrongly reported "already_dead" while the process kept
    holding port 8000. Now we always invoke taskkill /F and infer state
    from its return code + stderr.
    """
    if os.name == "nt":
        result = subprocess.run(
            ["taskkill", "/F", "/PID", str(pid)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return "killed" if _wait_until_dead(pid) else "still_alive"
        combined = (result.stderr or "") + (result.stdout or "")
        if "128" in str(result.returncode) or "not found" in combined.lower() or "не найден" in combined.lower():
            return "already_dead"
        return f"taskkill_failed:rc={result.returncode}"
    try:
        os.kill(pid, 9)
    except ProcessLookupError:
        return "already_dead"
    except OSError as exc:
        return f"kill_error:{type(exc).__name__}:{exc.errno}"
    return "killed" if _wait_until_dead(pid) else "still_alive"


def _read_status() -> dict:
    if not _STATUS_PATH.exists():
        return {}
    try:
        return json.loads(_STATUS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _read_lock_pid() -> int | None:
    if not _LOCK_PATH.exists():
        return None
    try:
        return int(json.loads(_LOCK_PATH.read_text(encoding="utf-8")).get("pid"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def _spawn_supervisor(args: list[str]) -> int:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = (_LOG_DIR / "supervisor.out.log").open("a", encoding="utf-8")
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    src = str(Path("src").resolve())
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src if not existing else os.pathsep.join([src, existing])
    flags = 0
    if os.name == "nt":
        flags = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW
    process = subprocess.Popen(
        args,
        cwd=str(Path.cwd()),
        env=env,
        stdout=out,
        stderr=subprocess.STDOUT,
        creationflags=flags,
        close_fds=True,
    )
    return process.pid


def _canonical_python() -> str:
    """Resolve the project venv interpreter so a respawn never drifts onto a
    system Python. Running the stack under two different interpreters was the
    mechanism behind duplicate supervisor/trader sets. Falls back to the
    current interpreter when no venv is found."""
    base = Path.cwd()
    for candidate in (base / ".venv" / "Scripts" / "python.exe", base / ".venv" / "bin" / "python"):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def _supervisor_args_from_config(config: dict) -> list[str]:
    args: list[str] = [_canonical_python(), "-m", "xauusd_system.supervisor"]

    def _append(name: str, value, default=None) -> None:
        if value is None or value == default:
            return
        args.extend([name, str(value)])

    _append("--symbol", config.get("symbol"), "GOLD")
    _append("--from-date", config.get("from_date"), "2021-04-27")
    _append("--api-host", config.get("api_host"), "127.0.0.1")
    _append("--api-port", config.get("api_port"), 8000)
    _append("--trader-interval-seconds", config.get("trader_interval_seconds"), 60)
    _append("--monitor-tick-seconds", config.get("monitor_tick_seconds"), 30)
    _append("--live-order-cooldown-seconds", config.get("live_order_cooldown_seconds"), 300)
    _append("--live-order-reentry-points", config.get("live_order_reentry_points"), 100.0)
    _append("--data-monitor-stale-seconds", config.get("data_monitor_stale_seconds"), 180)
    _append("--heartbeat-grace-seconds", config.get("heartbeat_grace_seconds"), 90)
    if config.get("demo_live") or config.get("live_execution"):
        args.append("--live-execution")
    if config.get("enable_ai"):
        args.append("--enable-ai")
    return args


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay-seconds", type=float, default=1.5)
    parser.add_argument("--respawn", action="store_true", default=True)
    cli = parser.parse_args()

    print(f"supervisor_restart=started delay={cli.delay_seconds}", flush=True)
    time.sleep(cli.delay_seconds)

    status = _read_status()
    services = status.get("services", {}) if isinstance(status, dict) else {}
    config = status.get("config", {}) if isinstance(status, dict) else {}

    child_pids: list[tuple[str, int]] = []
    for name, svc in services.items():
        pid = svc.get("pid") if isinstance(svc, dict) else None
        if isinstance(pid, int) and pid > 0:
            child_pids.append((name, pid))

    supervisor_pid = _read_lock_pid()

    results: dict[str, str] = {}
    for name, pid in child_pids:
        results[f"{name}({pid})"] = _kill_pid(pid)
    if supervisor_pid is not None:
        results[f"supervisor({supervisor_pid})"] = _kill_pid(supervisor_pid)

    if _LOCK_PATH.exists():
        try:
            _LOCK_PATH.unlink()
            results["lock"] = "removed"
        except OSError as exc:
            results["lock"] = f"remove_failed:{exc.errno}"

    print(f"supervisor_restart=killed results={results}", flush=True)

    if cli.respawn:
        time.sleep(1.0)
        args = _supervisor_args_from_config(config)
        new_pid = _spawn_supervisor(args)
        print(f"supervisor_restart=respawned pid={new_pid} args={' '.join(args[2:])}", flush=True)


if __name__ == "__main__":
    main()
