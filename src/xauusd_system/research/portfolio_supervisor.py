"""Watchdog for the live portfolio system."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from xauusd_system.research.portfolio_config import load_config
from xauusd_system.research.portfolio_trader_loop import acquire_singleton_lock

_CFG = load_config()

ALERT_PATH = "data/runtime/supervisor_alert.json"


def _alert(name: str, message: str) -> None:
    """Surface a crash-loop give-up OUT OF BAND. A console line nobody is watching is"""
    severity = "critical" if name == "trader" else "warning"
    try:
        p = Path(ALERT_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"process": name, "message": message, "severity": severity,
                                 "at": datetime.now(timezone.utc).isoformat()}, indent=2),
                     encoding="utf-8")
    except OSError:
        pass
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        try:
            data = urllib.parse.urlencode({"chat_id": chat, "text": f"trading-bot: {message}"}).encode()
            urllib.request.urlopen(  # noqa: S310 - fixed Telegram API host
                f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=10)
        except Exception:  # pragma: no cover - alerting must never crash the supervisor
            pass


def _clear_alert() -> None:
    """Remove a stale give-up sentinel on a fresh supervisor start (give-up state is"""
    try:
        Path(ALERT_PATH).unlink(missing_ok=True)
    except OSError:
        pass

PY = sys.executable

PROCS: dict[str, list[str]] = {
    "data_sync": ["-m", "xauusd_system.research.portfolio_data_sync", "--loop", "300"],
    "trader": ["-m", "xauusd_system.research.portfolio_trader_loop",
               "--execution", "mt5", "--balance", "49500", "--interval-seconds", "600",
               "--total-risk-budget", str(_CFG.total_risk_budget),
               "--max-concurrent", str(_CFG.max_concurrent), "--max-per-symbol", str(_CFG.max_per_symbol),
               "--state-path", "data/runtime/portfolio_trader_state_live.json",
               "--status-path", "data/runtime/portfolio_trader_status_live.json"],
    "monitor": ["-m", "xauusd_system.research.portfolio_breakout_monitor", "--loop", "300"],
    "dashboard": ["-m", "xauusd_system.research.portfolio_dashboard", "--serve", "8800", "--loop", "120"],
}

CHECK_SECONDS = 15
RESTART_BACKOFF = 5
CRASH_WINDOW = 180
CRASH_MAX = 5
BACKOFF_CAP = 300


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _wait_for_mt5(timeout_s: int = 180) -> bool:
    """Block until the MT5 terminal is initialized AND connected to the trade server"""
    try:
        import MetaTrader5 as mt5
    except Exception:
        return False
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if mt5.initialize():
                ti, ai = mt5.terminal_info(), mt5.account_info()
                if ti and getattr(ti, "connected", False) and ai is not None:
                    mt5.shutdown()
                    return True
            mt5.shutdown()
        except Exception:
            pass
        time.sleep(3)
    return False


def main() -> None:  # pragma: no cover - operational entry point
    _lock = acquire_singleton_lock("pf_supervisor.lock")  # noqa: F841 - held for process lifetime
    _clear_alert()
    procs: dict[str, subprocess.Popen] = {}

    def launch(name: str) -> None:
        procs[name] = subprocess.Popen([PY, *PROCS[name]])
        print(f"[{_now()}] launched {name} pid={procs[name].pid}", flush=True)

    print(f"[{_now()}] waiting for MT5 terminal to connect before launching...", flush=True)
    if _wait_for_mt5():
        print(f"[{_now()}] MT5 connected — launching stack", flush=True)
    else:
        print(f"[{_now()}] MT5 not ready (timeout) — launching anyway; executor will self-heal", flush=True)

    for name in PROCS:
        launch(name)
        time.sleep(1)

    restarts: dict[str, list[float]] = {name: [] for name in PROCS}
    gave_up: set[str] = set()

    print(f"[{_now()}] portfolio supervisor up ({len(procs)} processes)", flush=True)
    while True:
        time.sleep(CHECK_SECONDS)
        for name, proc in list(procs.items()):
            if name in gave_up or proc.poll() is None:
                continue
            now = time.monotonic()
            recent = restarts[name] = [t for t in restarts[name] if now - t < CRASH_WINDOW]
            if len(recent) >= CRASH_MAX:
                if name == "trader":
                    msg = (f"trader crash-looped {len(recent)}x in {CRASH_WINDOW}s — STILL "
                           f"relaunching at {BACKOFF_CAP}s backoff. INVESTIGATE (book unmanaged between restarts)")
                    print(f"[{_now()}] *** {msg} ***", flush=True)
                    _alert(name, msg)
                    time.sleep(BACKOFF_CAP)
                    recent.append(time.monotonic())
                    launch(name)
                    continue
                gave_up.add(name)
                msg = (f"{name} crash-looped {len(recent)}x in {CRASH_WINDOW}s — GIVING UP, NOT "
                       f"relaunching. MANUAL ATTENTION NEEDED")
                print(f"[{_now()}] *** {msg} ***", flush=True)
                _alert(name, msg)
                continue
            backoff = min(RESTART_BACKOFF * (2 ** len(recent)), BACKOFF_CAP)
            print(f"[{_now()}] {name} died (code {proc.returncode}) — restart #{len(recent) + 1} in {backoff}s",
                  flush=True)
            time.sleep(backoff)
            recent.append(time.monotonic())
            launch(name)


if __name__ == "__main__":  # pragma: no cover
    main()
