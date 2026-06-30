"""Watchdog for the live portfolio system.

Launches the four portfolio loops and restarts any that die. This is the single
boot entry point for the system (replaces the retired legacy supervisor):

    python -m xauusd_system.research.portfolio_supervisor

Each child is a normal `python -m ...` process; on death it is relaunched after
a short backoff. Trading args (per-trade size, total budget, max TF/instrument,
broker-side stops) are DERIVED from portfolio.py — see PER_TRADE_RISK_PCT /
MAX_CONCURRENT / MAX_PER_SYMBOL / TOTAL_RISK_BUDGET and RISK_SIZING_PROVENANCE
for the live numbers and the rationale. Edit those constants to change sizing;
the supervisor reads them, so this file never hardcodes a size (no drift).
"""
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

# Cold-start sizing args come from the operator config (single source of truth); the
# trader ALSO reloads the config every cycle, so a dashboard edit applies live without
# a restart — these CLI values just seed the first cycle.
_CFG = load_config()

ALERT_PATH = "data/runtime/supervisor_alert.json"


def _alert(name: str, message: str) -> None:
    """Surface a crash-loop give-up OUT OF BAND. A console line nobody is watching is
    not enough when a give-up on `trader` leaves a LIVE book protected only by broker
    stops (no floating-equity kill-switch, no trailing). Writes a sentinel file the
    dashboard can render as a red banner, and best-effort pushes to Telegram if
    TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are set (stdlib only — silent no-op if not)."""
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
            data = urllib.parse.urlencode({"chat_id": chat, "text": f"⚠ trading-bot: {message}"}).encode()
            urllib.request.urlopen(  # noqa: S310 - fixed Telegram API host
                f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=10)
        except Exception:  # pragma: no cover - alerting must never crash the supervisor
            pass


def _clear_alert() -> None:
    """Remove a stale give-up sentinel on a fresh supervisor start (give-up state is
    in-memory, so a new run starts clean)."""
    try:
        Path(ALERT_PATH).unlink(missing_ok=True)
    except OSError:
        pass

PY = sys.executable

# Live sizing/exposure is sourced from portfolio.py (PER_TRADE_RISK_PCT +
# RISK_SIZING_PROVENANCE) so the running config can't drift from its rationale.
# Current constants: per-trade 0.80% x 18 concurrent = 14.4% nominal total budget
# (real peak ~12.8% gross at 4 symbols x 4 TF). These numbers live in portfolio.py
# — the source of truth; if they ever disagree with this comment, trust the code.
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
CRASH_WINDOW = 180     # seconds: window over which restarts are counted
CRASH_MAX = 5          # if a child dies this many times in CRASH_WINDOW, stop relaunching it
BACKOFF_CAP = 300      # max exponential backoff between restarts (s)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _wait_for_mt5(timeout_s: int = 180) -> bool:
    """Block until the MT5 terminal is initialized AND connected to the trade server
    (or timeout). The autostart launches this whole stack at boot, often BEFORE the
    terminal finishes logging in — without this gate the trader's first cycle ran
    against a not-yet-connected terminal, cached a dead session, and went blind to its
    own open position (audit C2/H1, observed live 2026-06-30). Best-effort: on timeout
    we launch anyway (the executor now self-heals a dead session) but the gate avoids
    the race in the first place. Holds no session (shuts down after the probe)."""
    try:
        import MetaTrader5 as mt5  # lazy: absent in dev/test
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
    _clear_alert()  # fresh run starts with no stale give-up sentinel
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
        time.sleep(1)  # stagger so MT5 init doesn't stampede

    restarts: dict[str, list[float]] = {name: [] for name in PROCS}  # recent restart times
    gave_up: set[str] = set()

    print(f"[{_now()}] portfolio supervisor up ({len(procs)} processes)", flush=True)
    while True:
        time.sleep(CHECK_SECONDS)
        for name, proc in list(procs.items()):
            if name in gave_up or proc.poll() is None:
                continue
            now = time.monotonic()
            recent = restarts[name] = [t for t in restarts[name] if now - t < CRASH_WINDOW]
            # crash-loop guard: a child dying repeatedly (e.g. lock held by a stale
            # process, bad config) must NOT hot-restart forever silently — give up and
            # shout so a human looks, instead of leaving the bot down behind a healthy
            # poll() that keeps relaunching into immediate exit.
            if len(recent) >= CRASH_MAX:
                if name == "trader":
                    # NEVER permanently give up on the LIVE trader (audit H6): a gave-up
                    # trader leaves the book unmanaged (no trailing, no equity kill-switch),
                    # and the external watchdog only relaunches a GONE supervisor — not a
                    # gave-up child. Keep relaunching at the capped backoff and alert so a
                    # human investigates while the bot stays self-managing.
                    msg = (f"trader crash-looped {len(recent)}x in {CRASH_WINDOW}s — STILL "
                           f"relaunching at {BACKOFF_CAP}s backoff. INVESTIGATE (book unmanaged between restarts)")
                    print(f"[{_now()}] *** {msg} ***", flush=True)
                    _alert(name, msg)  # ≤ once / BACKOFF_CAP — sentinel + best-effort push
                    time.sleep(BACKOFF_CAP)
                    recent.append(time.monotonic())
                    launch(name)
                    continue
                gave_up.add(name)
                msg = (f"{name} crash-looped {len(recent)}x in {CRASH_WINDOW}s — GIVING UP, NOT "
                       f"relaunching. MANUAL ATTENTION NEEDED")
                print(f"[{_now()}] *** {msg} ***", flush=True)
                _alert(name, msg)  # sentinel file + best-effort push — don't rely on stdout
                continue
            backoff = min(RESTART_BACKOFF * (2 ** len(recent)), BACKOFF_CAP)  # exponential
            print(f"[{_now()}] {name} died (code {proc.returncode}) — restart #{len(recent) + 1} in {backoff}s",
                  flush=True)
            time.sleep(backoff)
            recent.append(time.monotonic())
            launch(name)


if __name__ == "__main__":  # pragma: no cover
    main()
