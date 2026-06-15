"""Watchdog for the live portfolio system.

Launches the four portfolio loops and restarts any that die. This is the single
boot entry point for the system (replaces the retired legacy supervisor):

    python -m xauusd_system.research.portfolio_supervisor

Each child is a normal `python -m ...` process; on death it is relaunched after
a short backoff. Trading args mirror the live config (2% budget, max 2 TF/instr,
broker-side stops). Edit PROCS to change them.
"""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime, timezone

PY = sys.executable

PROCS: dict[str, list[str]] = {
    "data_sync": ["-m", "xauusd_system.research.portfolio_data_sync", "--loop", "300"],
    "trader": ["-m", "xauusd_system.research.portfolio_trader_loop",
               "--execution", "mt5", "--balance", "49500", "--interval-seconds", "600",
               # fixed 0.2%/trade, uncapped count: budget 3.6% / max 18 = the natural
               # max (6 symbols x 3 TF), so the cap never artificially blocks. Max 3/symbol.
               "--total-risk-budget", "0.036", "--max-concurrent", "18", "--max-per-symbol", "3",
               "--state-path", "data/runtime/portfolio_trader_state_live.json",
               "--status-path", "data/runtime/portfolio_trader_status_live.json"],
    "monitor": ["-m", "xauusd_system.research.portfolio_breakout_monitor", "--loop", "300"],
    "dashboard": ["-m", "xauusd_system.research.portfolio_dashboard", "--serve", "8800", "--loop", "120"],
}

CHECK_SECONDS = 15
RESTART_BACKOFF = 5


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def main() -> None:  # pragma: no cover - operational entry point
    procs: dict[str, subprocess.Popen] = {}

    def launch(name: str) -> None:
        procs[name] = subprocess.Popen([PY, *PROCS[name]])
        print(f"[{_now()}] launched {name} pid={procs[name].pid}", flush=True)

    for name in PROCS:
        launch(name)
        time.sleep(1)  # stagger so MT5 init doesn't stampede

    print(f"[{_now()}] portfolio supervisor up ({len(procs)} processes)", flush=True)
    while True:
        time.sleep(CHECK_SECONDS)
        for name, proc in list(procs.items()):
            if proc.poll() is not None:
                print(f"[{_now()}] {name} died (code {proc.returncode}) — restarting in {RESTART_BACKOFF}s",
                      flush=True)
                time.sleep(RESTART_BACKOFF)
                launch(name)


if __name__ == "__main__":  # pragma: no cover
    main()
