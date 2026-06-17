"""Watchdog for the live portfolio system.

Launches the four portfolio loops and restarts any that die. This is the single
boot entry point for the system (replaces the retired legacy supervisor):

    python -m xauusd_system.research.portfolio_supervisor

Each child is a normal `python -m ...` process; on death it is relaunched after
a short backoff. Trading args are sourced from portfolio.py (0.40%/trade -> 7.2%
budget, max 3 TF/instr, broker-side stops). Edit PER_TRADE_RISK_PCT / the caps
in portfolio.py to change sizing — the supervisor derives its flags from them.
"""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime, timezone

from xauusd_system.research.portfolio import MAX_CONCURRENT, MAX_PER_SYMBOL, TOTAL_RISK_BUDGET
from xauusd_system.research.portfolio_trader_loop import acquire_singleton_lock

PY = sys.executable

# Live sizing/exposure is sourced from portfolio.py (PER_TRADE_RISK_PCT +
# RISK_SIZING_PROVENANCE) so the running config can't drift from its rationale:
# per-trade 0.40% x 18 concurrent = 7.2% total budget. See RISK_SIZING_PROVENANCE.
PROCS: dict[str, list[str]] = {
    "data_sync": ["-m", "xauusd_system.research.portfolio_data_sync", "--loop", "300"],
    "trader": ["-m", "xauusd_system.research.portfolio_trader_loop",
               "--execution", "mt5", "--balance", "49500", "--interval-seconds", "600",
               "--total-risk-budget", str(TOTAL_RISK_BUDGET),
               "--max-concurrent", str(MAX_CONCURRENT), "--max-per-symbol", str(MAX_PER_SYMBOL),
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
    _lock = acquire_singleton_lock("pf_supervisor.lock")  # noqa: F841 - held for process lifetime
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
