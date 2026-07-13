# Portfolio Swing Trading System

Trend-following swing portfolio on MT5, trading real money on a prop account.
One validated edge — breakout-in-trend with a wide ATR trailing stop — run across
multiple uncorrelated instruments and timeframes from a single supervised process stack.

Instruments (operator-configurable): **GOLD, BTCUSD, NATGAS, JP225**.
All bot orders carry magic `770001`; anything else on the account is ignored.

## Architecture

```
XAUUSD Trading Supervisor (Windows scheduled task, at logon)
└── python -m xauusd_system.research.portfolio_supervisor
    ├── portfolio_data_sync      # MT5 -> Postgres M15/D1 upsert, every 300s + freshness heartbeat
    ├── portfolio_trader_loop    # THE live trader (--execution mt5), 600s full cycle + 30s equity guard
    ├── portfolio_breakout_monitor  # breakout proximity report, every 300s
    └── portfolio_dashboard      # HTTP dashboard on :8800, rebuilt every 120s

XAUUSD Watchdog (scheduled task, every 3 min)
└── relaunches a GONE supervisor; alerts (sentinel file) on a stale trader heartbeat — never auto-kills
```

Data flow: MT5 terminal → `portfolio_data_sync` → Postgres `market.ohlc` →
`portfolio_trader_loop` (signals, sizing, kill-switches) → `portfolio_mt5_executor`
(the ONLY module that touches real money) → MT5. State/heartbeat land in
`data/runtime/*.json`; the dashboard reads those plus its own MT5 snapshot.

Key modules (`src/xauusd_system/research/`):

| Module | Role |
|---|---|
| `daily_swing.py` | The edge: breakout + ADX + EMA trend gate, ATR trail; backtest (`run_daily_swing`) and live signal (`latest_entry_signal`) share the same logic |
| `swing_ensemble.py` | Brick library — the same trend-follower on D1/H4/H2 timeframes |
| `portfolio.py` | Portfolio layer: `PORTFOLIO_LIBRARY` (+H1 confirm brick), regime filter, H1 hierarchy, conviction sizing, cost model, `instrument_trades` / `simulate_portfolio` |
| `portfolio_trader_loop.py` | Live trader: entries/trailing, bot-scoped equity, kill-switches, reconcile + orphan adoption, singleton lock |
| `portfolio_mt5_executor.py` | Real-money order path: open/close/modify with requote retry, partial-fill verification, magic-scoped P&L, `MT5Down` fault type |
| `portfolio_config.py` | Runtime config single source of truth (see Configuration) |
| `portfolio_dashboard.py` | Live page, `/backtest` report, `/settings` operator form |
| `db.py` | Postgres access (`market` schema), `DATABASE_URL` from env/.env |

## Strategy

- Resample M15 → bricks: D1 / H4 / H2 (breakout lookbacks 10/12/20, trail 5×ATR,
  ADX gates 18/18/25) + an H1 brick (lookback 24, ADX 25).
- Enter when the bar close breaks the N-bar extreme in the direction of the
  EMA20/EMA50 trend and ADX confirms; protect with a 2×ATR stop; trail 5×ATR from the peak.
- Daily EMA50/200 regime filter: longs only in a bull regime, shorts only in a bear regime.
- Hierarchy: H1 entries are taken ONLY while a senior brick (D1/H4/H2) is already open
  in the same direction — H1 reinforces an aligned trend instead of trading noise.
- Conviction sizing (operator toggle): size by multi-timeframe alignment, risk-neutral on average.
- Exits are trailing-stop only; profit lives in the rare large swings — the system is
  deliberately low-frequency and stays flat in chop.

## Risk & safety

- Per-trade risk % of the bot's notional; hard cap on TOTAL open risk (`total_risk_budget`),
  concurrency caps (total and per-symbol).
- Kill-switches: daily loss (measured on EQUITY vs day-start equity, 30s guard between
  cycles) and total drawdown; in `prop_mode` the prop firm's daily/max-DD limits override,
  with `static` (from start) or `trailing` (from peak) measurement. De-risk near the floor
  (operator toggle) cuts size as drawdown approaches the prop limit.
- Bot-scoped accounting: balance/equity = configured notional + the bot's OWN magic-770001
  realized + floating P&L — manual trading on the same account never moves the bot's risk.
- Every position has a broker-side stop; a bot crash leaves protected positions.
- Broker reconcile every cycle: broker-closed legs are booked at real fill prices; orphan
  magic-770001 legs are re-adopted. An MT5 disconnect raises `MT5Down` and is NEVER
  treated as a flat book.
- Data freshness gates: a stale global feed or a single dead symbol feed blocks new
  entries/trailing for the affected scope (broker stop + reconcile keep protecting).
- Singleton locks prevent a second live trader/supervisor; the supervisor restarts crashed
  children with backoff and never gives up on the trader; the external watchdog restarts a
  gone supervisor.

## Configuration

Single source of truth: `data/runtime/portfolio_config.json`
(managed by `portfolio_config.py` — atomic writes, every field clamped to a sane range on
load AND save). Edit from the dashboard `/settings` form; the live trader hot-reloads it
every cycle and every 30s guard tick — no restart needed.

Operator-controlled: per-trade risk %, concurrency caps, kill-switch limits, bot notional
(`bot_start_capital`), instrument set, conviction sizing + cap, swap modelling toggle,
de-risk toggle/floor/multiplier, prop mode (account size, DD type, daily/max DD %).

Secrets via environment or `.env` (git-ignored): `DATABASE_URL` (Postgres),
optional `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` for supervisor alerts.

## Running

Everything (recommended — this is what the scheduled task runs):

```powershell
cd C:\Dev\Tradingbot
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m xauusd_system.research.portfolio_supervisor
```

Dashboard: `http://127.0.0.1:8800` (live book, backtest report at `/backtest`,
operator settings at `/settings`).

Individual pieces:

```powershell
# data sync only
.venv\Scripts\python.exe -m xauusd_system.research.portfolio_data_sync --loop 300

# live trader (real orders!) — normally started by the supervisor with args seeded from config
.venv\Scripts\python.exe -m xauusd_system.research.portfolio_trader_loop --execution mt5 --interval-seconds 600

# paper trader (no broker, sim balance)
.venv\Scripts\python.exe -m xauusd_system.research.portfolio_trader_loop --interval-seconds 600
```

## Deployment (Windows Server)

`deploy/windows/`:

| Script | Purpose |
|---|---|
| `install.ps1` | venv + deps + `.env` template |
| `register_tasks.ps1` | registers both scheduled tasks: **XAUUSD Trading Supervisor** (at logon, auto-restart) and **XAUUSD Watchdog** (every 3 min), hidden via `run_hidden.vbs` |
| `start_supervisor.ps1` | what the supervisor task runs |
| `watchdog.ps1` | relaunch a gone supervisor / alert on a hung trader |
| `update_from_git.ps1` | stop task → `git pull --ff-only` → pip install → **pytest gate** → restart (refuses to restart on red tests) |

See `docs/WINDOWS_SERVER_DEPLOY.md` for the full procedure.

## Research / backtest CLIs

```powershell
$env:PYTHONPATH = "src"

# portfolio walk-forward (honest: rolling train/validate/test grid over trail & ADX)
.venv\Scripts\python.exe -m xauusd_system.research.portfolio_walkforward

# per-brick walk-forwards / reports live in daily_swing.py and swing_ensemble.py
# the dashboard /backtest page is built by portfolio_backtest_report.py
```

Validation protocol (learned the hard way): any strategy change must be validated through
the production pipeline — `portfolio.instrument_trades` + `simulate_portfolio` — never
through a standalone harness, and with realistic transaction costs. See
`portfolio.py` `RISK_SIZING_PROVENANCE` for the honest-numbers caveats: the 2022-2026 DB
window is a favorable trend regime; forward expectation is far below the displayed backtest.

## Storage

| Where | What |
|---|---|
| Postgres `market` schema | `ohlc` (M15/D1 price history — the trader's only price source), `instruments`, `trades` (bot's closed trades), `backtests` |
| `data/runtime/portfolio_config.json` | operator config (see Configuration) |
| `data/runtime/portfolio_trader_state_live.json` | live positions/tickets/stops, balance/peak, day baselines, kill latches (`.***-bak` archives from previous accounts) |
| `data/runtime/portfolio_trader_status_live.json` | heartbeat the watchdog checks |
| `data/runtime/portfolio_sync_status.json` | data-sync freshness + per-symbol fingerprints |
| `data/runtime/supervisor_alert.json` | alert sentinel → red dashboard banner |
| `artifacts/` | walk-forward and research reports |

## Tests

```powershell
cd C:\Dev\Tradingbot
.venv\Scripts\python.exe -m pytest tests -q
```

The deploy script (`update_from_git.ps1`) will not restart the live bot on a red suite.

## Design rules

- Signals, sizing and kill-switches share ONE implementation between backtest and live
  wherever possible; where they can't, the copies cross-reference each other in comments.
- The executor (`portfolio_mt5_executor.py`) is the only module allowed to touch real money.
- Fail-safe direction: on ambiguity (disconnect, stale data, missing baseline) the system
  stops entering — it never assumes flat, never zeroes a loss, never loosens a limit.
- The broker's book is the truth; local state is a cache that reconciles to it.
