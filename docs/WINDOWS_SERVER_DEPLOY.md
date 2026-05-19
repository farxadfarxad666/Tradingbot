# Windows Server Deployment

This project trades through the MetaTrader5 Python package, so use a Windows VPS with an interactive desktop session. A normal Linux VPS is not enough for the live MT5 order path.

## Server requirements

- Windows Server 2019/2022 VPS.
- Python 3.11+ installed and available as `py -3.11`.
- Broker MT5 terminal installed on the server.
- MT5 logged into the target account.
- AutoTrading enabled in MT5.
- The GOLD/XAUUSD symbol visible in Market Watch.
- Project folder, for example `C:\Trading\xauusd-trading-system`.

Keep the dashboard bound to `127.0.0.1` unless you add authentication or a VPN. The current API has no public-login protection.

## Install

Recommended flow is Git over a private repository.

On the development machine:

```powershell
git init
git add .
git commit -m "Initial server-ready trading system"
git branch -M main
git remote add origin https://github.com/YOUR_USER/YOUR_PRIVATE_REPO.git
git push -u origin main
```

Do not commit `.env`, journal SQLite files, runtime logs, raw CSV exports, or backtest artifacts. They are ignored by `.gitignore`.

On the server:

```powershell
mkdir C:\Trading
cd C:\Trading
git clone https://github.com/YOUR_USER/YOUR_PRIVATE_REPO.git xauusd-trading-system
cd C:\Trading\xauusd-trading-system
```

Then run PowerShell:

```powershell
cd C:\Trading\xauusd-trading-system
.\deploy\windows\install.ps1 -ProjectDir "C:\Trading\xauusd-trading-system"
```

Deploy writes one runtime risk policy for the server. Demo and real accounts are not split into separate risk presets.

Edit `.env`:

```text
MT5_PATH=C:\Path\To\terminal64.exe
OPENAI_API_KEY=your_key_if_ai_is_enabled
OPENAI_MODEL=gpt-5.4-mini
LIVE_TRADING=true
```

Check MT5 and tests:

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m xauusd_system.check_mt5_connection
.\.venv\Scripts\python.exe -m pytest tests/test_system.py tests/test_api.py -q
```

## Start trading supervisor

```powershell
.\deploy\windows\start_supervisor.ps1 -ProjectDir "C:\Trading\xauusd-trading-system" -LiveExecution -EnableAi
```

To rewrite the server runtime risk policy without changing code:

```powershell
.\deploy\windows\write_runtime_risk.ps1 -ProjectDir "C:\Trading\xauusd-trading-system"
```

Open dashboard on the server:

```text
http://127.0.0.1:8000/ui
```

Check runtime:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/status"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/supervisor/status"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/deals/analytics?current_only=true"
```

Risk can be changed from the dashboard or API:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/risk-modes"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/risk-balance-policies"
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/risk-balance-policy" -ContentType "application/json" -Body '{"balance":100000,"mode":"normal"}'
```

Supported balance policy buttons are `$200`, `$1,000`, `$100,000`, and `$200,000`, each with `safe`, `normal`, and `berserk`. Account type is not a gate; runtime risk policy, strict bot ownership, SL/TP checks, and live safety guards are the controls.

## Auto-start after reboot

Register a startup task:

```powershell
.\deploy\windows\register_startup_task.ps1 -ProjectDir "C:\Trading\xauusd-trading-system" -LiveExecution -EnableAi
```

After reboot, log into the Windows session, confirm MT5 is open and AutoTrading is on, then check:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/status"
```

Expected:

```text
effective_order_mode = real_mt5
effective_live_order_enabled = True
trader_long/trader_short running = True
```

## Update from Git

Push changes from the development machine:

```powershell
git add .
git commit -m "Update trading system"
git push
```

Pull and restart on the server:

```powershell
cd C:\Trading\xauusd-trading-system
.\deploy\windows\update_from_git.ps1 -ProjectDir "C:\Trading\xauusd-trading-system" -Branch main
```

The update script stops the scheduled task if it exists, pulls the latest code, reinstalls Python dependencies, runs core tests, rewrites the same server runtime risk policy, and starts the task again.

If the supervisor is already running and you only need a process restart after a code update:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/supervisor/restart"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/supervisor/status"
```

## Export Server Trading Data For Analysis

The server journal and MT5 history are the source of truth for live trading analysis. Do not commit live SQLite journals, runtime files, logs, or raw CSV exports to git.

Before reading broker performance, sync MT5 history and use current-only analytics:

```powershell
cd C:\Trading\xauusd-trading-system
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m xauusd_system.mt5_deals --symbol GOLD --days 365
Invoke-RestMethod -Uri "http://127.0.0.1:8000/deals/analytics?current_only=true"
```

`current_only=true` is broker-authoritative for the latest sync. Old journal rows remain as stale audit history; use `current_only=false` only when intentionally investigating old SQLite rows.

On the server, sync recent MT5 bot deals into the journal and create a snapshot zip:

```powershell
cd C:\Trading\xauusd-trading-system
.\deploy\windows\export_server_data_snapshot.ps1 -ProjectDir "C:\Trading\xauusd-trading-system" -Symbol GOLD -Days 120 -IncludeRaw
```

The snapshot is written under:

```text
data/server_snapshots/
```

Copy that zip to the development machine when local analysis needs to use the same trading data as the server. Keep the server as the owner of live data; git is only for code, docs, and non-live examples.

## Logs

Supervisor and child logs are under:

```text
data/runtime/logs/
```

Runtime status files:

```text
data/runtime/supervisor_status.json
data/runtime/data_monitor_status.json
```
