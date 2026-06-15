param(
    [string]$ProjectDir = "C:\Dev\Tradingbot"
)

$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $ProjectDir
$env:PYTHONPATH = Join-Path $ProjectDir "src"

# Single boot entry for the live portfolio system. The supervisor launches and
# restarts the four loops (data sync, trader, breakout monitor, dashboard).
# Trading args are configured inside portfolio_supervisor.py (PROCS).
& .\.venv\Scripts\python.exe -m xauusd_system.research.portfolio_supervisor
