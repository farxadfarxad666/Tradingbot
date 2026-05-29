param(
    [string]$ProjectDir = "C:\Trading\xauusd-trading-system",
    [string]$Symbol = "GOLD",
    [string]$FromDate = "2021-04-27",
    [int]$TraderIntervalSeconds = 180,
    [int]$MonitorTickSeconds = 30,
    # Deprecated alias kept for old scheduled tasks. Use -LiveExecution.
    [switch]$DemoLive,
    [switch]$LiveExecution,
    [switch]$EnableAi
)

$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $ProjectDir
$env:PYTHONPATH = Join-Path $ProjectDir "src"

$argsList = @(
    "-m", "xauusd_system.supervisor",
    "--symbol", $Symbol,
    "--from-date", $FromDate,
    "--trader-interval-seconds", "$TraderIntervalSeconds",
    "--monitor-tick-seconds", "$MonitorTickSeconds",
    "--live-order-cooldown-seconds", "180",
    "--live-order-reentry-points", "75",
    "--breakeven-at-r", "0.45",
    "--breakeven-buffer-r", "0.03",
    "--lock-at-r", "0.9",
    "--lock-profit-r", "0.25",
    "--trail-start-r", "1.1",
    "--trail-distance-r", "0.5",
    "--partial-close-at-r", "0.5",
    "--partial-close-fraction", "0.5",
    "--basket-breakeven-at-r", "0.2",
    "--basket-lock-at-r", "0.5",
    "--basket-lock-profit-r", "0.05"
)

if ($DemoLive -or $LiveExecution) {
    $argsList += "--live-execution"
}
if ($EnableAi) {
    $argsList += "--enable-ai"
}

& .\.venv\Scripts\python.exe @argsList
