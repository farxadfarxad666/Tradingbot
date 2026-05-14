param(
    [string]$ProjectDir = "C:\Trading\xauusd-trading-system",
    [string]$Symbol = "GOLD",
    [int]$Days = 120,
    [string]$OutputDir = "",
    [switch]$IncludeRaw,
    [switch]$IncludeLogs
)

$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $ProjectDir

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $ProjectDir "data\server_snapshots"
}

$python = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $python = "python"
}

$env:PYTHONPATH = Join-Path $ProjectDir "src"
$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$snapshotName = "server-data-$timestamp"
$snapshotDir = Join-Path $OutputDir $snapshotName
$runtimeOut = Join-Path $snapshotDir "runtime"
$journalOut = Join-Path $snapshotDir "journal"
$rawOut = Join-Path $snapshotDir "raw"
$logsOut = Join-Path $snapshotDir "logs"

New-Item -ItemType Directory -Force -Path $snapshotDir, $runtimeOut, $journalOut | Out-Null

Write-Host "Syncing MT5 bot deals into server journal..."
& $python -m xauusd_system.mt5_deals --symbol $Symbol --days $Days

$journalPath = Join-Path $ProjectDir "data\journal\trades.sqlite3"
if (Test-Path -LiteralPath $journalPath) {
    Write-Host "Creating consistent SQLite journal backup..."
    & $python -m xauusd_system.journal_backup --source $journalPath --backup-dir $journalOut --keep-days 9999
} else {
    Write-Host "Journal not found: $journalPath"
}

$runtimeFiles = @(
    "data\runtime\risk_config.json",
    "data\runtime\supervisor_status.json",
    "data\runtime\data_monitor_status.json",
    "data\runtime\runtime_alerts.json"
)
foreach ($relative in $runtimeFiles) {
    $source = Join-Path $ProjectDir $relative
    if (Test-Path -LiteralPath $source) {
        Copy-Item -LiteralPath $source -Destination $runtimeOut -Force
    }
}

if ($IncludeRaw) {
    $rawDir = Join-Path $ProjectDir "data\raw"
    if (Test-Path -LiteralPath $rawDir) {
        New-Item -ItemType Directory -Force -Path $rawOut | Out-Null
        Copy-Item -Path (Join-Path $rawDir "*.csv") -Destination $rawOut -Force -ErrorAction SilentlyContinue
    }
}

if ($IncludeLogs) {
    $logsDir = Join-Path $ProjectDir "data\runtime\logs"
    if (Test-Path -LiteralPath $logsDir) {
        New-Item -ItemType Directory -Force -Path $logsOut | Out-Null
        Copy-Item -Path (Join-Path $logsDir "*.log") -Destination $logsOut -Force -ErrorAction SilentlyContinue
    }
}

$manifest = [ordered]@{
    created_at = (Get-Date).ToUniversalTime().ToString("o")
    project_dir = $ProjectDir
    symbol = $Symbol
    mt5_history_days = $Days
    include_raw = [bool]$IncludeRaw
    include_logs = [bool]$IncludeLogs
    journal_backup_dir = "journal"
    runtime_dir = "runtime"
}
$manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $snapshotDir "manifest.json") -Encoding UTF8

$zipPath = "$snapshotDir.zip"
if (Test-Path -LiteralPath $zipPath) {
    Remove-Item -LiteralPath $zipPath -Force
}
Compress-Archive -Path (Join-Path $snapshotDir "*") -DestinationPath $zipPath -Force

Write-Host "Server data snapshot written:"
Write-Host $zipPath
