param(
    [string]$ProjectDir = "C:\Dev\Tradingbot",
    [string]$TaskName = "XAUUSD Trading Supervisor",
    [string]$Branch = "main"
)

$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $ProjectDir

$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -ne $task) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
}

git fetch --all --prune
git checkout $Branch
git pull --ff-only origin $Branch

& .\.venv\Scripts\python.exe -m pip install -e ".[mt5]"
& .\.venv\Scripts\python.exe -m pytest tests/ -q

if ($null -ne $task) {
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Updated and restarted task: $TaskName"
} else {
    Write-Host "Updated. Startup task not found, start deploy\windows\start_supervisor.ps1 manually."
}
