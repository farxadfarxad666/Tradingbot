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

# NOTE (audit M3): in Windows PowerShell 5.1 a native exe's nonzero exit code does NOT
# throw under $ErrorActionPreference='Stop' — only cmdlet errors do. So we MUST check
# $LASTEXITCODE explicitly after pip + pytest, or a failing test suite would be ignored
# and the broken revision started on the LIVE money bot.
& .\.venv\Scripts\python.exe -m pip install -e ".[mt5]"
if ($LASTEXITCODE -ne 0) { throw "pip install failed (exit $LASTEXITCODE) — NOT restarting the live bot" }

& .\.venv\Scripts\python.exe -m pytest tests/ -q
if ($LASTEXITCODE -ne 0) { throw "TESTS FAILED (exit $LASTEXITCODE) — NOT deploying the broken revision to the live bot" }

if ($null -ne $task) {
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Tests green — updated and restarted task: $TaskName"
} else {
    Write-Host "Tests green — updated. Startup task not found, start deploy\windows\start_supervisor.ps1 manually."
}
