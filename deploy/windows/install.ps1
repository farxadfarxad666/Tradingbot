param(
    [string]$ProjectDir = "C:\Trading\xauusd-trading-system"
)

$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $ProjectDir

if (-not (Test-Path ".venv")) {
    py -3.11 -m venv .venv
}

& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -e ".[mt5,ai]"

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
}

New-Item -ItemType Directory -Force -Path "data\runtime\logs" | Out-Null

& .\deploy\windows\write_runtime_risk.ps1 -ProjectDir $ProjectDir

Write-Host "Installed. Edit $ProjectDir\.env, then run deploy\windows\start_supervisor.ps1"
