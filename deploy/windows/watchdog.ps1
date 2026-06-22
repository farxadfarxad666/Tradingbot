param(
    [string]$ProjectDir = "C:\Dev\Tradingbot",
    [int]$StaleMinutes = 15
)

# External watchdog for the live portfolio supervisor.
#
# The supervisor restarts its OWN children, and the "XAUUSD Trading Supervisor"
# scheduled task restarts the supervisor on a clean crash. This watchdog closes the
# remaining gaps: (a) the supervisor process is GONE (killed / crash past the task's
# restart count) -> relaunch it; (b) the supervisor is ALIVE but the trader heartbeat
# has gone stale (a hang) -> raise an out-of-band alert for a human (we do NOT auto-kill
# a live trader holding real positions). The supervisor's own singleton lock makes the
# relaunch idempotent, so a race can't create a second live stack.
#
# Intended to run every few minutes via the "XAUUSD Watchdog" scheduled task.

$ErrorActionPreference = "Continue"

$sup = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match 'portfolio_supervisor' }

if ($sup) {
    # Supervisor alive - sanity-check the trader heartbeat for a HANG.
    $statusFile = Join-Path $ProjectDir "data\runtime\portfolio_trader_status_live.json"
    $alertFile  = Join-Path $ProjectDir "data\runtime\supervisor_alert.json"
    if (Test-Path $statusFile) {
        try {
            $upd = (Get-Content $statusFile -Raw | ConvertFrom-Json).updated_at
            $age = ((Get-Date).ToUniversalTime() - [datetime]::Parse($upd).ToUniversalTime()).TotalMinutes
            if ($age -gt $StaleMinutes) {
                $payload = @{
                    process  = "watchdog"
                    severity = "critical"
                    message  = "supervisor alive but trader heartbeat stale $([int]$age)min - possible hang, check manually"
                    at       = (Get-Date).ToUniversalTime().ToString("o")
                }
                $payload | ConvertTo-Json | Set-Content -Path $alertFile -Encoding utf8
                Write-Host "[watchdog] HANG suspected: heartbeat ${age}min stale - alert written"
            } else {
                Write-Host "[watchdog] healthy: supervisor up, heartbeat $([int]$age)min"
            }
        } catch {
            Write-Host "[watchdog] supervisor up; could not read heartbeat: $($_.Exception.Message)"
        }
    }
    return
}

# Supervisor is GONE -> relaunch. The singleton lock dedupes if this races a recovery.
Write-Host "[watchdog] supervisor NOT running - relaunching"
$env:PYTHONPATH = Join-Path $ProjectDir "src"
Start-Process -FilePath (Join-Path $ProjectDir ".venv\Scripts\python.exe") `
    -ArgumentList "-m", "xauusd_system.research.portfolio_supervisor" `
    -WorkingDirectory $ProjectDir -WindowStyle Hidden
Write-Host "[watchdog] relaunched supervisor"
