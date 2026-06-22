param(
    [string]$ProjectDir = "C:\Dev\Tradingbot"
)

# Register BOTH autostart scheduled tasks for the live portfolio bot, launched
# HIDDEN (no PowerShell/console window ever flashes on screen). Each task runs
# wscript.exe run_hidden.vbs "<powershell command>", and run_hidden.vbs starts the
# command with SW_HIDE so nothing is visible. Both tasks run /IT Interactive in the
# logged-on user's session because the MT5 terminal lives there.
#
#   - "XAUUSD Trading Supervisor": AtLogOn, auto-restart 10x, no time limit.
#   - "XAUUSD Watchdog": every 3 min, relaunches a dead supervisor / alerts on a hang.
#
# Re-run any time to (re)apply. Requires an elevated PowerShell.

$ErrorActionPreference = "Stop"

$vbs       = Join-Path $ProjectDir "deploy\windows\run_hidden.vbs"
$startPs   = Join-Path $ProjectDir "deploy\windows\start_supervisor.ps1"
$watchPs   = Join-Path $ProjectDir "deploy\windows\watchdog.ps1"
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Highest

function Hidden-Action([string]$psScript) {
    $cmd = "powershell -NoProfile -ExecutionPolicy Bypass -File $psScript -ProjectDir $ProjectDir"
    return New-ScheduledTaskAction -Execute "wscript.exe" -Argument "`"$vbs`" `"$cmd`""
}

# --- Supervisor: launch at logon, restart on crash, run forever ---
$supSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RestartCount 10 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName "XAUUSD Trading Supervisor" `
    -Action (Hidden-Action $startPs) -Trigger (New-ScheduledTaskTrigger -AtLogOn) `
    -Settings $supSettings -Principal $principal -Force | Out-Null
Write-Host "registered: XAUUSD Trading Supervisor (AtLogOn, hidden)"

# --- Watchdog: every 3 min, indefinitely ---
$wdTrigger  = New-ScheduledTaskTrigger -Once -At (Get-Date) `
    -RepetitionInterval (New-TimeSpan -Minutes 3) -RepetitionDuration ([TimeSpan]::FromDays(3650))
$wdSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "XAUUSD Watchdog" `
    -Action (Hidden-Action $watchPs) -Trigger $wdTrigger `
    -Settings $wdSettings -Principal $principal -Force | Out-Null
Write-Host "registered: XAUUSD Watchdog (every 3 min, hidden)"
