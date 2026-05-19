param(
    [string]$ProjectDir = "C:\Trading\xauusd-trading-system",
    [string]$TaskName = "XAUUSD Trading Supervisor",
    # Deprecated alias kept for old commands. Use -LiveExecution.
    [switch]$DemoLive,
    [switch]$LiveExecution,
    [switch]$EnableAi
)

$ErrorActionPreference = "Stop"

$scriptPath = Join-Path $ProjectDir "deploy\windows\start_supervisor.ps1"
$arguments = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", "`"$scriptPath`"",
    "-ProjectDir", "`"$ProjectDir`""
)

if ($DemoLive -or $LiveExecution) {
    $arguments += "-LiveExecution"
}
if ($EnableAi) {
    $arguments += "-EnableAi"
}

$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument ($arguments -join " ")
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 10 -RestartInterval (New-TimeSpan -Minutes 1)
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Highest

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null

Write-Host "Registered startup task: $TaskName"
