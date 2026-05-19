param(
    [string]$ProjectDir = "C:\Trading\xauusd-trading-system"
)

$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $ProjectDir

$runtimeDir = Join-Path $ProjectDir "data\runtime"
$runtimeRiskPath = Join-Path $runtimeDir "risk_config.json"

New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null

$riskConfig = [ordered]@{
    risk = [ordered]@{
        risk_per_trade_pct = 2.0
        position_risk_budget_pcts = @(2.0, 2.0, 1.5, 1.0, 1.0)
        max_total_open_risk_pct = 10.0
        max_total_open_lot_size = 0.05
        max_daily_loss_pct = 8.0
        max_floating_loss_pct = 8.0
        max_open_positions = 5
        max_trades_per_day = 0
        max_trades_per_month = 0
        min_signal_score = 90.0
        live_min_signal_score = 70.0
        max_single_loss_usd = 0.0
        atr_stop_multiplier = 1.5
        take_profit_r_multiple = 1.8
        micro_balance_mode = $false
        micro_balance_stop_distance = 3.0
        reduce_lot_on_high_political_risk = 0.75
        max_lot_size = 0.02
        block_high_impact_news = $true
        block_high_political_risk = $true
        require_protected_positions = $true
        require_demo_account = $false
        session_gate_enabled = $true
        session_blocked_hours_utc = @()
        session_blocked_sell_hours_utc = @(18, 21)
        session_blocked_buy_hours_utc = @()
    }
    risk_mode = "berserk"
}

$riskConfig | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $runtimeRiskPath -Encoding UTF8

Write-Host "Runtime risk policy written to $runtimeRiskPath"
Write-Host "risk_mode=berserk require_demo_account=False max_trades=off sell_session_gate=18,21"
