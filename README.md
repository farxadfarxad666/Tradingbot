# XAUUSD Trading System

Multi-agent architecture for XAUUSD/GOLD on XM MT5.

Current scope:

- Technical agent.
- Fundamental agent.
- Political/geopolitical risk agent.
- AI technical agent.
- AI fundamental agent.
- AI macro-political/news agent.
- Persistent trading knowledge base from local study notes.
- Signal aggregator.
- Risk engine.
- Execution engine with guarded MT5 live-order path through `trader_loop`.
- FastAPI agent server.
- MT5 connector wrapper for account snapshots, positions, order send, and history reconciliation.

Default direct API analysis is non-ordering. Real orders are sent only by the supervised trader loops when live execution is explicitly enabled and every risk gate passes.

## CLI Run

```powershell
cd "C:\Users\farhad.sultanov\Desktop\Tradind agent\xauusd-trading-system"
$env:PYTHONPATH="src"
python -m xauusd_system.main
```

## API Run

```powershell
cd "C:\Users\farhad.sultanov\Desktop\Tradind agent\xauusd-trading-system"
$env:PYTHONPATH="src"
python -m uvicorn xauusd_system.api.server:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

Useful endpoints:

```text
GET  /health
GET  /status
GET  /journal/latest
GET  /dashboard
GET  /entry-conditions
GET  /deals/analytics
GET  /risk-modes
GET  /risk-balance-policies
GET  /supervisor/status
GET  /calendar/upcoming
POST /calendar/import
POST /data/refresh
POST /analyze
POST /risk-check
POST /trader/decide
POST /political-override
POST /risk-config
POST /risk-mode
POST /risk-balance-policy
POST /mt5/deals/sync
POST /supervisor/restart
```

Example:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/analyze" -ContentType "application/json" -Body '{"symbol":"GOLD"}'
```

AI agent example:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/analyze" -ContentType "application/json" -Body '{"symbol":"GOLD","enable_ai":true,"ai_context":"Middle East escalation and sanctions increase safe-haven demand."}'
```

Enable one AI category:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/analyze" -ContentType "application/json" -Body '{"symbol":"GOLD","enable_ai_fundamental":true,"ai_fundamental_context":"Dovish Fed repricing and lower real yields support gold."}'
```

Trader brain decision:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/trader/decide" -ContentType "application/json" -Body '{"symbol":"GOLD","enable_ai":true,"ai_context":"Middle East escalation increases demand for safe-haven assets."}'
```

To use OpenAI instead of the local mock provider:

```powershell
$env:OPENAI_API_KEY="your_api_key"
$env:OPENAI_MODEL="gpt-5.4-mini"
python -m uvicorn xauusd_system.api.server:app --reload
```

The AI agents still cannot execute trades directly.

## Trading Knowledge Memory

Book-derived implementation notes are saved here:

```text
learning_resources/AGENT_TRAINING_NOTES.md
learning_resources/LEGAL_BOOK_LINKS.md
learning_resources/TRADING_STUDY_PLAN.md
```

The code-level knowledge base is:

```text
src/xauusd_system/knowledge.py
```

`TraderBrain` returns `knowledge.notes` and `knowledge.warnings` on every API decision.

## 5-Year Training Pipeline

Historical learning pipeline:

```text
src/xauusd_system/research/
```

Input instructions:

```text
data/README.md
data/FREE_DATA_SOURCES.md
```

Collect MT5 candles:

```powershell
cd "C:\Users\farhad.sultanov\Desktop\Tradind agent\xauusd-trading-system"
$env:PYTHONPATH="src"
$env:MT5_PATH="C:\Users\farhad.sultanov\AppData\Roaming\XM Global MT5\terminal64.exe"
python -m xauusd_system.data.collect mt5-prices --timeframe M15 --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/xauusd_prices.csv
```

Collect free fundamentals and political data:

```powershell
$env:FRED_API_KEY="your_fred_key"
python -m xauusd_system.data.collect fred-check
python -m xauusd_system.data.collect fundamentals --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/fundamentals.csv
python -m xauusd_system.data.collect political --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/political.csv
```

Check labor/company risk sources:

```powershell
python -m xauusd_system.data.collect bls-labor
python -m xauusd_system.data.collect company-risk --lookback-days 7
```

Collect live political/news headlines:

```powershell
python -m xauusd_system.data.collect political-news --output data/raw/political_news.csv
python -m xauusd_system.data.collect political --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/political.csv
python -m xauusd_system.data.collect db-import
```

Political/news sources currently include GDELT plus official feeds/pages from the Federal Reserve, U.S. State Department, U.S. Defense Department, U.S. Justice Department, and U.S. Treasury. These are scored into geopolitical conflict, sanctions/trade, U.S. political risk, systemic risk, commodity supply risk, and market policy risk.

Refresh live fundamentals/political before analysis:

```powershell
python -m xauusd_system.data.collect refresh-live --from-date 2021-04-27 --to-date 2026-04-27
python -m xauusd_system.data.collect live-snapshot --symbol GOLD
```

Run continuous data monitor:

```powershell
python -m xauusd_system.monitor --symbol GOLD --from-date 2021-04-27
```

Default scheduler intervals are: MT5 economic calendar every `300s`, political/news headlines every `900s`, aggregated political risk every `1800s`, fundamentals every `3600s`, and SQLite import every `300s` after raw data changes. It writes its latest job status to `data/runtime/data_monitor_status.json`, also available from the API:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/data-monitor/status"
```

For one shared market-data source across the VPS and local machines, run PostgreSQL on the VPS and set `DATABASE_URL` in both environments. `prices`, `fundamentals`, `political`, and `economic_calendar` then use the server database instead of local SQLite/CSV as the runtime source. See `docs/SERVER_DATABASE.md`.

Run the process supervisor instead of starting API, monitor, and trader loops manually:

```powershell
python -m xauusd_system.supervisor --symbol GOLD --from-date 2021-04-27 --trader-interval-seconds 60
```

The supervisor keeps `api`, `data_monitor`, `trader_long`, and `trader_short` running, restarts failed child processes, writes logs to `data/runtime/logs/`, and writes status to `data/runtime/supervisor_status.json`.

Quick supervisor command check:

```powershell
python -m xauusd_system.supervisor --dry-run --once
Invoke-RestMethod -Uri "http://127.0.0.1:8000/supervisor/status"
```

Run autonomous trader loop in dry-run mode:

```powershell
python -m xauusd_system.trader_loop --once --symbol GOLD --horizon LONG
python -m xauusd_system.trader_loop --symbol GOLD --horizon LONG --interval-seconds 300
python -m xauusd_system.trader_loop --symbol GOLD --horizon SHORT --interval-seconds 300
```

The autonomous loop is real-account oriented and risk-gated. Approved autonomous horizons are `LONG` and `SHORT`; `DAY` stays research-only until it has separate approval. Trade-count caps default to `0` meaning off, and can be configured at runtime. It blocks trading when signal quality is low, high-impact news is active/soon, political risk is high, configured trade-count caps are reached, daily/floating loss is too large, total lot/risk caps are reached, a max single-loss dollar cap rejects the position, or any open position has no SL/TP. Default one-shot CLI mode records decisions only; supervised live order sending requires the live execution switch.

Live execution switch:

```text
LIVE_TRADING=true
```

This switch is still guarded: only approved `LONG`/`SHORT`, configured lot/risk caps, and all risk vetoes stay active. Keep it `false` while collecting dry-run forward evidence.

Supervisor live execution:

```powershell
python -m xauusd_system.supervisor --symbol GOLD --from-date 2021-04-27 --trader-interval-seconds 60 --live-execution --enable-ai
```

The server deployment scripts expose the same behavior through `-LiveExecution`.

Evaluate decision outcomes:

```powershell
python -m xauusd_system.outcome_tracker --symbol GOLD --horizons 15,60,240,1440
```

Run combined backtest and walk-forward:

```powershell
python -m xauusd_system.research.run_backtest --combined --prices data/raw/xauusd_prices.csv --fundamentals data/raw/fundamentals.csv --politics data/raw/political.csv --calendar data/raw/economic_calendar.csv --report-output artifacts/backtest_report_combined.json --trades-output artifacts/backtest_trades_combined.csv
python -m xauusd_system.research.run_backtest --walk-forward --prices data/raw/xauusd_prices.csv --fundamentals data/raw/fundamentals.csv --politics data/raw/political.csv --calendar data/raw/economic_calendar.csv --walk-forward-output artifacts/walk_forward_report.json
python -m xauusd_system.research.run_backtest --combined --enabled-horizons LONG --prices data/raw/xauusd_prices.csv --fundamentals data/raw/fundamentals.csv --politics data/raw/political.csv --calendar data/raw/economic_calendar.csv --report-output artifacts/backtest_report_approved_long.json --trades-output artifacts/backtest_trades_approved_long.csv
python -m xauusd_system.research.run_backtest --walk-forward --enabled-horizons LONG --prices data/raw/xauusd_prices.csv --fundamentals data/raw/fundamentals.csv --politics data/raw/political.csv --calendar data/raw/economic_calendar.csv --walk-forward-output artifacts/walk_forward_approved_long.json
python -m xauusd_system.research.run_backtest --combined --enabled-horizons LONG,SHORT --prices data/raw/xauusd_prices.csv --fundamentals data/raw/fundamentals.csv --politics data/raw/political.csv --calendar data/raw/economic_calendar.csv --report-output artifacts/backtest_report_approved_long_short.json --trades-output artifacts/backtest_trades_approved_long_short.csv
python -m xauusd_system.research.run_backtest --walk-forward --enabled-horizons LONG,SHORT --prices data/raw/xauusd_prices.csv --fundamentals data/raw/fundamentals.csv --politics data/raw/political.csv --calendar data/raw/economic_calendar.csv --walk-forward-output artifacts/walk_forward_approved_long_short.json
```

Optimize a horizon:

```powershell
python -m xauusd_system.research.optimize_strategy --horizon LONG --prices data/raw/xauusd_prices.csv --fundamentals data/raw/fundamentals.csv --politics data/raw/political.csv --calendar data/raw/economic_calendar.csv
```

Print live dashboard:

```powershell
python -m xauusd_system.dashboard --symbol GOLD
```

Browser dashboard:

```text
http://127.0.0.1:8000/ui
```

Manage open MT5 positions:

```powershell
python -m xauusd_system.position_manager positions --symbol GOLD
python -m xauusd_system.position_manager protect --symbol GOLD --sl-distance 5 --tp-distance 5
python -m xauusd_system.position_manager breakeven --symbol GOLD --min-profit-distance 2 --buffer-distance 0.2
python -m xauusd_system.position_manager trail --symbol GOLD --min-profit-distance 3 --trail-distance 2
python -m xauusd_system.position_manager close-all --symbol GOLD
```

These commands are dry-run by default. Add `--execute` only when you intentionally want to modify or close MT5 positions. Account type is not a gate; risk and bot ownership checks are the safeguards.

One-shot monitor check:

```powershell
python -m xauusd_system.monitor --once --symbol GOLD --from-date 2021-04-27 --to-date 2026-12-31
```

Use live data in API:

```json
{
  "symbol": "GOLD",
  "use_live_data": true,
  "trading_horizon": "LONG"
}
```

Investing.com calendar manual source:

```text
data/raw/investing_calendar.csv
data/raw/investing_calendar_template.csv
```

Show upcoming high-impact USD events:

```powershell
python -m xauusd_system.data.collect calendar-upcoming --hours 48 --currency USD --impact HIGH
```

External calendar source:

```powershell
$env:TRADING_ECONOMICS_KEY="your_real_key"
python -m xauusd_system.data.collect external-calendar --from-date 2026-04-27 --to-date 2026-12-31 --output data/raw/economic_calendar.csv
```

`guest:guest` is only a placeholder and can be rejected by Trading Economics. Prefer the MT5 built-in calendar exporter for live operation, or use a real Trading Economics key.

MT5 built-in calendar source:

```powershell
python -m xauusd_system.data.collect mt5-calendar-path
python -m xauusd_system.data.collect mt5-calendar --currency USD --impact MEDIUM --output data/raw/economic_calendar.csv
```

To feed this source, copy `mql5/Experts/XAUUSD_CalendarExporterEA.mq5` into the MT5 `MQL5/Experts` folder, compile it in MetaEditor, and attach it to any chart. It writes `xauusd_mt5_calendar.csv` into the MetaTrader common files folder, and the Python command above imports it into CSV plus SQLite.

Automated MT5 startup with calendar exporter:

```powershell
& "C:\Users\farhad.sultanov\AppData\Roaming\XM Global MT5\terminal64.exe" /config:"C:\Users\farhad.sultanov\Desktop\Tradind agent\xauusd-trading-system\config\mt5_calendar_startup.ini"
```

This startup config opens `GOLD` `M1` and loads `XAUUSD_CalendarExporterEA` automatically.

If external calendar returns no rows, use FRED fallback:

```powershell
python -m xauusd_system.data.collect fred-calendar --from-date 2026-04-27 --to-date 2026-12-31 --output data/raw/economic_calendar.csv
```

Frontend calendar import endpoint:

```text
POST /calendar/import
```

Example payload:

```text
data/investing_frontend_import_example.json
```

PowerShell:

```powershell
$body = Get-Content -Raw data/investing_frontend_import_example.json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/calendar/import" -ContentType "application/json" -Body $body
```

Train profile:

```powershell
cd "C:\Users\farhad.sultanov\Desktop\Tradind agent\xauusd-trading-system"
$env:PYTHONPATH="src"
python -m xauusd_system.research.export_mt5_history --timeframe M15 --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/xauusd_prices.csv
python -m xauusd_system.research.run_training --prices data/raw/xauusd_prices.csv --fundamentals data/raw/fundamentals.csv --politics data/raw/political.csv
```

If MT5 is not found automatically:

```powershell
$env:MT5_PATH="C:\Path\To\XM MT5\terminal64.exe"
python -m xauusd_system.check_mt5_connection
```

Output:

```text
artifacts/training_profile.json
```

`TraderBrain` reads this artifact through `TradingKnowledgeBase`.

## Trade Journal

API decisions are recorded to SQLite by default:

```text
data/journal/trades.sqlite3
```

View latest records:

```text
GET /journal/latest
```

MT5 broker history reconciliation:

```powershell
python -m xauusd_system.mt5_deals --symbol GOLD --days 365
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/mt5/deals/sync?symbol=GOLD&days=365&bot_only=true"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/deals/analytics?current_only=true"
```

`/deals/analytics` defaults to `current_only=true`. The latest MT5 sync marks every broker-returned deal with `last_seen_sync_at`; old SQLite rows remain for audit but are excluded from current broker metrics. Use `current_only=false` only when intentionally auditing historical/stale journal rows.

Disable recording for a request:

```json
{
  "record_journal": false
}
```

## Test

```powershell
cd "C:\Users\farhad.sultanov\Desktop\Tradind agent\xauusd-trading-system"
python -m pytest -q
```

## Design Rule

Agents produce opinions. The risk engine decides whether a trade is allowed. The execution engine only executes a risk-approved trade request.
