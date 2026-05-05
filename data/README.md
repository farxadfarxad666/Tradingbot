# Historical Data Inputs

To train agents on the previous 5 years, prepare these CSV files.

Free source list:

```text
data/FREE_DATA_SOURCES.md
```

Current target window:

```text
2021-04-27 to 2026-04-27
```

## `raw/xauusd_prices.csv`

Required columns:

```csv
time,open,high,low,close,tick_volume
2021-04-27T00:00:00+00:00,1779.10,1782.50,1776.20,1781.30,1000
```

Recommended source:

- XM MT5 historical candles for GOLD/XAUUSD.
- Export M15 or H1 first. M15 gives more samples.

MT5 export command:

```powershell
cd "C:\Users\farhad.sultanov\Desktop\Tradind agent\xauusd-trading-system"
$env:PYTHONPATH="src"
python -m xauusd_system.research.export_mt5_history --timeframe M15 --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/xauusd_prices.csv
```

If MT5 is not found automatically, set:

```powershell
$env:MT5_PATH="C:\Program Files\MetaTrader 5\terminal64.exe"
```

For XM, the path may be different. Find `terminal64.exe` in the XM MT5 installation folder.

## `raw/fundamentals.csv`

Optional columns:

```csv
time,dxy_trend,us10y_trend,real_yield_trend,fed_bias,inflation_surprise,jobs_surprise
2021-04-27T00:00:00+00:00,-0.1,-0.2,-0.1,0.0,0.0,0.0
```

Sources to build this later:

- FRED
- US Treasury yields
- BLS CPI/NFP
- Federal Reserve/FOMC calendar

Automated collector:

```powershell
cd "C:\Users\farhad.sultanov\Desktop\Tradind agent\xauusd-trading-system"
$env:PYTHONPATH="src"
python -m xauusd_system.data.collect fundamentals --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/fundamentals.csv
```

Optional:

```powershell
$env:FRED_API_KEY="your_fred_key"
```

Without `FRED_API_KEY`, the collector still tries free Treasury data and writes available fields.

Check FRED:

```powershell
python -m xauusd_system.data.collect fred-check
```

## `raw/political.csv`

Optional columns:

```csv
time,regime,safe_haven_pressure,note
2021-04-27T00:00:00+00:00,NORMAL,0.0,baseline
```

Regime values:

```text
NORMAL
CAUTION
HIGH
EXTREME
```

Automated/manual-seed collector:

```powershell
python -m xauusd_system.data.collect political --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/political.csv
```

Disable GDELT enrichment:

```powershell
python -m xauusd_system.data.collect political --no-gdelt
```

Collect everything:

```powershell
python -m xauusd_system.data.collect all --timeframe M15 --from-date 2021-04-27 --to-date 2026-04-27
```

Refresh live macro/political files:

```powershell
python -m xauusd_system.data.collect refresh-live --from-date 2021-04-27 --to-date 2026-04-27
```

Important:

FRED is not tick-by-tick. It updates when official series are published or revised. For live trading, refresh FRED/FOMC/political data on a schedule, while MT5 supplies tick/candle live data.

Continuous monitor:

```powershell
python -m xauusd_system.monitor --symbol GOLD --from-date 2021-04-27 --to-date 2026-12-31
```

## `raw/investing_calendar.csv`

Manual/safe connection to Investing.com Economic Calendar.

Do not scrape Investing.com pages for the bot. Use the calendar visually, widget, or manual export/copy into this CSV.

Template:

```text
data/raw/investing_calendar_template.csv
```

Format:

```csv
time,currency,impact,event,actual,forecast,previous,source
2026-04-29T18:00:00+00:00,USD,HIGH,FOMC Statement,,,,"investing.com manual"
```

Show upcoming events:

```powershell
python -m xauusd_system.data.collect calendar-upcoming --hours 48 --currency USD --impact HIGH
```

API:

```text
GET /calendar/upcoming
POST /calendar/import
```

Live macro state uses this file to set:

```text
high_impact_event_now
high_impact_event_soon
```

Frontend import example:

```text
data/investing_frontend_import_example.json
```

## Train

```powershell
cd "C:\Users\farhad.sultanov\Desktop\Tradind agent\xauusd-trading-system"
$env:PYTHONPATH="src"
python -m xauusd_system.research.run_training --prices data/raw/xauusd_prices.csv --fundamentals data/raw/fundamentals.csv --politics data/raw/political.csv
```

Output:

```text
artifacts/training_profile.json
```
