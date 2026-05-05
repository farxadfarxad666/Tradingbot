# Free Data Sources

This file lists practical free sources for the XAUUSD trading system.

## Price / Chart Data

### XM MT5

Use for:

- `GOLD`/`XAUUSD` OHLC candles
- bid/ask
- spread
- tick volume
- broker-specific symbol parameters

Cost:

- Free with XM demo/live MT5 account.

Project output:

```text
data/raw/xauusd_prices.csv
```

Command:

```powershell
python -m xauusd_system.data.collect mt5-prices --timeframe M15 --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/xauusd_prices.csv
```

## Fundamental Data

### FRED

Source:

- https://fred.stlouisfed.org/docs/api/fred/series_observations.html

Use for:

- Treasury yields
- real yields/TIPS
- macro series
- dollar and liquidity proxies when available

Cost:

- Free.
- API key required for FRED API.

Get key:

- Create a free account/API key from FRED API pages.

Environment:

```powershell
$env:FRED_API_KEY="your_fred_key"
python -m xauusd_system.data.collect fred-check
```

Useful series examples:

```text
DGS10      10-Year Treasury Constant Maturity Rate
DFII10     10-Year Treasury Inflation-Indexed Security, Constant Maturity
DFF        Effective Federal Funds Rate
FEDFUNDS   Federal Funds Effective Rate
CPIAUCSL   CPI
PCEPI      PCE Price Index
UNRATE     Unemployment Rate
PAYEMS     Nonfarm Payrolls
```

Project output:

```text
data/raw/fundamentals.csv
```

### U.S. Treasury Fiscal Data

Source:

- https://fiscaldata.treasury.gov/api-documentation/

Use for:

- daily treasury rates
- interest-rate related datasets

Cost:

- Free.
- No API key for many public endpoints.

### BLS API

Source:

- https://www.bls.gov/developers/api_signature_v2.htm

Use for:

- CPI
- employment/unemployment
- payroll-related historical data
- labor deltas that feed `jobs_surprise`

Cost:

- Free.
- Public access available; registration key can improve limits.

### BEA

Source:

- https://www.bea.gov/tools

Use for:

- GDP
- PCE
- national accounts

Cost:

- Free.
- API key may be required depending on endpoint.

### Federal Reserve / FOMC

Source:

- https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm

Use for:

- FOMC meeting dates
- statements
- minutes
- projection materials

Cost:

- Free.

Project use:

- Build `fed_bias`.
- Build high-impact blackout calendar.

### CME FedWatch

Source:

- https://www.cmegroup.com/en/markets/interest-rates/cme-fedwatch-tool.html

Use for:

- market-implied Fed rate expectations

Cost:

- Free to view.
- Not ideal as a direct automated historical API source.

Project use:

- Manual/periodic input first.
- Later: replace with a reliable paid/API source if needed.

### Investing.com Economic Calendar

Source:

- https://www.investing.com/economic-calendar
- https://ru.investing.com/
- https://www.investing.com/webmaster-tools/economic-calendar

Use for:

- manual economic calendar checks
- high-impact USD event awareness
- actual/forecast/previous values
- visual calendar widget

Cost:

- Free to view.
- Widget is available for websites.

Important limitation:

- Do not rely on unofficial scraping for the trading bot.
- Use it as a manual/reference source unless you have an official permitted data feed.

Project use:

- Cross-check `data/raw/fundamentals.csv`.
- Cross-check news blackout windows before CPI/NFP/FOMC.
- Manual input for high-impact events if official API collectors are incomplete.

Project file:

```text
data/raw/investing_calendar.csv
```

Template:

```text
data/raw/investing_calendar_template.csv
```

### MetaTrader 5 Built-In Economic Calendar

Source:

- https://www.mql5.com/en/docs/calendar

Use for:

- upcoming USD macro events directly from the connected MT5 terminal
- actual/forecast/previous values when MT5 provides them
- automated high-impact event blackout logic before XAUUSD trades

Cost:

- Included in MetaTrader 5.
- No separate API key.

Project use:

```powershell
python -m xauusd_system.data.collect mt5-calendar-path
python -m xauusd_system.data.collect mt5-calendar --currency USD --impact MEDIUM --output data/raw/economic_calendar.csv
```

MT5 side:

```text
mql5/Experts/XAUUSD_CalendarExporterEA.mq5
```

The EA writes `xauusd_mt5_calendar.csv` into the MetaTrader common files folder. Python reads that file, normalizes server time to UTC, and imports rows into `data/market/market.sqlite3`.

## Political / News / Geopolitical Data

### Live Political News Collector

Project command:

```powershell
python -m xauusd_system.data.collect political-news --output data/raw/political_news.csv
python -m xauusd_system.data.collect political --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/political.csv
```

Current free sources:

- GDELT DOC API for global geopolitical headlines.
- Federal Reserve RSS feeds for press/monetary policy updates.
- U.S. State Department RSS press releases.
- U.S. Defense Department RSS releases.
- U.S. Justice Department RSS press releases.
- U.S. Treasury press releases page, mainly for sanctions/illicit finance/geopolitical finance risk.

Scoring:

- `geopolitical_conflict`
- `sanctions_trade`
- `us_political_risk`
- `systemic_risk`
- `commodity_supply_risk`
- `market_policy_risk`

Outputs:

```text
data/raw/political_news.csv
data/raw/political.csv
data/market/market.sqlite3
```

### Manual Political CSV

Best first option.

Use for:

- known geopolitical periods
- war escalation
- sanctions
- election shock
- banking crisis
- debt ceiling/government shutdown risk

Cost:

- Free.

Project output:

```text
data/raw/political.csv
```

Format:

```csv
time,regime,safe_haven_pressure,note
2022-02-24T00:00:00+00:00,HIGH,0.8,Russia Ukraine escalation
```

### GDELT

Sources:

- https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
- https://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf

Use for:

- global news volume
- conflict/sanction/protest events
- geopolitical risk proxy
- safe-haven pressure proxy

Cost:

- Free.

Important limitation:

- DOC 2.0 is strongest for recent rolling news search.
- Event data can be used historically but requires careful parsing and scoring.

## Recommended Free Stack

Start with:

```text
Price:       XM MT5
Technical:   calculated internally
Fundamental: FRED + Treasury + BLS + FOMC
Political:   manual political.csv
News later:  GDELT
Labor:       BLS API
Companies:   SEC EDGAR APIs for S&P/mega-cap risk proxy
```

### SEC EDGAR APIs

Source:

- https://www.sec.gov/edgar/sec-api-documentation

Use for:

- mega-cap/S&P 500 filing activity
- 8-K/10-Q/10-K filing risk proxy
- company-level risk-off sentiment proxy

Cost:

- Free.
- No API key required.

Project command:

```powershell
python -m xauusd_system.data.collect company-risk --lookback-days 7
```

## Automation Commands

Collect fundamentals:

```powershell
python -m xauusd_system.data.collect fundamentals --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/fundamentals.csv
```

Collect political data:

```powershell
python -m xauusd_system.data.collect political --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/political.csv
```

Collect prices + fundamentals + political:

```powershell
python -m xauusd_system.data.collect all --timeframe M15 --from-date 2021-04-27 --to-date 2026-04-27
```

Richer economic calendar like Investing.com:

```powershell
$env:TRADING_ECONOMICS_KEY="guest:guest"
python -m xauusd_system.data.collect external-calendar --from-date 2026-04-27 --to-date 2026-12-31 --output data/raw/economic_calendar.csv
```

Fallback official FRED release dates:

```powershell
python -m xauusd_system.data.collect fred-calendar --from-date 2026-04-27 --to-date 2026-12-31 --output data/raw/economic_calendar.csv
```

Notes:

- FRED calendar is official but small.
- Trading Economics/FMP-style calendars are broader and include forecast/previous/actual fields when available.
- Use API keys or free-tier credentials where permitted by the provider.
