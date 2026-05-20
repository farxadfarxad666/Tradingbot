# Server Database Setup

The production market-data database should live on the VPS. Local machines connect to it through `DATABASE_URL`; they should not keep a separate market-data truth.

## Scope

This central database covers:

- `prices`
- `fundamentals`
- `political`
- `economic_calendar`

The trading journal stays local to the live VPS for now. That keeps live order/deal history under one writer while market data is centralized.

## PostgreSQL

Install PostgreSQL on the VPS, create one database/user, and allow only the machines that need access.

Example values:

```powershell
$env:DATABASE_URL = "postgresql://xauusd_bot:CHANGE_ME@127.0.0.1:5432/xauusd_market"
```

Use the VPS public IP in local `.env` only if PostgreSQL is intentionally opened through Windows Firewall. Prefer a restricted firewall rule for your local IP.

## Migration

After PostgreSQL is running and `DATABASE_URL` is set:

```powershell
cd C:\Trading\xauusd-trading-system
.\.venv\Scripts\python.exe -m pip install -e ".[mt5,ai]"
.\.venv\Scripts\python.exe -m xauusd_system.data.collect db-import
.\.venv\Scripts\python.exe -m xauusd_system.data.collect db-counts
```

Expected counts should be close to the current local source:

```text
prices ~= 101000+
fundamentals ~= 1849
political ~= 19
economic_calendar ~= 443
```

Then put the same `DATABASE_URL` in the local machine `.env`. Local dashboard/research reads the server DB; live trading remains on the VPS.

## Verification

```powershell
Invoke-RestMethod http://127.0.0.1:8000/data-monitor/status | ConvertTo-Json -Depth 6
Invoke-RestMethod http://127.0.0.1:8000/entry-conditions | ConvertTo-Json -Depth 8
```

`db_counts.fundamentals` and `db_counts.economic_calendar` must be non-zero before trusting score comparisons.
