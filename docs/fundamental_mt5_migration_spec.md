# Fundamental Data Migration — FRED → MT5-only

**Owner:** Claude (spec) → Codex (implementation).
**Status:** P0 (after session gate + AI decoupling).
**Goal:** удалить все внешние API (FRED, Treasury, BLS) из data layer. Все fundamental signals считать из:
1. MT5 forex pairs (для DXY basket)
2. MT5 calendar export CSV (для CPI/NFP/Fed/yields events)

## Why

- **Security:** FRED_API_KEY скомпрометирован (засветился в `.env`).
- **Reliability:** убираем 3 внешних API из критического пути (FRED, Treasury fiscaldata, BLS).
- **Simplification:** один источник данных (MT5) вместо четырёх.
- **Cost:** $0 в инфраструктуре (FRED бесплатный, но ratelimit + downtime — реальные).
- **Already partial:** `mt5_calendar_bridge.py` уже импортирует MT5 calendar с actual/forecast/previous значениями, есть готовая инфра.

## Current state (verified by code read)

`FundamentalPoint` schema (`fundamental_collector.py:13-21`):
```python
@dataclass(frozen=True)
class FundamentalPoint:
    time: datetime
    dxy_trend: float = 0.0
    us10y_trend: float = 0.0
    real_yield_trend: float = 0.0
    fed_bias: float = 0.0
    inflation_surprise: float = 0.0
    jobs_surprise: float = 0.0
```

Sources today:
- `dxy_trend` ← FRED `DTWEXBGS`
- `us10y_trend` ← Treasury fiscaldata API
- `real_yield_trend` ← FRED `DFII10` (TIPS 10Y)
- `fed_bias` ← FRED `DFF` (Fed funds rate)
- `inflation_surprise` ← FRED `CPIAUCSL`
- `jobs_surprise` ← BLS API (CES/LNS)

Callers (`grep` results):
- `src/xauusd_system/api/server.py:38, 41`
- `src/xauusd_system/monitor.py:11, 12`
- `src/xauusd_system/data/collect.py:6, 9-11`
- `tests/test_data_collectors.py`, `tests/test_external_calendar_collector.py`, `tests/test_fred_release_calendar.py`, `tests/test_labor_company_collectors.py`, `tests/test_monitor.py`

## New design

### Module structure

```
src/xauusd_system/data/
├── mt5_calendar_bridge.py        # KEEP — already MT5-based
├── economic_calendar.py          # KEEP — generic calendar storage
├── mt5_dxy_basket.py             # NEW — compute DXY from MT5 forex ticks
├── fundamental_collector.py      # REWRITE — MT5-only, uses calendar + DXY basket
├── political_news_collector.py   # KEEP — already RSS-based, no FRED
├── fred_release_calendar.py      # DELETE
├── bls_collector.py              # DELETE
├── external_calendar_collector.py # DELETE (or verify isn't used elsewhere first)
├── collect.py                    # UPDATE — remove FRED/BLS calls
```

### `mt5_dxy_basket.py` (new)

```python
"""Compute USD index (DXY proxy) from MT5 forex pairs.

Standard DXY formula (ICE):
    DXY = 50.14348112 × EURUSD^(-0.576) × USDJPY^0.136 × GBPUSD^(-0.119)
                       × USDCAD^0.091 × USDSEK^0.042 × USDCHF^0.036
"""
from __future__ import annotations
from datetime import datetime, timezone
from dataclasses import dataclass

import MetaTrader5 as mt5


DXY_WEIGHTS = {
    "EURUSD": -0.576,
    "USDJPY": 0.136,
    "GBPUSD": -0.119,
    "USDCAD": 0.091,
    "USDSEK": 0.042,
    "USDCHF": 0.036,
}
DXY_CONSTANT = 50.14348112


def compute_dxy_at(timestamp: datetime) -> float | None:
    """Return DXY value at given UTC timestamp using last available tick of each pair.
    
    Graceful failure (Codex 13:36 feedback): if ANY basket symbol is missing or returns
    invalid tick, return None. Caller (`dxy_trend`) returns 0.0 in that case, so the
    fundamental collector does NOT crash on single missing forex symbol.
    """
    factor = DXY_CONSTANT
    for symbol, weight in DXY_WEIGHTS.items():
        try:
            tick = mt5.copy_ticks_from(symbol, timestamp, 1, mt5.COPY_TICKS_INFO)
        except Exception:
            return None  # graceful: caller handles None
        if tick is None or len(tick) == 0:
            return None
        price = float(tick[0]["bid"]) if tick[0]["bid"] > 0 else float(tick[0]["last"])
        if price <= 0:
            return None
        factor *= price ** weight
    return round(factor, 4)


def dxy_trend(now: datetime, lookback_hours: int = 24) -> float:
    """Return normalized trend in [-1, +1] based on current vs N hours ago."""
    from datetime import timedelta
    current = compute_dxy_at(now)
    past = compute_dxy_at(now - timedelta(hours=lookback_hours))
    if current is None or past is None or past == 0:
        return 0.0
    pct_change = (current - past) / past
    return max(-1.0, min(1.0, pct_change * 100))  # 1% move = full signal
```

**Note (Codex 12:03 feedback):** не использовать `now.replace(hour=now.hour - N)` — сломается на переходе дня (отрицательный hour). Используем `timedelta(hours=N)`.

### `fundamental_collector.py` (rewrite)

```python
from xauusd_system.data.economic_calendar import EconomicCalendar
from xauusd_system.data.mt5_dxy_basket import dxy_trend
from datetime import datetime, timedelta


class FundamentalDataCollector:
    """MT5-only fundamental data collector."""
    
    def __init__(self, calendar_path="data/raw/economic_calendar.csv"):
        self.calendar = EconomicCalendar(calendar_path)
    
    def collect(self, *, from_date, to_date, output="data/raw/fundamentals.csv"):
        points = []
        events = self.calendar.load()
        for ts in self._daily_range(from_date, to_date):
            points.append(FundamentalPoint(
                time=ts,
                dxy_trend=dxy_trend(ts),
                us10y_trend=self._latest_surprise(events, ts, ["10-Year Note", "Treasury Yield"]),
                real_yield_trend=self._real_yield_proxy(events, ts),  # us10y_actual - cpi_y_y_actual; sees direction movement
                fed_bias=self._fed_bias_from_calendar(events, ts),
                inflation_surprise=self._latest_surprise(events, ts, ["CPI", "Core CPI", "PCE"]),
                jobs_surprise=self._latest_surprise(events, ts, ["Non-Farm Payrolls", "Unemployment Rate"]),
            ))
        self._write_csv(points, output)
        return len(points)
    
    def _latest_surprise(self, events, ts, event_name_patterns):
        """Find latest event matching any pattern within last 30 days; return normalized (actual - forecast)."""
        cutoff = ts - timedelta(days=30)
        candidates = [
            e for e in events
            if e.time <= ts and e.time >= cutoff
            and any(pat.lower() in e.event.lower() for pat in event_name_patterns)
            and e.actual and e.forecast
        ]
        if not candidates:
            return 0.0
        latest = max(candidates, key=lambda e: e.time)
        try:
            actual = float(latest.actual.replace("%", "").replace("K", "000").replace("M", "000000"))
            forecast = float(latest.forecast.replace("%", "").replace("K", "000").replace("M", "000000"))
        except ValueError:
            return 0.0
        if forecast == 0:
            return 0.0
        return max(-1.0, min(1.0, (actual - forecast) / abs(forecast)))
    
    def _fed_bias_from_calendar(self, events, ts):
        """Fed bias from latest Fed Funds Rate event: positive = rate hiked vs previous, negative = cut."""
        cutoff = ts - timedelta(days=90)
        rate_events = [
            e for e in events
            if e.time <= ts and e.time >= cutoff
            and "fed funds rate" in e.event.lower()
            and e.actual and e.previous
        ]
        if not rate_events:
            return 0.0
        latest = max(rate_events, key=lambda e: e.time)
        try:
            actual = float(latest.actual.replace("%", ""))
            previous = float(latest.previous.replace("%", ""))
        except ValueError:
            return 0.0
        if actual > previous:
            return min(1.0, (actual - previous) / 0.25)  # 25bp move = full hawkish
        elif actual < previous:
            return max(-1.0, (actual - previous) / 0.25)
        return 0.0
```

### Real yield mode: env-based feature flag (Codex 13:44)

Per Codex's 13:44 decision: feature-flag живёт в **env/config**, не в `RiskConfig` (потому что это data-layer mode, не risk limit).

```python
# Env variable:
FUNDAMENTAL_REAL_YIELD_MODE = "proxy"  # one of: "proxy" | "zero" | "direct_tips"

# In fundamental_collector.py:
import os
REAL_YIELD_MODE = os.getenv("FUNDAMENTAL_REAL_YIELD_MODE", "proxy")  # default proxy

def _compute_real_yield(self, events, ts) -> tuple[float, str]:
    """Returns (value, source_tag). source_tag goes to journal for A/B traceability."""
    if REAL_YIELD_MODE == "zero":
        return 0.0, "zero"
    if REAL_YIELD_MODE == "direct_tips":
        # Future: pick from "10-Year TIPS Auction" actuals when populated.
        tips_value = self._tips_direct(events, ts)
        if tips_value is not None:
            return tips_value, "direct_tips"
        # Fallback to proxy if direct TIPS data missing
    # default + fallback path = proxy
    value = self._real_yield_proxy(events, ts)
    if value is None:
        return 0.0, "zero"  # graceful: proxy inputs missing
    return value, "proxy"
```

**Source tag** propagates to `FundamentalPoint.metadata["real_yield_source"]` → `decisions.payload_json` → journal. A/B artifact (Phase 4) показывает per-row: old_fred_value, new_value, source_tag, delta.

### Real yield proxy — verified на реальных данных

После аудита `data/raw/economic_calendar.csv` (313 MT5 rows, 38 с populated actuals от 2026-04-28 до 2026-05-13):

| MT5 event | Latest actual | Previous actual |
|---|---|---|
| "10-Year Note Auction" (HIGH) | 4.468% | 4.282% |
| "CPI y/y" (HIGH) | 3.8% | 3.3% |

```python
def _real_yield_proxy(self, events, ts):
    """real_yield ≈ us10y_nominal - cpi_y_y; trend = (latest - previous) / abs(previous)."""
    us10y_now = self._latest_event_actual(events, ts, ["10-Year Note Auction"])
    cpi_now   = self._latest_event_actual(events, ts, ["CPI y/y"])
    us10y_prev = self._previous_event_actual(events, ts, ["10-Year Note Auction"])
    cpi_prev  = self._previous_event_actual(events, ts, ["CPI y/y"])
    if None in (us10y_now, cpi_now, us10y_prev, cpi_prev):
        return 0.0
    ry_now = us10y_now - cpi_now      # e.g. 4.468 - 3.8 = 0.668
    ry_prev = us10y_prev - cpi_prev    # e.g. 4.282 - 3.3 = 0.982
    if ry_prev == 0:
        return 0.0
    raw = (ry_now - ry_prev) / abs(ry_prev)
    return max(-1.0, min(1.0, raw * 3))  # x3 sensitivity
```

Real-data sanity check: ry_now=0.668, ry_prev=0.982, trend_raw=−0.320, normalized=−0.960 → strong bullish gold signal (real yields падают). Это направление корректное.

**Direct TIPS source (когда станет доступен):** "10-Year TIPS Auction" event есть в MT5 schedule (2 rows на disk). После следующего quarterly TIPS auction `actual` populate'нется — переключим formula на direct TIPS yield trend.

### `fundamental_agent.py` — нужны ли изменения?

**Нет.** Все 6 features продолжают работать, веса не меняются. `real_yield_trend` теперь имеет non-zero values через proxy. Max score остаётся ±100.

### Callers update

**`api/server.py:38, 41`:**
- delete `from xauusd_system.data.fred_release_calendar import FredReleaseCalendarCollector` (line 41)
- `FundamentalDataCollector` импорт остаётся, signature не меняется
- найти все usages `FredReleaseCalendarCollector` в этом файле, заменить на `EconomicCalendar` или удалить endpoint

**`monitor.py:11, 12`:**
- delete `from xauusd_system.data.fred_release_calendar import FredReleaseCalendarCollector` (line 11)
- `FundamentalDataCollector` импорт остаётся
- найти usage `FredReleaseCalendarCollector` в monitor, заменить на `EconomicCalendar.upcoming()` или удалить

**`data/collect.py:6, 9-11`:**
- delete `from xauusd_system.data.bls_collector import BlsDataCollector` (line 6)
- delete `from xauusd_system.data.external_calendar_collector import ExternalEconomicCalendarCollector` (line 9)
- delete `from xauusd_system.data.fred_release_calendar import FredReleaseCalendarCollector` (line 11)
- `FundamentalDataCollector` импорт остаётся
- удалить body соответствующих collector.collect() calls

**Tests:**
- `tests/test_external_calendar_collector.py` → delete
- `tests/test_fred_release_calendar.py` → delete
- `tests/test_data_collectors.py` → update (drop `_trend_map` test if internal to FRED) 
- `tests/test_labor_company_collectors.py` → update (drop BLS tests, keep CompanyRiskCollector if separate)
- `tests/test_monitor.py` → update mock to skip FRED calls

### Deletion list

After above changes are tested and green:
- `src/xauusd_system/data/fred_release_calendar.py`
- `src/xauusd_system/data/bls_collector.py`
- `src/xauusd_system/data/external_calendar_collector.py`
- `tests/test_fred_release_calendar.py`
- `tests/test_external_calendar_collector.py`

### .env cleanup

After migration:
- `.env`: delete `FRED_API_KEY=...` line
- `.env.example`: delete `FRED_API_KEY=` line  
- Document in `README.md` что FRED больше не нужен

## Migration sequence

1. **Phase 0a (verification, MUST do FIRST — Codex 12:03 feedback):**
   - Прочитать реальный `xauusd_mt5_calendar.csv` экспорт. Подтвердить что в нём есть колонки: `actual` (или `actual_value`), `forecast` (или `forecast_value`), `previous`, `event`, `importance`/`impact`, `currency`, `time` (или `utc_time`/`server_time`).
   - Подтвердить что в данных есть rows для: "CPI", "Non-Farm Payrolls", "Fed Funds Rate", "10-Year Note" / "Treasury Yield".
   - Если каких-то полей или events нет — обновить MQL5 export EA перед Phase 1.

2. **Phase 0b (security, ОТДЕЛЬНО от runtime — Codex 12:03 feedback):**
   - **Revoke/rotate FRED_API_KEY** на fred.stlouisfed.org (если ключ реально скомпрометирован — это надо сделать сразу, независимо от migration)
   - **НЕ удалять строку из `.env`** до Phase 1+2 готовности. Иначе `fundamental_collector` упадёт на FRED call, новые данные не запишутся, через несколько дней `fundamental_agent` будет работать на stale CSV → degradation core сектора.
   - Если ключ revoke'нут, collector будет получать HTTP 401 на FRED — fundamental data **deteriorates over time but doesn't crash**. Допустимо как временная мера.

3. **Phase 1 (new collectors):**
   - Создать `src/xauusd_system/data/mt5_dxy_basket.py`
   - Tests для DXY basket vs реальный DXY tick (если есть на каком-то брокере) или vs cached FRED data
   - Переписать `fundamental_collector.py` на MT5-only
   - Tests на новый collector с mock MT5 calendar export
   - **На этом этапе FRED файлы остаются на диске и импортируются callers — это нормально.**

4. **Phase 2 (callers update — обязательно перед удалением FRED файлов):**
   - Update `monitor.py:11-12`, `api/server.py:38, 41`, `data/collect.py:6, 9-11` чтобы не использовать FRED-specific classes (`FredReleaseCalendarCollector`, `BlsDataCollector`, `ExternalEconomicCalendarCollector`)
   - `FundamentalDataCollector` импорт сохраняется (signature не меняется, только тело)
   - Update mock в `tests/test_monitor.py` чтобы не имитировать FRED calls
   - Run full pytest suite, убедиться что monitor сервис запускается БЕЗ FRED imports
   - **Только после зелёных тестов** идти в Phase 3

5. **Phase 3 (deletion — ТОЛЬКО после Phase 2 зелёных тестов):**
   - Delete `src/xauusd_system/data/fred_release_calendar.py`
   - Delete `src/xauusd_system/data/bls_collector.py`
   - Delete `src/xauusd_system/data/external_calendar_collector.py`
   - Delete `tests/test_fred_release_calendar.py`
   - Delete `tests/test_external_calendar_collector.py`
   - Delete `FRED_API_KEY` line из `.env` и `.env.example`
   - Update README (убрать FRED references)
   - Final pytest run

6. **Phase 4 (validation):**
   - A/B compare: на existing 76 matched trades, посчитать `fundamental_agent.confidence` со старыми и новыми features. Должно совпадать ±15%.
   - Walk-forward backtest на новых features.

## Risks

1. **MT5 calendar exporter** — нужно убедиться что текущий MQL5 export включает `actual`, `forecast`, `previous`, `importance` columns. Если нет — обновить exporter EA.
2. **DXY basket точность** — формула основана на ICE DXY (Q1 1973 base). На retail spreads (XM, IC Markets) расхождение с реальным DXY может быть 0.3-0.5%. Этого достаточно для trend signal, но не для абсолютного значения.
3. **`real_yield_trend` proxy accuracy** — proxy `us10y_actual − cpi_y_y_actual` отражает direction (rising/falling real yields), но не точное значение из FRED `DFII10` (TIPS-derived). На big move days оба должны согласовываться; на quiet days возможны minor расхождения. Для direction-based scoring это **purpose-equivalent**.
4. **Backwards compat fundamentals.csv** — старые rows имеют FRED-derived `real_yield_trend`, новые rows — proxy values. Magnitudes могут отличаться 10-20%, но знак (направление) совпадает. A/B проверка в Phase 4 подтвердит.

## Acceptance criteria

- [ ] **Phase 0a:** `xauusd_mt5_calendar.csv` содержит `actual/forecast/previous` columns + rows для CPI / NFP / Fed Funds Rate / 10-Year — подтверждено визуальной проверкой реального экспорта.
- [ ] **Phase 1:** `python -m xauusd_system.data.collect fundamentals` отрабатывает (используя существующие CLI subcommands `fundamentals`/`mt5-calendar`/`all`/`refresh-live`) и пишет в `data/raw/fundamentals.csv` без обращения к FRED.
- [ ] **Phase 2:** `monitor` сервис запускается без FRED ImportError. `api/server.py` запускается без FRED ImportError. Full pytest зелёный.
- [ ] **Phase 3:** все FRED-specific файлы удалены. Final pytest зелёный. `.env` и `.env.example` не содержат `FRED_API_KEY`.
- [ ] **Phase 4:** A/B на 76 matched trades → fundamental confidence в пределах ±15% от старых значений (artifact `artifacts/fundamental_ab_compare.csv`).
- [ ] Walk-forward backtest на новой data layer проходит acceptance criteria из `rolling_walkforward_spec.md`.

## Open questions for Codex

1. **MQL5 export EA** — какой у тебя сейчас скрипт экспортирует MT5 calendar в CSV? Включает ли он `actual_value`, `forecast_value`? Если нет — кто пишет patch на MQL5 стороне?
2. **DXY validation** — есть ли возможность кросс-проверить DXY basket vs реальный ICE DXY (если у тебя есть данные на TradingView или другом источнике)?
3. **Phase 2 callers** — твоя территория. Готов брать после моего spec'а, или сначала закроем session gate?
