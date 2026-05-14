# Cost-Realistic Backtest — Specification

**Owner:** Claude (layout) → Codex (implementation inside live/backtest contract).
**Status:** P1, ждёт закрытия orphan trades P0.
**Goal:** заменить fixed `spread=0.47 points` в `backtest.py:43` на реалистичную модель costs, чтобы backtest expectancy ≈ live expectancy.

## Why this matters

`backtest.py:43` сейчас:
```python
spread = 0.47  # points, fixed
```

Реальный XAUUSD spread на XM (по сессиям, эмпирика):

| Сессия / окно | Spread, points |
|---|---|
| Asian (00:00–07:00 GMT) | 35–55 |
| London open (07:00–09:00) | 25–35 |
| London/NY overlap (12:00–17:00) | 20–30 |
| NY late (17:00–22:00) | 30–45 |
| Rollover (22:55–00:05 GMT) | 60–150 |
| High-impact news window ±5 min | 50–200 |

Backtest занижает costs в 50–70 раз. Walk-forward 2026 = −0.09% **уже** показывает что edge ≤ real spread даже на fixed 0.47. С реалистичной моделью результат, вероятно, отрицательный — и это именно то, что мы хотим увидеть, прежде чем тратить месяцы на оптимизацию.

## Inputs — где брать данные

### 1. Variable spread (priority 1)

**Source:** `MetaTrader5.copy_ticks_range(symbol, start, end, COPY_TICKS_ALL)` per day, batched.

**Output schema** (`data/market/tick_spread_history.parquet` или sqlite):
```
timestamp_utc  TEXT   ISO8601
bid            REAL
ask            REAL
spread_points  REAL   computed: (ask-bid) / symbol.point
session        TEXT   {asian, london, ny_overlap, ny_late, rollover}
is_news_window INTEGER 0/1 ±5min around high-impact event
```

**Chunking:** скачивать по 1 дню за раз; XAUUSD генерирует 200k–500k ticks/день. Для 4 лет истории это ~500M ticks ≈ 5–8 GB. Можно использовать M1-bar approximation (bid_high+bid_low)/2 и spread_avg по бару — потеря точности 10–15%, размер ÷200.

**Recommended approach for v1:** M1-bar approximation, не full ticks. Tick precision добавим если M1 уже даёт реалистичный результат.

### 2. Commission per side

**XM Zero account (если используется):** $3.5/lot/side для XAUUSD. **Standard account:** 0 commission, costs включены в spread (но spread шире).

**Источник:** `MetaTrader5.symbol_info(symbol).commission` — если 0, то Standard account. Также `mt5.account_info().trade_mode` (DEMO/CONTEST/REAL).

**Backtest:** константа в config. Не trying to look up dynamically. Документировать в `RiskConfig` или `BacktestConfig`:
```python
commission_per_lot_per_side: float = 3.5  # XM Zero default; 0 for Standard
```

### 3. Swap (overnight)

**Source:** `mt5.symbol_info(symbol).swap_long` и `.swap_short` — текущие значения. Меняются ежедневно, но для backtest можно взять snapshot.

**Application:** если позиция переходит ночь (через 22:00–22:05 server time для большинства брокеров), вычесть `swap_long × volume` или `swap_short × volume` (depending on direction).

**Triple swap:** среда (или другой day per broker) — 3x swap (компенсация выходных). На XM это среда.

**Сохранять snapshot:** `data/market/swap_snapshots.json` с датой; обновлять раз в неделю.

### 4. Slippage

**Source:** `decisions.slippage` в текущем journal (уже собирается, см. `journal.py:877`).

Распределение slippage по `journal`:
```sql
SELECT
  CASE
    WHEN spread_at_send <= 35 THEN 'normal'
    WHEN spread_at_send <= 80 THEN 'wide'
    ELSE 'rollover_or_news'
  END AS spread_class,
  AVG(slippage) AS mean_slip,
  AVG(slippage * slippage) - AVG(slippage)*AVG(slippage) AS var_slip,
  COUNT(*) AS n
FROM decisions
WHERE execution_accepted = 1
GROUP BY spread_class;
```

Затем в backtest применять как **Monte Carlo sample** из normal(mean, std) по классу spread на момент входа. Минимум 100 итераций на одну стратегию для confidence interval.

## Backtest cost calculation

Replace `backtest.py:595-599`:

**Current:**
```python
if open_trade.action == "BUY":
    raw_distance = exit_price - open_trade.entry_price
else:
    raw_distance = open_trade.entry_price - exit_price
pnl = lot_size * raw_distance * 100  # contract_size=100
```

**Proposed:**
```python
# entry costs
entry_spread = spread_history.lookup(open_trade.entry_time)
entry_slip = slippage_sampler.sample(entry_spread)
entry_price_adj = (
    open_trade.entry_price + entry_spread/2 + entry_slip
    if open_trade.action == "BUY"
    else open_trade.entry_price - entry_spread/2 - entry_slip
)

# exit costs
exit_spread = spread_history.lookup(exit_time)
exit_slip = slippage_sampler.sample(exit_spread)
exit_price_adj = (
    exit_price - exit_spread/2 - exit_slip
    if open_trade.action == "BUY"
    else exit_price + exit_spread/2 + exit_slip
)

# raw move
raw_distance = (
    exit_price_adj - entry_price_adj
    if open_trade.action == "BUY"
    else entry_price_adj - exit_price_adj
)
gross_pnl = lot_size * raw_distance * 100

# commission (round-trip)
commission = commission_per_lot_per_side * lot_size * 2

# swap (only if held overnight)
holding_nights = count_swap_nights(open_trade.entry_time, exit_time)
swap_per_night = swap_long if open_trade.action == "BUY" else swap_short
swap_cost = abs(swap_per_night) * lot_size * holding_nights

net_pnl = gross_pnl - commission - swap_cost
```

## Acceptance criteria for v1

- [ ] Backtest reports новое поле `realized_costs_breakdown`: `{spread, slippage, commission, swap, total_cost_pct_of_gross}` per trade и aggregate.
- [ ] M1 spread approximation покрывает все session classes (включая rollover).
- [ ] Monte Carlo slippage — минимум 100 итераций per backtest run; reports mean + CI 5/95 percentile для return и DD.
- [ ] Triple swap день правильно учтён (среда на XM).
- [ ] Re-run approved LONG+SHORT (которое сейчас +25.94%) → ожидаемый результат **в диапазоне −5% до +12%**. Если выше +12% — модель costs занижена; если ниже −15% — возможно ошибка в учёте.
- [ ] Walk-forward 2026 → ожидаю выход в диапазон −5% до 0%. Если получим положительный после реалистичных costs — это **первый реальный сигнал** что edge может существовать.
- [ ] Comparison report `backtest_costs_v1_vs_legacy.md` показывает разницу по каждому approved profile.

## What NOT to do in v1

- Не делать отдельный новый backtest engine. Это **patch внутри текущего** `backtest.py` или внутри объединённого live/backtest contract. Иначе получим третий источник правды.
- Не моделировать ECN-style depth-of-book (для XAUUSD на retail demo это излишне).
- Не моделировать partial fills (для лотов ≤0.1 на XAUUSD они редки).
- Не делать requote logic — XM market execution игнорирует requote на retail.

## Integration with live/backtest signal contract

Этот патч **должен жить внутри** live/backtest signal contract (Codex'ова territory). То есть:

1. Сначала Codex делает `TradingEngine.evaluate_once()` единственным источником сигнала и для live, и для backtest.
2. После этого cost layer добавляется как фильтр PnL поверх execution, не как отдельный engine.

Если делать cost-realistic до signal contract — получим два разных backtest'а с разной семантикой. Поэтому **очередь:** orphan trades → signal contract → cost-realistic layer.

## Open questions for Codex

1. `BacktestConfig` сейчас живёт в `backtest.py:30-90` или отдельно? Если отдельно — приложить путь, иначе предложу там же.
2. Готов ли `live_source.py` отдавать tick-level spread на момент решения? Если да — можем сразу писать в `decisions.spread` тот же spread что и в backtest, для exact alignment.
3. Swap snapshot — еженедельная задача supervisor'а, или отдельный скрипт?
