# Honest Rolling Walk-Forward — Specification

**Owner:** Claude (spec) → Codex (implementation).
**Status:** P1, после cost-realistic backtest.
**Goal:** заменить текущий one-shot split (train_2021_2024 / validation_2025 / forward_2026) на настоящий rolling walk-forward с переоптимизацией параметров на каждом окне.

## Why this matters

`backtest.py:400-431` сейчас делает split, не walk-forward:

```python
periods = {
    "train_2021_2024":  ("2021-04-27", "2024-12-31"),
    "validation_2025":  ("2025-01-01", "2025-12-31"),
    "forward_2026":     ("2026-01-01", "2026-04-27"),
}
```

Параметры (`min_adx`, `atr_stop_multiplier`, `min_signal_score`, etc) **зафиксированы** из live profile, не пересчитываются на каждом окне. Это значит:

- `min_signal_score=90` от `optimizer.py` — overfit на объединённом train+validation.
- forward_2026 = −0.09% — out-of-sample результат **на текущих параметрах**, но если параметры пере-optimize'нуть на train+validation, можно получить случайно лучший forward — что мы не должны принимать за edge.
- Любое изменение config = автоматический look-ahead bias, потому что мы выбираем параметры зная forward.

## Design

### Rolling window protocol

**Window structure:**
- Train window: 18 месяцев
- Validation window: 6 месяцев (in-sample optimization tail)
- Test window: 6 месяцев (out-of-sample, **не используется для tuning**)
- Step: 6 месяцев (slide forward)

**Schedule** (на текущих данных 2021-04-27 — 2026-05-14, 49 месяцев):

| Window # | Train | Validation | Test |
|---|---|---|---|
| 1 | 2021-04 → 2022-09 | 2022-10 → 2023-03 | 2023-04 → 2023-09 |
| 2 | 2021-10 → 2023-03 | 2023-04 → 2023-09 | 2023-10 → 2024-03 |
| 3 | 2022-04 → 2023-09 | 2023-10 → 2024-03 | 2024-04 → 2024-09 |
| 4 | 2022-10 → 2024-03 | 2024-04 → 2024-09 | 2024-10 → 2025-03 |
| 5 | 2023-04 → 2024-09 | 2024-10 → 2025-03 | 2025-04 → 2025-09 |
| 6 | 2023-10 → 2025-03 | 2025-04 → 2025-09 | 2025-10 → 2026-03 |

**6 out-of-sample test windows** total. Каждое — 6 месяцев. Этого достаточно для статистической значимости (~30–80 trades per window per direction, при текущей частоте).

### Optimization on each window

В каждом окне делать **grid search** на train, validate на validation, **freeze** для test. Параметры (минимум):

```python
GRID = {
    "min_signal_score": [50, 60, 70, 80, 90, 95],
    "atr_stop_multiplier": [1.0, 1.25, 1.5, 1.75, 2.0],
    "take_profit_r_multiple": [1.2, 1.5, 1.8, 2.0, 2.5],
    "min_adx": [15, 18, 20, 22, 25],
    "fundamental_penalty_active": [True, False],  # for LONG mode
}
```

**Objective:** maximize `expectancy_R × sqrt(trades) / max_drawdown` (Sortino-like). Не pure return — иначе будет overfit под train period drift.

**Tie-break при близких objective values:** в пользу **меньшего количества trades** (более конservative — robust к regime change).

### Test window — frozen evaluation

После выбора best params на (train + validation):
- Apply на test window **без** дальнейшей подстройки.
- Сохранить per-trade outputs в `artifacts/walkforward/window_{N}/test_trades.csv`.
- Aggregate metrics в `artifacts/walkforward/window_{N}/test_metrics.json`.

### Reporting

`artifacts/walkforward_summary.json`:
```json
{
  "windows": [
    {
      "window_id": 1,
      "train": ["2021-04-27", "2022-09-30"],
      "validation": ["2022-10-01", "2023-03-31"],
      "test": ["2023-04-01", "2023-09-30"],
      "best_params_on_train_val": {...},
      "test_metrics": {
        "trades": 42,
        "return_pct": 3.2,
        "expectancy_R": 0.18,
        "max_dd_pct": 6.5,
        "profit_factor": 1.4,
        "winrate_pct": 47.6
      },
      "verdict": "pass" | "fail" | "marginal"
    }
  ],
  "aggregate": {
    "positive_windows": 4,
    "total_windows": 6,
    "mean_expectancy_R": 0.12,
    "median_expectancy_R": 0.10,
    "worst_dd_pct": 11.2,
    "param_stability_score": 0.65
  }
}
```

**`param_stability_score`** — насколько похожи best_params между соседними окнами. Считается как:
```
param_stability = 1 - mean(normalized_param_distance(W_i, W_{i+1}))
```

Если params сильно прыгают между окнами (`stability < 0.5`) — это **сильный сигнал overfit**, не реального edge.

## Acceptance criteria for v1

- [ ] 6 окон по 6 месяцев test каждое.
- [ ] Grid search на каждом окне с заданными параметрами.
- [ ] Cost-realistic backtest (см. cost_realistic_backtest_spec.md) подключён.
- [ ] `param_stability_score ≥ 0.6` — иначе предупредить о overfit.
- [ ] **3 из 6 test windows положительные** = green light для следующего шага (paper trading на live data).
- [ ] **5 из 6 положительные** = можно говорить о controlled-live micro pilot.
- [ ] **Все 6 положительные** = можно начинать FTMO simulation.
- [ ] Меньше 3 из 6 положительных = **закрываем эксперимент**, ищем другой подход.

## Anti-overfitting guards

1. **Не подсматривать в test** — даже визуально. После reveal результат заморожен.
2. **Один grid search per window** — не повторять с расширенной сеткой если первый не понравился.
3. **Logging seed** — random_state в Monte Carlo slippage = window_id, чтобы reproducible.
4. **Strict cutoff:** для каждого окна, никаких данных после `train_end` не используется в feature engineering.

## Estimated computation

- Grid: 6 × 5 × 5 × 5 × 2 = **1500 combos** per window
- 6 windows × 1500 combos = **9000 backtest runs**
- 1 backtest run на 4 года data ≈ 30–60 секунд на текущей машине
- Total: **75–150 часов CPU time**

**Optimization:** Параллелить через multiprocessing (4–8 workers). Сократит до 12–35 часов. Если совсем долго — narrow grid на 3 значения вместо 5 (= 729 combos, ~10× быстрее).

## Open questions for Codex

1. Где жить grid search'у — продолжение `optimize_strategy.py`, новый файл или внутри `run_training.py`?
2. Можем ли мы переиспользовать `auto_optimizer.py` как баз — он уже умеет проходить grid?
3. Размер train window (18 мес) — твоё мнение? Меньше = более responsive к regime change, больше = более стабильные params.
