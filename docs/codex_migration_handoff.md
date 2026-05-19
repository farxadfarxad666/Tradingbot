# Codex Migration Handoff — что осталось сделать

## 2026-05-19 Codex documentation update

This handoff is partially historical. Current code/docs now include:

- Runtime risk modes: `safe`, `normal`, `berserk`.
- Balance risk policies for `$200`, `$1,000`, `$100,000`, `$200,000`.
- Runtime trade-count caps default to `0` meaning disabled.
- Demo/real split is removed from risk policy; `require_demo_account=false`.
- MT5 broker metrics are current-sync based: use `/mt5/deals/sync` then `/deals/analytics?current_only=true`.
- Stale SQLite deal rows are kept for audit and excluded from current broker metrics.
- Dashboard exposes `/entry-conditions`, risk controls, balance policy buttons, and supervisor restart.
- Full test suite after current-only MT5 analytics landed: `201 passed`.

Do not treat old all-journal PnL as live edge. Current MT5-visible broker history is the authoritative performance source.

**Created:** 2026-05-14 by Claude after session marathon.
**Audience:** Codex (или будущий Claude returning к проекту).
**Status:** Все critical safety patches landed (185 tests green). Ниже — то что осталось.

## Контекст в одном абзаце

За сегодняшнюю сессию закрыли: news exception removal, LONG fundamental penalty fix, AI conditional scoring (provider tag gating), monitor critical/degraded split, session gate direction-aware (SELL blocked at 18,21 UTC), 3 risk modes restored (`safe`, `normal`, `berserk`) with editable controls only for `berserk`/`custom`, `mt5_connector.py` UTC fix, safe RiskConfig defaults в коде. Pattern detector подтверждает structural edge: bear_pyramid 57 trades +611 PnL / killer 5 trades −212.

**Что НЕ закрыто** — список ниже, в порядке приоритета.

---

## P0 — обязательно перед real money pilot

### 1. Dashboard `session_blocked` counter
**Spec:** `docs/session_gate_dashboard_spec.md`
**Effort:** ~2.5 часа
**Files:**
- `src/xauusd_system/journal.py` — добавить 3 query helpers: `count_session_blocked()`, `latest_session_blocked()`, `session_blocked_by_hour()`
- `src/xauusd_system/dashboard.py` — `build_session_gate_status(journal, config)`
- `src/xauusd_system/api/server.py` — добавить `session_gate` в `/dashboard` response
- HTML template в `server.py` — render панель

**Acceptance:** Отдельная top-level секция в dashboard JSON `session_gate.{enabled, blocked_today, blocked_last_7d, blocked_last_30d, blocked_by_reason, last_blocked}`. Breakdown по reason: `session_hour`, `late_day_pyramid`, etc.

---

### 2. Fundamental → MT5 migration (полное удаление FRED)
**Spec:** `docs/fundamental_mt5_migration_spec.md`
**Effort:** ~5 часов
**Phases:**

**Phase 0b (manual, Farhad):** revoke FRED_API_KEY на fred.stlouisfed.org

**Phase 1 — new collectors:**
- Создать `src/xauusd_system/data/mt5_dxy_basket.py` с ICE formula (EURUSD/GBPUSD/USDJPY/USDCAD/USDSEK/USDCHF). Graceful failure если symbol missing.
- Переписать `src/xauusd_system/data/fundamental_collector.py` на MT5-only:
  - DXY → forex basket
  - `us10y_trend` → MT5 calendar "10-Year Note Auction" actual
  - `inflation_surprise` → CPI/Core CPI/PCE actual−forecast normalized
  - `jobs_surprise` → Non-Farm Payrolls / Initial Jobless Claims
  - `fed_bias` → "Fed Interest Rate Decision" actual−previous normalized
  - `real_yield_trend` → proxy `us10y_actual − cpi_y_y_actual` (per Codex 13:44, `FUNDAMENTAL_REAL_YIELD_MODE=proxy|zero|direct_tips`, default proxy, fallback zero, source-tag в journal)

**Phase 2 — callers update:**
- `src/xauusd_system/monitor.py:11-12` — remove `FredReleaseCalendarCollector` import
- `src/xauusd_system/api/server.py:38, 41` — same
- `src/xauusd_system/data/collect.py:6, 9-11` — remove `BlsDataCollector`, `ExternalEconomicCalendarCollector`, `FredReleaseCalendarCollector`
- `tests/test_monitor.py` — update mock to skip FRED

**Phase 3 — deletion (ТОЛЬКО после Phase 2 green tests):**
- Delete `src/xauusd_system/data/fred_release_calendar.py`
- Delete `src/xauusd_system/data/bls_collector.py`
- Delete `src/xauusd_system/data/external_calendar_collector.py`
- Delete `tests/test_fred_release_calendar.py`
- Delete `tests/test_external_calendar_collector.py`
- Delete `FRED_API_KEY` line из `.env` и `.env.example`
- Update `README.md` (убрать FRED references)

**Phase 4 — validation:**
- A/B compare на 76 matched trades: fundamental_agent.confidence старое vs новое → должно быть в пределах ±15% (artifact: `artifacts/fundamental_ab_compare.csv`)
- Walk-forward backtest (когда rolling walk-forward landed)

**Acceptance:**
- `python -m xauusd_system.data.collect fundamentals` отрабатывает без FRED
- `monitor` сервис запускается без FRED ImportError
- `api/server.py` запускается без FRED ImportError
- Full pytest зелёный
- `.env` не содержит FRED_API_KEY

---

### 3. Decision provenance
**Effort:** ~3 часа
**Goal:** каждый journal'ed decision должен быть **полностью реконструируемый**.

**Add to `journal.record_decision()`:**
```python
payload["provenance"] = {
    "config_snapshot": asdict(config.risk),
    "risk_mode": "berserk",  # or whatever current
    "git_sha": _read_git_sha(),  # try/except → "unknown" if no .git
    "strategy_version": "1.0.0",  # bump on major logic change
    "horizon": trading_horizon.value,
    "source_pid": os.getpid(),
    "source_hostname": socket.gethostname(),
    "python_version": sys.version,
}
```

**Why:** без этого post-mortem на losing trade невозможен — нельзя восстановить какие гейты были включены, какой regime, какая версия кода.

**Acceptance:**
- Каждое `decisions.payload_json` содержит `provenance` key
- `provenance.git_sha` валидный hash или "unknown"
- Test verifies presence

---

### 4. Aggregator raw math в journal
**Effort:** ~1 час
**Goal:** post-mortem на CompositeSignal.score возможен.

**Currently:** journal только финальный `score` (after all bonuses/penalties).
**Need:** `raw_score`, `direction_source` ("technical" | "gold_regime"), `agreement_bonus`, `conflict_penalty`, `cap_applied` per decision.

**Where:** `aggregator.py:combine()` extend `CompositeSignal.forecast["components"]` (уже частично есть в `_forecast()`) → propagate в journal payload.

**Acceptance:** для любого historical decision можно восстановить: какой agent дал direction, какие bonuses сработали, какой final score.

---

## P1 — для edge validation

### 5. Cost-realistic backtest implementation
**Spec:** `docs/cost_realistic_backtest_spec.md`
**Effort:** ~8-12 часов
**Goal:** заменить `backtest.py:43` fixed `spread=0.47` на variable spread + commission + swap + slippage.

**Key changes:**
- Variable spread from MT5 tick history (`mt5.copy_ticks_range`)
- Commission $5/lot/side для XM Zero (constant в BacktestConfig)
- Swap from `mt5.symbol_info().swap_long/short`
- Slippage Monte Carlo σ=0.5×spread по spread classes

**Acceptance:**
- Re-run approved LONG+SHORT (текущие +25.94%) → результат в диапазоне −5% до +12%
- Walk-forward 2026 переоценить с реалистичными costs
- Artifact `artifacts/backtest_costs_v1_vs_legacy.md`

---

### 6. Honest rolling walk-forward
**Spec:** `docs/rolling_walkforward_spec.md`
**Effort:** ~12-35 часов CPU + ~5 часов dev
**Goal:** заменить one-shot split на 6 окон с переоптимизацией параметров per window.

**Schedule:**
- Window 1: train 2021-04 → 2022-09, val 2022-10 → 2023-03, **test 2023-04 → 2023-09**
- ... (6 окон total, 6 месяцев test каждое)

**Grid search per window:**
- min_signal_score, atr_stop_multiplier, take_profit_r_multiple, min_adx, fundamental_penalty_active
- Objective: `expectancy_R × sqrt(trades) / max_drawdown` (Sortino-like)

**Acceptance:**
- `param_stability_score ≥ 0.6` (else overfit warning)
- 3 из 6 windows positive = paper trading green light
- 5 из 6 positive = controlled-live micro pilot
- 6 из 6 positive = FTMO ready

---

### 7. Stress test crisis windows
**Spec:** `docs/stress_test_protocol.md`
**Effort:** ~4-6 часов
**Goal:** прогнать стратегию через 5 исторических кризисов:
- COVID flash crash (2020-03-09 → 2020-03-23)
- Russia / inflation spike (2022-02-21 → 2022-03-14)
- SVB / banking (2023-03-08 → 2023-03-24)
- Yen carry unwind (2024-08-01 → 2024-08-09)
- FOMC mega-surprise (2022-06-15 ±3d)

**Pass criteria:**
- No window with DD > 15%
- No single trade with loss > 3%
- News gate blocked ≥80% of `event_now` window trades
- Spread gate blocked ≥50% of trades when spread > 60 points
- Total return across 5 windows ≥ −5% (cumulative)

**Acceptance:** Artifact `artifacts/stress_test/crisis_{name}.json` для каждого + `artifacts/stress_test_summary.md`.

---

### 8. Live/backtest signal contract
**Effort:** ~8 часов
**Goal:** один источник signal — `TradingEngine.evaluate_once()` — используется и в live, и в backtest.

**Current state:**
- `trader_loop.py` → `TradingEngine.evaluate_once()` ✓ live
- `research/backtest.py` → имеет свою `_strict_signal()` логику ✗ backtest

**Refactor:**
- `research/backtest.py` использует `TradingEngine.evaluate_once()` для каждой candle
- Mocking для tick.time, snapshot, account state
- Same agents, same aggregator, same risk_engine

**Acceptance:**
- На том же 2026 forward window: backtest signals ≈ replayed live signals (~95% overlap)
- Artifact `artifacts/live_vs_backtest_signal_overlap.csv`

---

## P2 — после P0+P1

### 9. Smart anti-pyramid (per Codex 11:46)
**Effort:** ~2 часа
**Current:** `risk.py:_pyramiding_veto()` — простая RSI + M15 structure veto.
**Goal:** добавить smart criteria:
- `basket_floating_pnl >= 0` — не пирамидим в минусующий basket
- `first_position_protected_at_breakeven` — первая позиция уже на BE
- `regime_confidence >= 80` — `gold_regime.confidence` высокая
- `no_conflict_from_core_agents` — `gold_regime` + `fundamental` соглашаются

**Acceptance:** test + simulator показывает что anti-pyramid экономит PnL на choppy days.

---

### 10. SELL/BUY asymmetry audit (после LONG penalty fix)
**Effort:** ~1 час
**Goal:** на NEW data после fix — verify что LONG branch реально работает.

**Method:** run `pattern_detector --matched-only` на следующих 30 trades. Если 70/6 ratio сохранилось → есть другой bug. Если 50/50 ratio восстановился → fix работает.

**Acceptance:** report в `artifacts/sell_buy_audit_post_fix.json`.

---

### 11. `model_ranked_indicator` BUY-only — documentation or symmetry
**Effort:** ~1 час (doc) or ~3 часа (symmetric)
**Current:** на SELL breakdown возвращает NEUTRAL (асимметричный).
**Options:**
- (a) Documentation only — это намеренный research result, оставить как есть
- (b) Add SELL logic симметрично — agent торгует обе стороны

**Decision:** требует A/B на исторических данных.

---

### 12. Direction ensemble override path (architectural)
**Effort:** ~4 часа
**Current:** direction решает только `technical` (или `gold_regime` fallback). Если ensemble (fundamental + political + gold_regime) против technical → только NO_TRADE, не flip.
**Proposal:** когда `conflict_penalty > 2 × agreement_bonus` → flip direction to consensus.
**Risk:** может дестабилизировать current edge. Сделать только после walk-forward validation.

---

## P3 — nice-to-have

### 13. Cost of operation tracking
- OpenAI token cost per decision (already in API response `usage`)
- VPS cost / accepted_trade_count
- Data refresh API call cost
- Monthly report endpoint

### 14. Position sizing — adaptive
- Replace fixed `risk_per_trade_pct` с Kelly fraction × regime confidence
- Rolling winrate from journal (last 100 trades)
- Cap at 0.25× full Kelly

### 15. Mean-reversion module
- New agent для chop/range regimes (когда gold_regime != trend)
- Symmetric BUY/SELL on M15 support/resistance

### 16. ATR from H1 (not M15)
- `risk.py:_extract_atr()` сейчас читает `atr_m15`
- Для trend trades H1 ATR более стабилен

---

## Что ОБЯЗАТЕЛЬНО Farhad'у вручную

1. **Revoke `FRED_API_KEY`** на fred.stlouisfed.org (когда удобно, не критично пока live не включён)
2. **Verify `gpt-5.4-mini`** — это валидная модель на твоём OpenAI аккаунте или опечатка? Audit показал 1197 real responses, выглядит валидно. Если опечатка → поменять на `gpt-4o-mini`.
3. **Backup `data/journal/trades.sqlite3`** перед next major migration. Это золото проекта.

---

## Снижение технического долга — рекомендация порядка

Если делать ОДНУ thing per session:

| Session | Task | Why first |
|---|---|---|
| 1 | Decision provenance | Foundation для всего debugging |
| 2 | Aggregator raw math в journal | Поддерживает provenance |
| 3 | Dashboard session_blocked counter | UX win, малый effort |
| 4 | Fundamental MT5 migration Phase 0b + 1 | Security + reliability win |
| 5 | Fundamental Phase 2-3 + delete FRED | Завершение miграции |
| 6 | Cost-realistic backtest | Edge validation foundation |
| 7 | Honest rolling walk-forward | Real edge proof |
| 8 | Stress test crisis windows | Pre-FTMO gate |
| 9 | Live/backtest signal contract | Trust validation |
| 10 | Smart anti-pyramid | EV improvement |

---

## Контекст ссылки

- `docs/cost_realistic_backtest_spec.md` — variable spread + slippage spec
- `docs/rolling_walkforward_spec.md` — 6-window rolling walk-forward
- `docs/stress_test_protocol.md` — crisis windows pass criteria
- `docs/fundamental_mt5_migration_spec.md` — FRED removal plan
- `docs/ai_conditional_scoring_spec.md` — AI weight gating (already implemented, references)
- `docs/session_gate_dashboard_spec.md` — session counter dashboard
- `src/xauusd_system/research/pattern_detector.py` — structural edge classifier
- `src/xauusd_system/research/session_gate_simulator.py` — policy A/B simulator
- `src/xauusd_system/research/session_analysis.py` — by-hour journal analytics
- `src/xauusd_system/research/ai_provider_audit.py` — AI status diagnostic

`agent_bridge/bridge.md` — full conversation history. Last Claude block 16:30.

---

## TL;DR

Все safety-critical patches landed. System теперь:
- блокирует known killer pattern (session gate)
- не даёт mock AI fake confidence (conditional scoring)
- не даёт single agent обходить FOMC (news exception removed)
- работает при degraded advisory data (monitor split)
- LONG branch unblocked (penalty fix)
- safe defaults в коде (Codex update)

Что осталось — это **validation + observability + edge polish**, не safety. Бизнес-критичный путь:

```
Decision provenance → Cost-realistic backtest → Rolling walk-forward → Stress test → FTMO
```

Без cost-realistic + walk-forward — никакого real money. Без stress test — никакого FTMO. Это последовательная цепь, не параллельная.
