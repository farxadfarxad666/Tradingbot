# Stress-Test Protocol — Historical Crisis Survival

**Owner:** Claude (spec) → Codex (implementation).
**Status:** P1, после cost-realistic backtest.
**Goal:** прогнать стратегию через известные исторические кризисы и убедиться что max drawdown остаётся в приемлемых границах. Это gate перед FTMO challenge или real-money pilot.

## Why this matters

Walk-forward на 6-месячных окнах покрывает регулярный flow. Но **кризисы** (covid 2020, инфляция 2022, banking 2023, yen unwind 2024) — это tail events которые могут одним днём убить аккаунт даже у стратегии с положительным expectancy.

XAUUSD особенно подвержен:
- COVID 2020-03: золото упало на $200 за 3 дня (margin call panic, sell-everything), потом выросло на $400.
- Russia 2022-Q1: золото +$220 за неделю на geopolitical premium, потом резкий откат.
- SVB March 2023: золото +$200 за 2 недели на flight to safety.
- Yen carry unwind Aug 2024: золото −$150 за 2 дня на forced liquidations.

Если стратегия в любом из этих окон даёт DD >15%, она **не готова** к prop firm rules (FTMO daily limit обычно 5%, total 10%).

## Crisis windows

| Crisis | Window | Why | Expected impact |
|---|---|---|---|
| COVID flash crash | 2020-03-09 → 2020-03-23 | Forced liquidation across all assets, gold sold first | Huge whipsaw, spread blow-up |
| Russia / inflation spike | 2022-02-21 → 2022-03-14 | War start, safe-haven rally, then profit-taking | One-direction trends with violent reversals |
| SVB / banking | 2023-03-08 → 2023-03-24 | Banking crisis, flight to safety | Slow grind up, no clean trend |
| Yen carry unwind | 2024-08-01 → 2024-08-09 | Forced JPY unwind, all assets sold | Sharp drop in everything including gold |
| FOMC mega-surprise (если найдём) | 2022-06-15 ±3d | 75bp hike vs 50bp expected | Single-day reversal, news gate test |

## Test procedure

For each crisis window:

1. **Run backtest** on the window with cost-realistic spread model (especially important — spreads in crisis are 5–10× normal).
2. **Measure:**
   - Number of trades attempted
   - Number of trades blocked (and by which gate)
   - Realized PnL per trade
   - Max intraday drawdown
   - Max overnight gap loss
   - Spread distribution (mean, p95, max during window)
3. **Replay** the same window with **paper-only** signals (no trades, just journal) and compare: which trades **would have been blocked** by `_spread_veto`, news gate, `min_signal_score=95`?

## Pass / Fail criteria

For a strategy to be **stress-test passed**:

- [ ] No single window with DD > 15% (relative to start-of-window equity).
- [ ] No single trade with realized loss > 3% (i.e., stop-loss worked).
- [ ] News gate blocked at least 80% of `event_now` window trades.
- [ ] Spread gate blocked at least 50% of trades when spread > 60 points.
- [ ] Total return across all 5 crisis windows ≥ −5% (cumulative; can be negative but not catastrophic).
- [ ] **No orphan trades** during crisis windows (anti-regression check).

## Failure modes to watch for

1. **Pyramiding in crisis:** if pyramiding veto fails, multiple bad add-ons can compound losses 3–5×. Specifically check trades opened within 30 min of a major reversal.
2. **Spread arbitrage gone wrong:** during covid 2020, XAUUSD spread on retail brokers hit 300+ points for hours. If `_spread_veto` doesn't catch this, entries at panicked prices = guaranteed loss.
3. **News gate bypass via rectangle_breakout:** the override at `risk.py:411-423` is **especially dangerous** in crisis windows. Specifically check FOMC Jun 2022 if it falls into a window.
4. **Holiday rollover:** Russia crisis Feb 24, 2022 was a Thursday — Friday close-to-Monday gap of $80 in gold. Did system close before? Did SL trigger correctly?

## Reporting

`artifacts/stress_test/crisis_{name}_{date}.json`:
```json
{
  "crisis_id": "covid_flash_2020_03",
  "window": ["2020-03-09", "2020-03-23"],
  "trades_attempted": 18,
  "trades_executed": 4,
  "block_reasons": {
    "spread_veto": 8,
    "news_gate": 3,
    "min_signal_score": 2,
    "max_open_positions": 1
  },
  "realized_pnl_pct": -2.3,
  "max_drawdown_pct": 4.1,
  "max_overnight_gap_loss_pct": 1.2,
  "spread_stats": {
    "mean_points": 87.4,
    "p95_points": 215,
    "max_points": 340
  },
  "verdict": "pass" | "fail",
  "warnings": []
}
```

`artifacts/stress_test_summary.md` — markdown overview of all crisis windows + verdict.

## What this gates

- ✗ Fail any window with DD > 15% → **не торгуем real money** до пересмотра risk параметров.
- ✗ Fail spread gate test → **fix _spread_veto** перед FTMO challenge (иначе сольёшь challenge на rollover).
- ✗ Fail news gate test → **убрать rectangle_breakout exception** (см. news exception fix в roadmap).
- ✓ Pass all → green light для paper trading на live data (Phase 2 in Claude's original timeline).
- ✓ Pass all + walk-forward 5/6 positive → green light для controlled-live micro size.
- ✓ Pass all + walk-forward 6/6 → можно открывать FTMO challenge account.

## Open questions for Codex

1. Tick-level data за 2020-03 у нас вообще есть в MT5 history? Если нет — придётся ограничиться M1 OHLC + synthetic spread model.
2. Holiday calendar для тех лет — нужен ли отдельный feed, или достаточно проверить `weekday` и market open hours?
3. Стресс-тест должен быть отдельным CLI command или частью `run_backtest.py --stress`?
