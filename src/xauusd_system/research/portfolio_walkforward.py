"""Honest rolling walk-forward for the portfolio swing system.

The existing `walk_forward_*` helpers only SLICE a single, globally-fit config by
date — every window's parameters were chosen knowing the whole history, so it is
not out-of-sample. This module does the real thing per docs/rolling_walkforward_spec.md:

    train 18mo | validation 6mo | test 6mo  (step 6mo)

On each window it grid-searches the brick params on the train+validation slice,
FREEZES the winner, and measures it on the held-out TEST slice. The test slices
are never used for tuning, so their aggregate is the honest out-of-sample edge.
We also report parameter stability (do the chosen params jump window-to-window?
— a tell-tale of curve-fit).

    python -m xauusd_system.research.portfolio_walkforward

Cost note: scoring uses the same spread-only R as the rest of the backtest;
swap/slippage are still unmodeled, so even these OOS numbers are optimistic.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from xauusd_system.research.daily_swing import DailySwingConfig
from xauusd_system.research.portfolio import DEFAULT_SYMBOLS, instrument_trades
from xauusd_system.research.swing_ensemble import Brick

# Grid: the two most impactful (and most curve-fit-suspect) params. trail=5.0 is
# the current live value — the WF will reveal whether 5.0 is robustly chosen OOS.
GRID_TRAIL = [3.0, 4.0, 5.0, 6.0, 7.0]
GRID_ADX = [15, 18, 22, 25]
MIN_VAL_TRADES = 20  # don't pick a combo on a handful of lucky validation trades


def build_library(trail: float, adx: int) -> list[Brick]:
    """The D1/H4/H2/H1 brick set with a shared trail multiplier + ADX floor
    (per-brick breakout lookbacks kept as in the live library)."""
    return [
        Brick("daily_swing", 24, DailySwingConfig(breakout_lookback=10, trail_atr_mult=trail, adx_min=adx, both_directions=True)),
        Brick("h4_swing", 4, DailySwingConfig(breakout_lookback=12, trail_atr_mult=trail, adx_min=adx, both_directions=True)),
        Brick("h2_swing", 2, DailySwingConfig(breakout_lookback=20, trail_atr_mult=trail, adx_min=adx, both_directions=True)),
        Brick("h1_swing", 1, DailySwingConfig(breakout_lookback=24, trail_atr_mult=trail, adx_min=adx, both_directions=True)),
    ]


def _add_months(d: datetime, months: int) -> datetime:
    m = d.month - 1 + months
    return d.replace(year=d.year + m // 12, month=m % 12 + 1, day=1)


@dataclass
class Window:
    train_start: datetime
    val_start: datetime
    test_start: datetime
    test_end: datetime


def windows(start: datetime, end: datetime, train_m: int = 18, val_m: int = 6,
            test_m: int = 6, step_m: int = 6) -> list[Window]:
    out: list[Window] = []
    ts = start.replace(day=1)
    while True:
        vs = _add_months(ts, train_m)
        xs = _add_months(vs, val_m)
        xe = _add_months(xs, test_m)
        if xe > end:
            break
        out.append(Window(ts, vs, xs, xe))
        ts = _add_months(ts, step_m)
    return out


def _sum_r(trades, lo: datetime, hi: datetime, *, exit_before: datetime | None = None) -> tuple[float, int]:
    """Sum R of trades entering in [lo, hi). When `exit_before` is set, also require
    the trade to have EXITED before it — used for validation scoring so a trade that
    enters in validation but exits inside the test window (its P&L partly realized on
    test-period bars) cannot leak test information into combo selection (audit MED-1)."""
    sel = [t for t in trades if t.entry_time and lo <= t.entry_time < hi
           and (exit_before is None or (t.exit_time and t.exit_time < exit_before))]
    return sum(t.r_multiple for t in sel), len(sel)


def run_walkforward(symbols=None, candles_provider=None) -> dict:
    symbols = symbols or DEFAULT_SYMBOLS
    kw = {"candles_provider": candles_provider} if candles_provider else {}
    # 1) compute every grid combo's trades ONCE over full history
    combos = [(tr, ax) for tr in GRID_TRAIL for ax in GRID_ADX]
    trades_by_combo: dict[tuple, list] = {}
    span_lo = span_hi = None
    for tr, ax in combos:
        lib = build_library(tr, ax)
        all_t = []
        for s in symbols:
            all_t += instrument_trades(s, bricks=lib, **kw)
        trades_by_combo[(tr, ax)] = all_t
        for t in all_t:
            if t.entry_time:
                span_lo = t.entry_time if span_lo is None or t.entry_time < span_lo else span_lo
                span_hi = t.entry_time if span_hi is None or t.entry_time > span_hi else span_hi
    # the EXACT deployed config (PORTFOLIO_LIBRARY: heterogeneous adx 18/18/25/25 + the
    # per-brick lookbacks) — NOT a uniform (5.0, 18) grid point (audit M1). Benchmarked on
    # the same OOS test slices so the headline compares re-optimization vs what live runs.
    deployed_trades = []
    for s in symbols:
        deployed_trades += instrument_trades(s, **kw)  # bricks=None -> PORTFOLIO_LIBRARY
    if span_lo is None:
        return {"windows": [], "error": "no trades"}

    # 2) per window: pick the best combo on VALIDATION, score it on TEST
    wins = windows(span_lo, span_hi)
    rows = []
    oos_total = 0.0
    deployed_total = 0.0  # the EXACT live PORTFOLIO_LIBRARY on the same OOS test slices
    for w in wins:
        best, best_val = None, None
        for combo in combos:
            # validation must not see test-period P&L: require exit before test_start
            val_r, val_n = _sum_r(trades_by_combo[combo], w.val_start, w.test_start, exit_before=w.test_start)
            if val_n < MIN_VAL_TRADES:
                continue
            if best_val is None or val_r > best_val:
                best, best_val = combo, val_r
        if best is None:
            continue
        test_r, test_n = _sum_r(trades_by_combo[best], w.test_start, w.test_end)
        deployed_r, _ = _sum_r(deployed_trades, w.test_start, w.test_end)
        oos_total += test_r
        deployed_total += deployed_r
        rows.append({
            "test_period": f"{w.test_start:%Y-%m}->{w.test_end:%Y-%m}",
            "chosen_trail": best[0], "chosen_adx": best[1],
            "val_r": round(best_val, 1), "test_r": round(test_r, 1), "test_trades": test_n,
            "deployed_test_r": round(deployed_r, 1),
        })
    return {"windows": rows, "oos_total_r": round(oos_total, 1),
            "deployed_config_test_r": round(deployed_total, 1), "n_windows": len(rows)}


MIN_VAL_TRADES_PI = 8  # per-instrument windows have fewer trades than the portfolio


def run_per_instrument(symbols=None, candles_provider=None) -> dict:
    """Honest per-instrument tuning: each instrument picks its OWN (trail, adx) on
    its train+validation slice, FROZEN for its OOS test. Compared to the shared
    config on the SAME test slices. If per-instrument doesn't beat shared OOS, the
    extra degrees of freedom are just overfitting."""
    symbols = symbols or DEFAULT_SYMBOLS
    kw = {"candles_provider": candles_provider} if candles_provider else {}
    combos = [(tr, ax) for tr in GRID_TRAIL for ax in GRID_ADX]
    by_sc: dict[tuple, list] = {}
    span_lo = span_hi = None
    for s in symbols:
        for combo in combos:
            ts = instrument_trades(s, bricks=build_library(*combo), **kw)
            by_sc[(s, combo)] = ts
            for t in ts:
                if t.entry_time:
                    span_lo = t.entry_time if span_lo is None or t.entry_time < span_lo else span_lo
                    span_hi = t.entry_time if span_hi is None or t.entry_time > span_hi else span_hi
    if span_lo is None:
        return {"error": "no trades"}
    wins = windows(span_lo, span_hi)
    per_oos = shared_oos = 0.0
    chosen: dict[str, list] = {s: [] for s in symbols}
    test_by_sym: dict[str, float] = {s: 0.0 for s in symbols}
    for w in wins:
        for s in symbols:
            best, best_val = None, None
            for combo in combos:
                # validation excludes trades exiting in the test window (no leak, MED-1)
                vr, vn = _sum_r(by_sc[(s, combo)], w.val_start, w.test_start, exit_before=w.test_start)
                if vn < MIN_VAL_TRADES_PI:
                    continue
                if best_val is None or vr > best_val:
                    best, best_val = combo, vr
            if best is None:
                continue
            tr_r, _ = _sum_r(by_sc[(s, best)], w.test_start, w.test_end)
            sh_r, _ = _sum_r(by_sc[(s, (5.0, 18))], w.test_start, w.test_end)
            per_oos += tr_r
            shared_oos += sh_r
            test_by_sym[s] += tr_r
            chosen[s].append(best)
    return {"per_instrument_oos_r": round(per_oos, 1), "shared_oos_r": round(shared_oos, 1),
            "n_windows": len(wins), "chosen": chosen, "test_by_sym": {k: round(v, 1) for k, v in test_by_sym.items()}}


def main() -> None:  # pragma: no cover - CLI
    res = run_walkforward()
    print(f"=== HONEST WALK-FORWARD ({res['n_windows']} OOS test windows) ===", flush=True)
    print(f"{'test period':16} {'trail':>6} {'adx':>4} {'val_R':>8} {'test_R':>8} {'trades':>7}", flush=True)
    for r in res["windows"]:
        print(f"{r['test_period']:16} {r['chosen_trail']:>6} {r['chosen_adx']:>4} "
              f"{r['val_r']:>8} {r['test_r']:>8} {r['test_trades']:>7}", flush=True)
    print(f"\nOOS total R (re-optimized each window):     {res['oos_total_r']}", flush=True)
    print(f"Deployed PORTFOLIO_LIBRARY test R (live cfg): {res['deployed_config_test_r']}", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
