"""Breakout-proximity monitor: which instrument/timeframe is closest to firing.

For every portfolio instrument x brick it reconstructs the level the swing entry
watches — the N-bar prior high in an uptrend (BUY) or prior low in a downtrend
(SELL) — and reports how far current price is from breaking it (in % and in ATR),
whether ADX and the daily regime filter would allow the entry, and ranks the
closest. A negative distance means price has already crossed the level (waiting
on a fresh bar close / ADX). Run once or with --loop N seconds.

    python -m xauusd_system.research.portfolio_breakout_monitor
    python -m xauusd_system.research.portfolio_breakout_monitor --loop 300
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

from xauusd_system.indicators import adx, atr, ema
from xauusd_system.research import db
from xauusd_system.research.daily_swing import resample_timeframe
from xauusd_system.research.portfolio import DEFAULT_SYMBOLS, PORTFOLIO_LIBRARY
from xauusd_system.research.portfolio_trader_loop import _regime


def proximity_report(symbols=None, bricks=None, *, candles_provider=db.load_ohlc,
                     max_age_hours: float = 72.0) -> list[dict]:
    symbols = symbols or DEFAULT_SYMBOLS
    bricks = bricks or PORTFOLIO_LIBRARY
    now = datetime.now(timezone.utc)
    rows: list[dict] = []
    for sym in symbols:
        try:
            m15 = candles_provider(sym, "M15")
        except Exception:
            continue
        if len(m15) < 5000:
            continue
        # HIDE dead feeds: a symbol whose newest DB bar is older than max_age_hours is
        # not tradable here (broker dropped it / sync dead) — its levels would be a
        # frozen snapshot masquerading as live (e.g. NATGAS after the broker switch).
        # 72h passes a normal weekend gap; a weekday-dead feed ages out and disappears.
        if (now - m15[-1].time).total_seconds() > max_age_hours * 3600:
            continue
        regime = _regime(m15)
        for b in bricks:
            cfg = b.config
            tf = resample_timeframe(m15, b.timeframe_hours)
            warmup = max(cfg.ema_slow, cfg.breakout_lookback, cfg.adx_period + 1)
            if len(tf) <= warmup:
                continue
            closes = [c.close for c in tf]
            ef = ema(closes, cfg.ema_fast)[-1]
            es = ema(closes, cfg.ema_slow)[-1]
            adx_v = adx(tf[-(2 * cfg.adx_period + 1):], cfg.adx_period)
            atr_v = atr(tf[-(2 * cfg.atr_period + 1):], cfg.atr_period)
            if atr_v <= 0:
                continue
            close = tf[-1].close
            window = tf[-1 - cfg.breakout_lookback: -1]
            prior_high = max((c.high for c in window), default=tf[-1].high)
            prior_low = min((c.low for c in window), default=tf[-1].low)
            up = ef > es
            if up:
                direction, level, dist = "BUY", prior_high, prior_high - close
            elif cfg.both_directions:
                direction, level, dist = "SELL", prior_low, close - prior_low
            else:
                continue  # downtrend but brick is long-only
            reg_ok = regime == 0 or (regime == 1) == (direction == "BUY")
            rows.append({
                "symbol": sym, "brick": b.name, "direction": direction,
                "close": close, "level": level, "dist_pct": dist / close * 100.0,
                "dist_atr": dist / atr_v, "adx": adx_v, "adx_min": cfg.adx_min,
                "adx_ok": adx_v >= cfg.adx_min, "regime_ok": reg_ok,
            })
    # closest-to-firing first, among regime-allowed rows
    rows.sort(key=lambda r: (not r["regime_ok"], r["dist_atr"]))
    return rows


def _print(rows: list[dict], top: int) -> None:
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    shown = [r for r in rows if r["regime_ok"]][:top]
    print(f"[{stamp}] breakout proximity (regime-allowed, closest first):", flush=True)
    print(f"  {'sym':8} {'tf':12} {'dir':4} {'to_break':>9} {'ATR':>6} {'ADX':>11} {'статус'}", flush=True)
    for r in shown:
        atr_lbl = f"{r['dist_atr']:+.2f}"
        adx_lbl = f"{r['adx']:.0f}/{r['adx_min']:.0f}{'ok' if r['adx_ok'] else 'x '}"
        if r["dist_atr"] <= 0 and r["adx_ok"]:
            status = "ПРОБОЙ — готов"
        elif r["dist_atr"] <= 0:
            status = "пробил, ждёт ADX"
        elif r["dist_atr"] <= 0.5:
            status = "близко"
        else:
            status = ""
        print(f"  {r['symbol']:8} {r['brick']:12} {r['direction']:4} "
              f"{r['dist_pct']:>+8.2f}% {atr_lbl:>6} {adx_lbl:>11} {status}", flush=True)


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI
    p = argparse.ArgumentParser(description="Breakout-proximity monitor for the portfolio")
    p.add_argument("--loop", type=int, default=0, help="seconds between reports (0 = run once)")
    p.add_argument("--top", type=int, default=12, help="how many closest rows to show")
    args = p.parse_args(argv)

    def _once() -> None:
        _print(proximity_report(), args.top)

    if args.loop <= 0:
        _once()
        return
    while True:
        try:
            _once()
        except Exception as exc:
            print(f"breakout monitor error={type(exc).__name__}: {exc}", flush=True)
        time.sleep(args.loop)


if __name__ == "__main__":  # pragma: no cover
    main()
