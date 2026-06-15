"""Honest ML meta-filter experiment: can a model predict which trend signals
follow through, and does FILTERING them beat taking them all — out of sample?

Meta-labeling (Lopez de Prado): the trend system generates the signal; a model
trained on entry features (ADX, normalized volatility, EMA spread, momentum,
timeframe, time-of-day, direction) predicts win probability. We FILTER out the
low-probability signals and compare OOS test R vs taking every signal. Strict
walk-forward (train -> validation picks the threshold -> frozen test). If the
filter doesn't beat 'take all' on the test slices, it's overfitting — discard.

    python -m xauusd_system.research.portfolio_ml_filter
"""
from __future__ import annotations

from bisect import bisect_right

from xauusd_system.indicators import adx, atr, ema
from xauusd_system.research import db
from xauusd_system.research.daily_swing import resample_timeframe
from xauusd_system.research.portfolio import DEFAULT_SYMBOLS, instrument_trades
from xauusd_system.research.portfolio_costs import load_swap_table
from xauusd_system.research.portfolio_walkforward import windows

_TF_H = {"D1": 24, "H4": 4, "H2": 2, "H1": 1}


def _features(window, direction: str) -> list[float]:
    closes = [c.close for c in window]
    px = closes[-1]
    ef = ema(closes, 20)[-1]
    es = ema(closes, 50)[-1]
    a = atr(window[-30:], 14)
    adx_v = adx(window[-30:], 14)
    roc = (px - closes[-10]) / closes[-10] if len(closes) > 10 and closes[-10] else 0.0
    d = 1.0 if direction == "BUY" else -1.0
    return [
        adx_v,                                  # trend strength
        a / px if px else 0.0,                  # normalized volatility
        (ef - es) / px * d if px else 0.0,      # trend alignment (signed by direction)
        roc * d,                                # momentum in trade direction
        d,                                      # direction
    ]


def build_dataset(symbols=None, swap_table=None):
    symbols = symbols or DEFAULT_SYMBOLS
    swap_table = swap_table or load_swap_table()
    X, y, R, T = [], [], [], []
    for s in symbols:
        m15 = db.load_ohlc(s, "M15")
        tf_bars = {h: resample_timeframe(m15, h) for h in set(_TF_H.values())}
        tf_times = {h: [b.time for b in tf_bars[h]] for h in tf_bars}
        for t in instrument_trades(s, swap_table=swap_table):
            h = _TF_H.get(t.timeframe)
            if not h or not t.entry_time:
                continue
            idx = bisect_right(tf_times[h], t.entry_time) - 1
            if idx < 50:
                continue
            window = tf_bars[h][: idx + 1]
            feat = _features(window, t.direction)
            feat += [t.entry_time.hour, t.entry_time.weekday(), float(h)]
            X.append(feat)
            y.append(1 if t.r_multiple > 0 else 0)
            R.append(t.r_multiple)
            T.append(t.entry_time)
    return X, y, R, T


def run(symbols=None) -> dict:
    import numpy as np
    from sklearn.ensemble import GradientBoostingClassifier

    X, y, R, T = build_dataset(symbols)
    X = np.array(X, dtype=float)
    y = np.array(y)
    R = np.array(R, dtype=float)
    span_lo, span_hi = min(T), max(T)
    wins = windows(span_lo, span_hi)
    filt_oos = take_all_oos = 0.0
    kept = total = 0
    for w in wins:
        tr = np.array([w.train_start <= t < w.val_start for t in T])
        va = np.array([w.val_start <= t < w.test_start for t in T])
        te = np.array([w.test_start <= t < w.test_end for t in T])
        if tr.sum() < 50 or va.sum() < 20 or te.sum() < 20:
            continue
        clf = GradientBoostingClassifier(max_depth=2, n_estimators=80, learning_rate=0.05)
        clf.fit(X[tr], y[tr])
        # pick the probability threshold that maximizes VALIDATION R of kept trades
        pv = clf.predict_proba(X[va])[:, 1]
        best_th, best_vr = 0.0, -1e9
        for th in np.quantile(pv, np.linspace(0, 0.8, 17)):
            keep = pv >= th
            vr = R[va][keep].sum()
            if vr > best_vr:
                best_th, best_vr = th, vr
        # apply frozen threshold to the held-out TEST slice
        pt = clf.predict_proba(X[te])[:, 1]
        keep = pt >= best_th
        filt_oos += R[te][keep].sum()
        take_all_oos += R[te].sum()
        kept += int(keep.sum())
        total += int(te.sum())
    return {"filter_oos_r": round(filt_oos, 1), "take_all_oos_r": round(take_all_oos, 1),
            "n_windows": len(wins), "kept": kept, "total": total}


def main() -> None:  # pragma: no cover
    r = run()
    print(f"=== ML META-FILTER (OOS test, {r['n_windows']} окон) ===")
    print(f"  фильтр (ML отбирает): {r['filter_oos_r']:+} R  (взято {r['kept']}/{r['total']} сделок)")
    print(f"  брать ВСЁ (без ML):   {r['take_all_oos_r']:+} R")
    diff = r["filter_oos_r"] - r["take_all_oos_r"]
    print(f"  разница: {diff:+.1f} R -> {'ФИЛЬТР ЛУЧШЕ, оставляем' if diff > 0 else 'фильтр ХУЖЕ — переподгонка, отбрасываем'}")


if __name__ == "__main__":  # pragma: no cover
    main()
