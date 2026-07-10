"""proximity_report freshness gate: a symbol whose newest bar is older than
max_age_hours must be HIDDEN (a dead feed's levels are a frozen snapshot, not
live info), while a fresh symbol keeps its rows."""
from datetime import datetime, timedelta, timezone

from xauusd_system.models import Candle
from xauusd_system.research.portfolio_breakout_monitor import proximity_report


def _m15(last_bar_age_hours: float, n: int = 6000) -> list[Candle]:
    end = datetime.now(timezone.utc) - timedelta(hours=last_bar_age_hours)
    out = []
    px = 100.0
    for i in range(n):
        t = end - timedelta(minutes=15 * (n - 1 - i))
        px += 0.01 if i % 3 else -0.01  # mild wiggle so ATR/ADX are non-degenerate
        out.append(Candle(time=t, open=px, high=px + 0.05, low=px - 0.05,
                          close=px + 0.02, tick_volume=10))
    return out


def test_stale_symbol_hidden_fresh_symbol_shown():
    data = {"FRESH": _m15(1.0), "DEAD": _m15(240.0)}  # 1h old vs 10 days old

    rows = proximity_report(["FRESH", "DEAD"],
                            candles_provider=lambda s, tf="M15": data[s])
    syms = {r["symbol"] for r in rows}
    assert "FRESH" in syms
    assert "DEAD" not in syms


def test_weekend_gap_survives():
    # ~49h gap (Friday close -> Sunday evening) must NOT hide a healthy market
    rows = proximity_report(["W"], candles_provider=lambda s, tf="M15": _m15(49.0))
    assert {r["symbol"] for r in rows} == {"W"}
