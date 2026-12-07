"""EMA50/200 daily regime filter — the gold-optimal trend gate."""
from __future__ import annotations

from xauusd_system.indicators import ema
from xauusd_system.models import Candle
from xauusd_system.research.daily_swing import resample_daily

REGIME_BULL = 1
REGIME_BEAR = -1
REGIME_UNKNOWN = 0


def daily_regime(m15_candles: list[Candle], *, fast: int = 50, slow: int = 200) -> int:
    """Current gold trend regime from the daily EMA50/200 cross."""
    daily = resample_daily(m15_candles)
    if len(daily) < slow:
        return REGIME_UNKNOWN
    closes = [c.close for c in daily]
    e_fast = ema(closes, fast)[-1]
    e_slow = ema(closes, slow)[-1]
    return REGIME_BULL if e_fast > e_slow else REGIME_BEAR


def regime_allows(regime: int, direction: str) -> bool:
    """True if `direction` (BUY/SELL) is permitted in the given regime."""
    if regime == REGIME_UNKNOWN:
        return True
    if direction == "BUY":
        return regime == REGIME_BULL
    return regime == REGIME_BEAR
