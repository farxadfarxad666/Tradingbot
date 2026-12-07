"""Validated swing brick library (the portfolio's edge source)."""
from __future__ import annotations

from xauusd_system.research.daily_swing import DailySwingConfig
from xauusd_system.research.swing_ensemble import Brick

SENSITIVE_LIBRARY: list[Brick] = [
    Brick("daily_swing", 24, DailySwingConfig(breakout_lookback=10, trail_atr_mult=5.0, adx_min=18, both_directions=True)),
    Brick("h4_swing", 4, DailySwingConfig(breakout_lookback=12, trail_atr_mult=5.0, adx_min=18, both_directions=True)),
    Brick("h2_swing", 2, DailySwingConfig(breakout_lookback=20, trail_atr_mult=5.0, adx_min=25, both_directions=True)),
]
