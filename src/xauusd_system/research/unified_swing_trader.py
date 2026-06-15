"""Validated swing brick library (the portfolio's edge source).

The more-sensitive, walk-forward-validated brick set: looser daily & H4 params
plus the H2 brick. trail_atr_mult=5.0 (max-profit) — a looser trailing stop lets
winners run the full trend instead of being cut early (trail5 beat trail3 in all
6 OOS windows at the same drawdown). The regime filter (longs in bull / shorts
in bear) keeps it out of counter-trend. `portfolio.py` builds PORTFOLIO_LIBRARY
on top of this.
"""
from __future__ import annotations

from xauusd_system.research.daily_swing import DailySwingConfig
from xauusd_system.research.swing_ensemble import Brick

SENSITIVE_LIBRARY: list[Brick] = [
    Brick("daily_swing", 24, DailySwingConfig(breakout_lookback=10, trail_atr_mult=5.0, adx_min=18, both_directions=True)),
    Brick("h4_swing", 4, DailySwingConfig(breakout_lookback=12, trail_atr_mult=5.0, adx_min=18, both_directions=True)),
    Brick("h2_swing", 2, DailySwingConfig(breakout_lookback=20, trail_atr_mult=5.0, adx_min=25, both_directions=True)),
]
