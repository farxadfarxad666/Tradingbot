"""Cost model — variable spread, commission, swap, slippage for cost-realistic backtest.

Module to be plugged into `backtest.py` (Codex implementation, ~8-12h).
This file provides the layout / contract / data loaders Codex can use directly.

Spec: `docs/cost_realistic_backtest_spec.md`.
"""
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Iterable


# Per-session spread bands (p25, p75) for XAUUSD on XM.
# CALIBRATED from journal `decisions.spread_at_send` via `spread_calibration.py`
# (2026-05-15 run on 115 real samples).
# Finding: XM XAUUSD spread is REMARKABLY STABLE at ~48 points across all sessions,
# unlike major-currency pairs which have wide session variance.
# Original hand-estimated bands (20-30 NY, 35-55 asian, etc) were WRONG — under-estimated.
# Re-run `spread_calibration.py` periodically to keep these in sync with broker behavior.
DEFAULT_SESSION_SPREAD_POINTS = {
    "asian":       (46.0, 50.0),    # 00:00-07:00 UTC (n=21)
    "london_open": (46.0, 48.0),    # 07:00-09:00 UTC (n=23)
    "london":      (46.0, 49.0),    # 09:00-12:00 UTC (n=43)
    "ny_overlap":  (47.0, 49.0),    # 12:00-17:00 UTC (n=15)
    "ny_late":     (48.0, 51.0),    # 17:00-22:00 UTC (n=11)
    "rollover":    (49.0, 53.0),    # 22:00-00:00 UTC (n=2 — low sample; XM may charge higher in reality)
}

DEFAULT_NEWS_WINDOW_MINUTES_BEFORE = 5
DEFAULT_NEWS_WINDOW_MINUTES_AFTER = 5
DEFAULT_NEWS_SPREAD_MULTIPLIER = 3.0  # high-impact news → spread × 3

DEFAULT_COMMISSION_PER_LOT_PER_SIDE = 3.5  # XM Zero standard XAUUSD


@dataclass(frozen=True)
class TradeCostBreakdown:
    """Cost breakdown for a single round-trip trade."""
    entry_spread_points: float
    exit_spread_points: float
    entry_slippage_points: float
    exit_slippage_points: float
    commission_usd: float
    swap_usd: float
    total_cost_usd: float
    is_in_news_window: bool
    entry_session: str
    exit_session: str


@dataclass
class CostModelConfig:
    commission_per_lot_per_side: float = DEFAULT_COMMISSION_PER_LOT_PER_SIDE
    session_spread_bands: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_SESSION_SPREAD_POINTS))
    news_spread_multiplier: float = DEFAULT_NEWS_SPREAD_MULTIPLIER
    news_window_minutes_before: int = DEFAULT_NEWS_WINDOW_MINUTES_BEFORE
    news_window_minutes_after: int = DEFAULT_NEWS_WINDOW_MINUTES_AFTER
    slippage_sigma_fraction: float = 0.5   # slippage σ = spread × this
    contract_size: float = 100.0           # XAUUSD: 1 lot = 100 oz
    point_size: float = 0.01               # XAUUSD point value
    # swap: per-lot per-night, broker-published values
    swap_long_per_lot: float = -8.0        # negative = cost; XM-typical for XAUUSD long
    swap_short_per_lot: float = -2.0       # XAUUSD short usually less negative
    triple_swap_weekday: int = 2           # 0=Mon, 2=Wed (XM triple-swap day)


# ---------- session classification (UTC) ----------

def classify_session_utc(ts: datetime) -> str:
    """Return session bucket for a UTC datetime. Source of truth = real UTC."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    h = ts.astimezone(timezone.utc).hour
    if 0 <= h < 7:
        return "asian"
    if 7 <= h < 9:
        return "london_open"
    if 9 <= h < 12:
        return "london"
    if 12 <= h < 17:
        return "ny_overlap"
    if 17 <= h < 22:
        return "ny_late"
    return "rollover"


# ---------- news window loader ----------

@dataclass(frozen=True)
class NewsEvent:
    time_utc: datetime
    impact: str
    event: str


def load_news_events(csv_path: Path, *, min_impact: str = "HIGH") -> list[NewsEvent]:
    """Load events from `data/raw/economic_calendar.csv` (output of mt5_calendar_bridge).

    Filters to specified min_impact (HIGH only by default — most relevant for spread spike).
    """
    if not csv_path.exists():
        return []
    rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
    threshold = rank.get(min_impact.upper(), 3)
    out: list[NewsEvent] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            impact = (row.get("impact") or "").upper()
            if rank.get(impact, 0) < threshold:
                continue
            try:
                t = datetime.fromisoformat((row.get("time") or "").replace("Z", "+00:00"))
            except (ValueError, TypeError):
                continue
            out.append(NewsEvent(t, impact, row.get("event") or ""))
    return sorted(out, key=lambda e: e.time_utc)


def is_in_news_window(
    ts: datetime,
    events: list[NewsEvent],
    *,
    before_min: int = DEFAULT_NEWS_WINDOW_MINUTES_BEFORE,
    after_min: int = DEFAULT_NEWS_WINDOW_MINUTES_AFTER,
) -> bool:
    """True if `ts` falls within [event - before, event + after] for any high-impact event."""
    before = timedelta(minutes=before_min)
    after = timedelta(minutes=after_min)
    for ev in events:
        if (ev.time_utc - before) <= ts <= (ev.time_utc + after):
            return True
    return False


# ---------- spread sampling ----------

def sample_spread_points(
    ts: datetime,
    config: CostModelConfig,
    *,
    news_events: list[NewsEvent] | None = None,
    rng: random.Random | None = None,
) -> tuple[float, bool, str]:
    """Sample plausible spread in points for given UTC timestamp.

    Returns (spread_points, is_in_news, session_name).
    Uses uniform[lo, hi] over session band; news → multiply by news multiplier.
    For walk-forward determinism, pass a seeded RNG.
    """
    session = classify_session_utc(ts)
    rng = rng or random
    lo, hi = config.session_spread_bands.get(session, (30.0, 50.0))
    spread = rng.uniform(lo, hi)
    in_news = bool(news_events) and is_in_news_window(
        ts, news_events,
        before_min=config.news_window_minutes_before,
        after_min=config.news_window_minutes_after,
    )
    if in_news:
        spread *= config.news_spread_multiplier
    return spread, in_news, session


# ---------- slippage Monte Carlo ----------

def sample_slippage_points(
    spread_points: float,
    config: CostModelConfig,
    *,
    rng: random.Random | None = None,
) -> float:
    """Slippage as gaussian σ = spread × slippage_sigma_fraction. Always positive (slips against us)."""
    rng = rng or random
    sigma = max(0.0, spread_points * config.slippage_sigma_fraction)
    return abs(rng.gauss(0.0, sigma))


# ---------- swap (overnight cost) ----------

def count_swap_nights(
    entry_time: datetime,
    exit_time: datetime,
    *,
    rollover_hour_utc: int = 22,
    triple_swap_weekday: int = 2,
) -> tuple[int, bool]:
    """Count rollover crossings between entry and exit.

    Returns (total_nights, has_triple_swap).
    """
    if exit_time <= entry_time:
        return 0, False
    if entry_time.tzinfo is None:
        entry_time = entry_time.replace(tzinfo=timezone.utc)
    if exit_time.tzinfo is None:
        exit_time = exit_time.replace(tzinfo=timezone.utc)

    nights = 0
    has_triple = False
    cursor = entry_time
    while cursor < exit_time:
        nxt_day = (cursor + timedelta(days=1)).replace(
            hour=rollover_hour_utc, minute=0, second=0, microsecond=0
        )
        if cursor.hour >= rollover_hour_utc:
            nxt_day = (cursor.replace(hour=rollover_hour_utc, minute=0, second=0, microsecond=0)
                       + timedelta(days=1))
        if nxt_day > exit_time:
            break
        nights += 1
        if nxt_day.weekday() == triple_swap_weekday:
            has_triple = True
            # XM convention: triple = 3 nights of swap charged on this day
            nights += 2
        cursor = nxt_day + timedelta(seconds=1)
    return nights, has_triple


def compute_swap_cost(
    direction: str,
    lot_size: float,
    nights: int,
    config: CostModelConfig,
) -> float:
    if nights <= 0:
        return 0.0
    per_night = config.swap_long_per_lot if direction == "BUY" else config.swap_short_per_lot
    return per_night * lot_size * nights  # negative = cost


# ---------- main breakdown helper ----------

def compute_trade_cost(
    *,
    entry_time: datetime,
    exit_time: datetime,
    direction: str,
    lot_size: float,
    config: CostModelConfig,
    news_events: list[NewsEvent] | None = None,
    rng: random.Random | None = None,
) -> TradeCostBreakdown:
    """Full cost breakdown for one roundtrip trade. Use in backtest equity calculation."""
    entry_spread, entry_in_news, entry_session = sample_spread_points(
        entry_time, config, news_events=news_events, rng=rng,
    )
    exit_spread, exit_in_news, exit_session = sample_spread_points(
        exit_time, config, news_events=news_events, rng=rng,
    )
    entry_slip = sample_slippage_points(entry_spread, config, rng=rng)
    exit_slip = sample_slippage_points(exit_spread, config, rng=rng)

    # Commission: round-trip
    commission = config.commission_per_lot_per_side * lot_size * 2

    # Swap: full nights crossed
    nights, _triple = count_swap_nights(entry_time, exit_time)
    swap = compute_swap_cost(direction, lot_size, nights, config)

    # Cost in USD: (spread + slippage) × point_size × contract_size × lot_size, both sides
    cost_per_side_usd = lambda s, sl: (s + sl) * config.point_size * config.contract_size * lot_size
    spread_cost = cost_per_side_usd(entry_spread, entry_slip) + cost_per_side_usd(exit_spread, exit_slip)
    total_cost = spread_cost + commission + abs(swap)

    return TradeCostBreakdown(
        entry_spread_points=round(entry_spread, 2),
        exit_spread_points=round(exit_spread, 2),
        entry_slippage_points=round(entry_slip, 2),
        exit_slippage_points=round(exit_slip, 2),
        commission_usd=round(commission, 2),
        swap_usd=round(swap, 2),
        total_cost_usd=round(total_cost, 2),
        is_in_news_window=entry_in_news or exit_in_news,
        entry_session=entry_session,
        exit_session=exit_session,
    )


# ---------- self-test ----------

if __name__ == "__main__":
    cfg = CostModelConfig()
    rng = random.Random(42)
    entry = datetime(2026, 5, 4, 12, 4, tzinfo=timezone.utc)
    exit_ = datetime(2026, 5, 4, 12, 38, tzinfo=timezone.utc)
    cost = compute_trade_cost(
        entry_time=entry, exit_time=exit_,
        direction="SELL", lot_size=0.01, config=cfg, rng=rng,
    )
    print(f"Sample SELL trade {entry} -> {exit_}:")
    print(f"  entry spread:   {cost.entry_spread_points:>6.2f} pts ({cost.entry_session})")
    print(f"  exit spread:    {cost.exit_spread_points:>6.2f} pts ({cost.exit_session})")
    print(f"  entry slip:     {cost.entry_slippage_points:>6.2f} pts")
    print(f"  exit slip:      {cost.exit_slippage_points:>6.2f} pts")
    print(f"  commission:     ${cost.commission_usd:>6.2f}")
    print(f"  swap (intraday): ${cost.swap_usd:>5.2f}")
    print(f"  TOTAL COST:     ${cost.total_cost_usd:>6.2f}")
    print(f"  news window:    {cost.is_in_news_window}")
