"""Unified decision pipeline — swing EDGE + agent RISK gates.

Unites the two engines: the swing ensemble generates the trade idea (entry
direction + stop — the only validated edge), and the agent risk layer
(RiskConfig policy) vetoes and sizes it before execution. This is the
"monster": swing = engine, risk gates = brakes + steering.

Sensitivity: uses a looser, more-frequent brick set that still survives
walk-forward (the honest ceiling is ~0.4-0.5 trades/day on gold — small
intraday moves are eaten by the spread, so we can't push past that without
losing the edge).

Risk gate applied to every swing entry (from the live RiskConfig):
  - anti-hedge / directional lock (no opposite-direction position)
  - max open positions
  - session gate (blocked hours)
  - news blackout (±N min of high-impact USD events)
  - single-loss USD cap (caps the lot; vetoes if even 0.01 lot breaches it)
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from xauusd_system.config import AppConfig, RiskConfig
from xauusd_system.research.cost_model import is_in_news_window, load_news_events
from xauusd_system.research.daily_swing import CONTRACT_SIZE, DailySwingConfig
from xauusd_system.research.regime_filter import daily_regime, regime_allows
from xauusd_system.research.swing_ensemble import Brick
from xauusd_system.research.swing_trader import SwingPaperTrader

# More-sensitive validated library (looser params -> more trades, still passes
# walk-forward; see the brick miner). Daily & H4 loosened, plus the H2 brick.
# trail_atr_mult=5.0 (max-profit): a looser trailing stop lets winners run the
# full trend instead of being cut early. Walk-forward: trail5 beat trail3 in
# every one of the 6 OOS windows at the SAME drawdown — trend-following profits
# from giving the big moves room. The regime filter (longs in bull / shorts in
# bear) keeps it out of counter-trend; shorts in a bull market are blocked.
SENSITIVE_LIBRARY: list[Brick] = [
    Brick("daily_swing", 24, DailySwingConfig(breakout_lookback=10, trail_atr_mult=5.0, adx_min=18, both_directions=True)),
    Brick("h4_swing", 4, DailySwingConfig(breakout_lookback=12, trail_atr_mult=5.0, adx_min=18, both_directions=True)),
    Brick("h2_swing", 2, DailySwingConfig(breakout_lookback=20, trail_atr_mult=5.0, adx_min=25, both_directions=True)),
]


def make_risk_gate(
    *,
    risk_pct: float,
    config: RiskConfig | None = None,
    news_events: list | None = None,
):
    """Return an entry_filter(brick, signal, state) -> (allow, reason, lot)
    that applies the live risk policy to a swing entry."""
    cfg = config or AppConfig().risk
    blocked_both = set(getattr(cfg, "session_blocked_hours_utc", ()) or ())
    blocked_sell = set(getattr(cfg, "session_blocked_sell_hours_utc", ()) or ())
    blocked_buy = set(getattr(cfg, "session_blocked_buy_hours_utc", ()) or ())
    max_positions = int(getattr(cfg, "max_open_positions", 5))
    max_single_loss = float(getattr(cfg, "max_single_loss_usd", 0.0) or 0.0)
    news_minutes = int(getattr(cfg, "news_blackout_minutes", 0) or 0)
    block_news = bool(getattr(cfg, "block_high_impact_news", True)) and news_minutes > 0
    events = news_events or []

    def gate(brick_name: str, sig: dict, state) -> tuple[bool, str, float | None]:
        direction = sig["direction"]
        open_positions = state.open_positions
        # Regime gate (EMA50/200 gold trend): block counter-trend entries —
        # no shorts in a bull regime, no longs in a bear regime. The regime is
        # tagged onto the signal by SwingPaperTrader.evaluate when regime_fn is
        # wired. Missing tag (regime is None) → no regime opinion, allow.
        regime = sig.get("regime")
        if regime is not None and not regime_allows(regime, direction):
            label = "bull" if regime > 0 else "bear"
            return False, f"regime_filter: {direction} blocked in {label} trend", None
        # Agent council: ALL agents vote; block when they don't lean with the
        # entry. Tag is set by SwingPaperTrader.evaluate when council_fn is
        # wired. Missing tag → no council opinion, allow.
        if sig.get("council_confirmed") is False:
            lean = sig.get("council_lean", 0.0)
            return False, f"council: agents do not confirm {direction} (lean {lean:+.0f})", None
        # Anti-hedge: never hold opposite directions at once.
        for pos in open_positions.values():
            if pos["direction"] != direction:
                return False, f"anti-hedge: {pos['direction']} already open", None
        # Max open positions.
        if len(open_positions) >= max_positions:
            return False, f"max_open_positions={max_positions}", None
        bar_time = datetime.fromisoformat(sig["bar_time"])
        if bar_time.tzinfo is None:
            bar_time = bar_time.replace(tzinfo=timezone.utc)
        hour = bar_time.hour
        # Session gate.
        if hour in blocked_both:
            return False, f"session_blocked hour {hour}", None
        if direction == "SELL" and hour in blocked_sell:
            return False, f"session_blocked SELL hour {hour}", None
        if direction == "BUY" and hour in blocked_buy:
            return False, f"session_blocked BUY hour {hour}", None
        # News blackout.
        if block_news and events and is_in_news_window(bar_time, events, before_min=news_minutes, after_min=news_minutes):
            return False, "news_blackout", None
        # Risk-based sizing + single-loss USD cap.
        stop_distance = abs(sig["entry_price"] - sig["stop_loss"])
        if stop_distance <= 0:
            return False, "invalid stop", None
        lot = (state.balance * risk_pct) / (stop_distance * CONTRACT_SIZE)
        if max_single_loss > 0:
            cap_lot = max_single_loss / (stop_distance * CONTRACT_SIZE)
            lot = min(lot, cap_lot)
        lot = round(max(0.0, min(lot, 50.0)), 2)
        if lot < 0.01:
            return False, "single_loss_cap: even min lot breaches cap", None
        return True, "ok", lot

    return gate


def build_unified_trader(
    *,
    risk_pct: float = 0.01,
    balance: float = 50_000.0,
    bricks: list[Brick] | None = None,
    config: RiskConfig | None = None,
    calendar_path: str | Path | None = "data/raw/economic_calendar.csv",
    state_path: str | Path = "data/runtime/unified_swing_state.json",
    enable_council: bool = True,
    fundamentals_path: str | Path | None = "data/raw/fundamentals.csv",
    political_path: str | Path | None = "data/raw/political.csv",
) -> SwingPaperTrader:
    """Swing trader wired with regime filter + agent risk gate, and (default)
    the full agent council voting on every entry."""
    news_events = None
    if calendar_path and Path(calendar_path).exists():
        news_events = load_news_events(Path(calendar_path))
    gate = make_risk_gate(risk_pct=risk_pct, config=config, news_events=news_events)
    council_fn = None
    if enable_council:
        from xauusd_system.research.council_filter import CouncilFilter
        from xauusd_system.research.cost_model import load_news_events as _load_news
        from xauusd_system.research.dataset import load_fundamental_csv, load_political_csv

        funds = load_fundamental_csv(fundamentals_path) if fundamentals_path and Path(fundamentals_path).exists() else []
        pols = load_political_csv(political_path) if political_path and Path(political_path).exists() else []
        news_times = [e.time_utc for e in _load_news(Path(calendar_path))] if (calendar_path and Path(calendar_path).exists()) else []
        council_fn = CouncilFilter(fundamentals=funds, politics=pols, news_times=news_times).confirms
    return SwingPaperTrader(
        bricks if bricks is not None else SENSITIVE_LIBRARY,
        risk_pct=risk_pct,
        balance=balance,
        state_path=state_path,
        entry_filter=gate,
        regime_fn=daily_regime,
        council_fn=council_fn,
    )
