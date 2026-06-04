from __future__ import annotations

import json
from datetime import timezone
from pathlib import Path
from statistics import median
from typing import Any

from xauusd_system.journal import TradeJournal
from xauusd_system.models import AccountState, MarketSnapshot, TradingHorizon


def build_ai_memory_context(
    *,
    snapshot: MarketSnapshot,
    account: AccountState,
    horizon: TradingHorizon,
    journal: TradeJournal | None = None,
    artifacts_dir: str | Path = "artifacts",
    analytics_limit: int = 300,
) -> str:
    """Build compact decision memory for AI opinion agents.

    Read-only context. AI agents may use it to judge setup quality but
    TraderBrain and RiskEngine keep final authority.

    The first version of this context was deliberately minimal — only
    account exposure + raw macro flags + journal counts — to avoid
    feeding the AI its own past PnL (a known reflexive bias trap). That
    constraint still holds: NO realised-PnL numbers, NO win rates, NO
    self-grading on past predictions. What we now add is *objective
    market state* the AI can correlate with its training:

      - Higher-timeframe trend alignment (D1 / H4 / H1 EMA stacks)
      - ADX-based trend strength bucket
      - Realised volatility decile vs the last few hundred bars
      - Average true range and a tight session label (Asian /
        London / NY / Overlap)
      - Recent price-action character (trending up, trending down,
        chop, breakout)

    These are descriptors a human analyst would look at to ground a
    market opinion. They are not feedback from the bot's own trades.
    """

    lines = [
        "AI memory context for XAUUSD decision support.",
        "Use this only as evidence; do not recommend orders directly.",
        "Performance/PnL statistics are intentionally suppressed to avoid feedback bias.",
        f"horizon={horizon.value}",
        (
            "account_exposure="
            f"open_risk:{account.open_risk_amount:.2f}, "
            f"open_positions:{account.open_positions}, trades_today:{account.trades_today}"
        ),
        (
            "market="
            f"price:{snapshot.tick.mid:.2f}, spread_policy:observability_only_not_trade_gate, "
            f"dxy_source:{snapshot.macro.dxy_source}, "
            f"macro_event_now:{snapshot.macro.high_impact_event_now}, "
            f"macro_event_soon:{snapshot.macro.high_impact_event_soon}, "
            f"political:{snapshot.political.regime.value}, "
            f"safe_haven_pressure:{snapshot.political.safe_haven_pressure:.2f}"
        ),
    ]

    _append_session_label(lines, snapshot)
    _append_trend_alignment(lines, snapshot)
    _append_volatility_decile(lines, snapshot)
    _append_recent_price_action(lines, snapshot)
    _append_journal_memory(lines, journal or TradeJournal(), analytics_limit)
    _append_backtest_memory(lines, Path(artifacts_dir))
    return "\n".join(lines)


def _append_session_label(lines: list[str], snapshot: MarketSnapshot) -> None:
    """Trading session by UTC hour. Gold behaves very differently in the
    Asian range vs the London / NY overlap so this is high-signal context."""
    tick_time = getattr(snapshot.tick, "time", None)
    if tick_time is None:
        return
    if tick_time.tzinfo is None:
        tick_time = tick_time.replace(tzinfo=timezone.utc)
    utc_hour = tick_time.astimezone(timezone.utc).hour
    if 22 <= utc_hour or utc_hour < 7:
        session = "asian"
    elif 13 <= utc_hour < 17:
        session = "london_ny_overlap"
    elif 7 <= utc_hour < 13:
        session = "london"
    elif 17 <= utc_hour < 22:
        session = "ny"
    else:
        session = "off"
    lines.append(f"session=label:{session} utc_hour:{utc_hour}")


def _append_trend_alignment(lines: list[str], snapshot: MarketSnapshot) -> None:
    """Multi-timeframe EMA alignment + ADX bucket. The AI can read this to
    decide whether a counter-trend or with-trend opinion is appropriate."""

    def _ema_label(candles, period: int) -> tuple[float | None, str]:
        if not candles or len(candles) < period:
            return None, "insufficient"
        closes = [c.close for c in candles[-period:]]
        ema_value = _ema(closes, period)
        if ema_value is None:
            return None, "insufficient"
        last_close = candles[-1].close
        direction = "above" if last_close >= ema_value else "below"
        return ema_value, direction

    d1_ema, d1_label = _ema_label(snapshot.candles_d1, 20)
    h4_ema, h4_label = _ema_label(snapshot.candles_h4, 50)
    h1_ema, h1_label = _ema_label(snapshot.candles_h1, 50)

    alignment = "mixed"
    labels = [d1_label, h4_label, h1_label]
    if all(label == "above" for label in labels if label != "insufficient") and labels.count("above") >= 2:
        alignment = "all_above_aligned_up"
    elif all(label == "below" for label in labels if label != "insufficient") and labels.count("below") >= 2:
        alignment = "all_below_aligned_down"

    adx_bucket = _adx_bucket(snapshot.candles_h1)
    lines.append(
        "trend_alignment="
        f"d1_ema20:{d1_label} h4_ema50:{h4_label} h1_ema50:{h1_label} "
        f"summary:{alignment} adx_h1:{adx_bucket}"
    )


def _append_volatility_decile(lines: list[str], snapshot: MarketSnapshot) -> None:
    """Realised volatility decile from M15 closes. AI can use this to decide
    if mean-reversion vs trend-following is appropriate context."""
    candles = snapshot.candles_m15 or []
    if len(candles) < 50:
        lines.append("volatility=insufficient_data")
        return
    closes = [c.close for c in candles[-200:]]
    if len(closes) < 50:
        lines.append("volatility=insufficient_data")
        return
    returns = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    abs_returns = sorted(abs(r) for r in returns)
    if not abs_returns:
        lines.append("volatility=insufficient_data")
        return
    current_window = returns[-12:]
    if not current_window:
        lines.append("volatility=insufficient_data")
        return
    current_realised = median(abs(r) for r in current_window)
    rank = sum(1 for r in abs_returns if r <= current_realised)
    decile = max(1, min(10, int(round(10 * rank / len(abs_returns)))))
    label = "low" if decile <= 3 else "normal" if decile <= 7 else "elevated" if decile <= 9 else "extreme"
    lines.append(
        f"realised_vol_decile={decile} label:{label} sample_bars:{len(abs_returns)}"
    )


def _append_recent_price_action(lines: list[str], snapshot: MarketSnapshot) -> None:
    """24-bar price action summary on M15: net move + chop ratio + breakout."""
    candles = snapshot.candles_m15 or []
    if len(candles) < 25:
        lines.append("recent_action=insufficient_data")
        return
    window = candles[-24:]
    highs = [c.high for c in window]
    lows = [c.low for c in window]
    closes = [c.close for c in window]
    net_move = closes[-1] - closes[0]
    high_low_range = max(highs) - min(lows)
    if high_low_range <= 0:
        lines.append("recent_action=flat_window")
        return
    chop_ratio = abs(net_move) / high_low_range
    if chop_ratio < 0.25:
        character = "ranging_choppy"
    elif chop_ratio < 0.55:
        character = "drifting"
    elif chop_ratio < 0.8:
        character = "trending"
    else:
        character = "strong_directional"
    direction = "up" if net_move > 0 else "down"
    breakout = (
        "above_24bar_high"
        if closes[-1] > max(closes[:-1])
        else "below_24bar_low"
        if closes[-1] < min(closes[:-1])
        else "inside_range"
    )
    lines.append(
        "recent_action="
        f"24bar character:{character} direction:{direction} "
        f"net_move_points:{net_move:.2f} range_points:{high_low_range:.2f} "
        f"chop_ratio:{chop_ratio:.2f} breakout:{breakout}"
    )


def _ema(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    k = 2 / (period + 1)
    ema = values[0]
    for v in values[1:]:
        ema = v * k + ema * (1 - k)
    return ema


def _adx_bucket(candles) -> str:
    """Approximate ADX strength bucket without a full Wilder calculation —
    we use rolling directional movement medians. Returns coarse buckets the
    AI prompt can pattern-match on."""
    if not candles or len(candles) < 30:
        return "insufficient"
    window = candles[-30:]
    plus_dm = []
    minus_dm = []
    for prev, cur in zip(window, window[1:]):
        up_move = cur.high - prev.high
        down_move = prev.low - cur.low
        plus_dm.append(up_move if up_move > down_move and up_move > 0 else 0.0)
        minus_dm.append(down_move if down_move > up_move and down_move > 0 else 0.0)
    if not plus_dm:
        return "insufficient"
    sum_plus = sum(plus_dm)
    sum_minus = sum(minus_dm)
    total = sum_plus + sum_minus
    if total <= 0:
        return "no_directional_movement"
    directional_strength = abs(sum_plus - sum_minus) / total
    if directional_strength < 0.15:
        return "ranging"
    if directional_strength < 0.30:
        return "weak_trend"
    if directional_strength < 0.50:
        return "trending"
    return "strong_trend"


def _append_journal_memory(lines: list[str], journal: TradeJournal, analytics_limit: int) -> None:
    try:
        analytics = journal.journal_analytics(limit=max(1, min(analytics_limit, 2_000)))
    except Exception as exc:
        lines.append(f"journal_memory=unavailable:{type(exc).__name__}")
        return

    lines.append(
        "journal_memory="
        f"decisions:{analytics.get('decision_count', 0)}, "
        f"blocked:{analytics.get('blocked_count', 0)}, "
        f"accepted:{analytics.get('accepted_trade_count', 0)}, "
        "performance_metrics:suppressed"
    )
    for item in _list(analytics.get("block_reasons"))[:3]:
        item = _dict(item)
        lines.append(
            "top_block_reason="
            f"{item.get('category', 'unknown')} count:{item.get('count', 0)} "
            f"latest:{_short(item.get('latest_reason'))}"
        )


def _append_backtest_memory(lines: list[str], artifacts_dir: Path) -> None:
    for label, filename in (
        ("approved_long_short", "backtest_report_approved_long_short.json"),
        ("walk_forward_long_short", "walk_forward_approved_long_short.json"),
    ):
        payload = _load_json(artifacts_dir / filename)
        present = bool(payload)
        # Always emit the research_memory line so the AI agent can see
        # whether the artifact was available — knowing an artifact is
        # absent is itself useful context for confidence weighting.
        lines.append(
            "research_memory="
            f"{label} artifact_present:{str(present).lower()} "
            "performance_metrics:suppressed"
        )


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _short(value: object, limit: int = 140) -> str:
    text = str(value or "")
    return text if len(text) <= limit else text[: limit - 3] + "..."
