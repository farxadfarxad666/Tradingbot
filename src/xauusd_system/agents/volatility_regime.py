"""Volatility Regime Classifier — fills "точки переворота" gap (audit score 3.5/10).

Classifies current volatility regime using ATR percentile + realized vol.
Returns advisory signal (no direction) — used as **filter/sizing input** for other agents.

Regimes:
- LOW_VOL: ATR_M15 below 30th percentile of recent 200 candles → quiet/range likely
- NORMAL_VOL: 30-70th percentile → typical
- ELEVATED_VOL: 70-90th percentile → expanding range, trend likely
- EXTREME_VOL: above 90th percentile → news/event spike, caution

Effect on aggregator:
- EXTREME_VOL → SELL/BUY confidence reduced (high reversal risk)
- LOW_VOL → trend-following confidence reduced (chop more likely)
- ELEVATED_VOL → trend continuation favored

Read-only agent (advisory bias=NEUTRAL always, only metadata used by aggregator).
"""
from __future__ import annotations

import statistics
from datetime import timedelta
from typing import Final

from xauusd_system.agents.base import Agent
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel


# Lookback window for ATR percentile calculation
LOOKBACK_CANDLES: Final[int] = 200
MIN_LOOKBACK_FOR_PERCENTILE: Final[int] = 40  # need at least N candles to compute meaningful percentile


def _atr_from_candles(candles: list, period: int = 14) -> list[float]:
    """Compute rolling ATR series from candle list. Returns list aligned with candles."""
    if len(candles) < period + 1:
        return []
    tr_series: list[float] = []
    prev_close = candles[0].close
    for i, c in enumerate(candles[1:], start=1):
        true_range = max(
            c.high - c.low,
            abs(c.high - prev_close),
            abs(c.low - prev_close),
        )
        tr_series.append(true_range)
        prev_close = c.close
    if len(tr_series) < period:
        return []
    atr_series: list[float] = []
    # Simple rolling mean ATR
    for i in range(period, len(tr_series) + 1):
        window = tr_series[i - period : i]
        atr_series.append(sum(window) / period)
    return atr_series


def _percentile_rank(value: float, distribution: list[float]) -> float:
    """Returns the percentile rank of `value` in `distribution` (0.0 = lowest, 1.0 = highest)."""
    if not distribution:
        return 0.5
    below = sum(1 for d in distribution if d < value)
    equal = sum(1 for d in distribution if d == value)
    # Mid-rank for ties
    return (below + 0.5 * equal) / len(distribution)


class VolatilityRegimeAgent(Agent):
    """Classifies volatility regime from M15 ATR distribution."""

    name = "volatility_regime"

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        valid_until = snapshot.tick.time + timedelta(minutes=15)
        candles = snapshot.candles_m15 if snapshot.candles_m15 else []

        if len(candles) < MIN_LOOKBACK_FOR_PERCENTILE:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.LOW,
                reason=f"insufficient M15 history ({len(candles)} candles)",
                valid_until=valid_until,
                metadata={
                    "regime": "unknown",
                    "atr_percentile": None,
                    "realized_vol_pct": None,
                    "advisory_only": True,
                },
            )

        # Use last LOOKBACK_CANDLES for ATR distribution
        sample = candles[-LOOKBACK_CANDLES:]
        atr_series = _atr_from_candles(sample, period=14)
        if len(atr_series) < 5:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.LOW,
                reason="insufficient ATR distribution",
                valid_until=valid_until,
                metadata={"regime": "unknown", "advisory_only": True},
            )

        current_atr = atr_series[-1]
        historical_atrs = atr_series[:-1]  # exclude current for percentile
        pct_rank = _percentile_rank(current_atr, historical_atrs)

        # Realized vol from price std
        closes = [c.close for c in sample[-50:]]
        if len(closes) >= 2:
            returns = [(closes[i] - closes[i - 1]) / closes[i - 1] for i in range(1, len(closes)) if closes[i - 1] > 0]
            realized_vol = statistics.stdev(returns) if len(returns) >= 2 else 0.0
        else:
            realized_vol = 0.0

        # Classify
        if pct_rank < 0.30:
            regime = "low_vol"
            reason = f"M15 ATR in bottom 30% (rank={pct_rank:.2f}) — chop/range likely"
            risk_level = RiskLevel.LOW
        elif pct_rank < 0.70:
            regime = "normal_vol"
            reason = f"M15 ATR in normal range (rank={pct_rank:.2f})"
            risk_level = RiskLevel.LOW
        elif pct_rank < 0.90:
            regime = "elevated_vol"
            reason = f"M15 ATR elevated (rank={pct_rank:.2f}) — trend continuation favored"
            risk_level = RiskLevel.MEDIUM
        else:
            regime = "extreme_vol"
            reason = f"M15 ATR in top 10% (rank={pct_rank:.2f}) — caution, reversal risk"
            risk_level = RiskLevel.HIGH

        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=Bias.NEUTRAL,  # advisory only — no direction
            confidence=0,
            risk_level=risk_level,
            reason=reason,
            valid_until=valid_until,
            metadata={
                "regime": regime,
                "atr_percentile": round(pct_rank, 3),
                "atr_current": round(current_atr, 4),
                "atr_median": round(statistics.median(historical_atrs), 4),
                "realized_vol_pct": round(realized_vol * 100.0, 4),
                "advisory_only": True,
            },
        )
