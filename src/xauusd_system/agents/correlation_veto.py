"""Correlation Veto Agent — gold ↔ DXY anti-correlation monitor.

Closes audit gap (correlation monitoring: 0/10 → ~5/10).

Gold is structurally anti-correlated with USD strength (DXY). When DXY trends UP
strongly while we're trying to enter LONG gold — that's fighting the macro.
Inversely, when DXY trends DOWN while we want SHORT gold — fighting macro.

This agent reads `fundamental.dxy_trend` metadata (set by FundamentalAgent) and
issues advisory veto signals when correlation conflict is strong.

Output bias is direction-driven:
- DXY rising strongly → SELL bias (gold pressured down)
- DXY falling strongly → BUY bias (gold supported)
- DXY flat/weak signal → NEUTRAL

Weight is small (`config.weights.correlation_veto`) but acts as veto for the OPPOSITE
direction in aggregator via the conflict_penalty mechanism.

Doesn't override technical/regime direction — only adjusts confidence.
"""
from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel


# Thresholds for DXY trend significance (using existing normalized values from MacroState).
# `dxy_trend` is normalized: positive = USD strength, negative = USD weakness.
DXY_TREND_STRONG = 0.5
DXY_TREND_MODERATE = 0.2


class CorrelationVetoAgent(Agent):
    """Gold ↔ DXY correlation-based advisory direction signal."""

    name = "correlation_veto"

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        valid_until = snapshot.tick.time + timedelta(minutes=30)
        macro = snapshot.macro
        dxy = float(getattr(macro, "dxy_trend", 0.0) or 0.0)
        dxy_source = str(getattr(macro, "dxy_source", "unknown") or "unknown")
        real_yield = float(getattr(macro, "real_yield_trend", 0.0) or 0.0)

        # Combined USD-pressure score: DXY + real_yields both pressure gold same way
        usd_pressure = dxy + 0.5 * real_yield

        bias = Bias.NEUTRAL
        confidence = 0
        reason = "neutral macro: DXY and real yields not directional"
        notes: list[str] = []

        if dxy >= DXY_TREND_STRONG or usd_pressure >= 0.7:
            # USD strong → gold pressured DOWN → favor SELL
            bias = Bias.SELL
            confidence = min(int(50 + usd_pressure * 40), 75)
            reason = f"strong USD pressure (DXY={dxy:.2f}, usd_pressure={usd_pressure:.2f}) — gold bearish"
        elif dxy <= -DXY_TREND_STRONG or usd_pressure <= -0.7:
            # USD weak → gold supported → favor BUY
            bias = Bias.BUY
            confidence = min(int(50 + abs(usd_pressure) * 40), 75)
            reason = f"weak USD (DXY={dxy:.2f}, usd_pressure={usd_pressure:.2f}) — gold supportive"
        elif dxy >= DXY_TREND_MODERATE:
            bias = Bias.SELL
            confidence = 30
            reason = f"moderate USD strength (DXY={dxy:.2f}) — slight gold bearish"
        elif dxy <= -DXY_TREND_MODERATE:
            bias = Bias.BUY
            confidence = 30
            reason = f"moderate USD weakness (DXY={dxy:.2f}) — slight gold supportive"

        if real_yield != 0:
            notes.append(f"real_yield_trend={real_yield:.2f}")
        if dxy_source != "mt5":
            notes.append(f"dxy_source={dxy_source}")

        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=bias,
            confidence=confidence,
            risk_level=RiskLevel.LOW,
            reason=reason + (f" ({', '.join(notes)})" if notes else ""),
            valid_until=valid_until,
            metadata={
                "dxy_trend": dxy,
                "dxy_source": dxy_source,
                "real_yield_trend": real_yield,
                "usd_pressure_composite": round(usd_pressure, 3),
                "advisory_only": True,
            },
        )
