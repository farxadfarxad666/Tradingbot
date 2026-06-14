"""Higher-timeframe (H4 + D1) trend authority.

The swing EDGE trades the daily / H4 / H2 trend, but the other technical
agents (`technical`, `gold_regime`) read H1 EMA50/200 — a faster, noisier
view that often sits mid-pullback exactly when a daily breakout fires, so
they abstain on the very trades that carry the edge (e.g. the Jan-2026 daily
monster the council failed to confirm).

This agent analyses the SAME timeframe the edge trades. It votes WITH a
strong, aligned D1+H4 trend (so the council confirms the big trend trades)
and only votes AGAINST when the daily trend clearly contradicts the entry.
It is the trend authority on the edge's own timeframe — not another micro
signal.
"""
from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.indicators import adx, ema
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel

# Minimum higher-TF history before an opinion (D1 EMA50 warmup is binding).
_MIN_D1 = 55
_MIN_H4 = 55


class TrendContextAgent(Agent):
    name = "trend_context"

    def __init__(self, adx_strong: float = 22.0) -> None:
        # D1 ADX above this = a strong, clean daily trend (confident vote).
        self.adx_strong = adx_strong

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        now = snapshot.tick.time
        valid_until = now + timedelta(hours=4)
        d1 = snapshot.candles_d1
        h4 = snapshot.candles_h4
        if len(d1) < _MIN_D1 or len(h4) < _MIN_H4:
            return self._neutral(snapshot, valid_until, "insufficient H4/D1 history")

        price = snapshot.tick.mid
        d1_closes = [c.close for c in d1]
        h4_closes = [c.close for c in h4]
        d1_ema20_series = ema(d1_closes, 20)
        d1_ema20 = d1_ema20_series[-1]
        d1_ema50 = ema(d1_closes, 50)[-1]
        h4_ema20 = ema(h4_closes, 20)[-1]
        h4_ema50 = ema(h4_closes, 50)[-1]
        adx_d1 = adx(d1, 14)
        # Daily EMA20 slope over the last 5 closed days — direction of the
        # trend, not just its sign.
        slope_up = d1_ema20_series[-1] > d1_ema20_series[-6] if len(d1_ema20_series) >= 6 else True

        d1_up = d1_ema20 > d1_ema50 and price > d1_ema50
        d1_dn = d1_ema20 < d1_ema50 and price < d1_ema50
        h4_up = h4_ema20 > h4_ema50
        h4_dn = h4_ema20 < h4_ema50
        strong = adx_d1 >= self.adx_strong

        bias = Bias.NEUTRAL
        confidence = 0
        reason = f"D1/H4 trend mixed (ADX_d1={adx_d1:.0f}) — no higher-TF conviction"

        if d1_up and h4_up:
            bias = Bias.BUY
            confidence = 82 if (strong and slope_up) else 68
            reason = f"D1+H4 aligned UPtrend (ADX_d1={adx_d1:.0f}) — confirm longs"
        elif d1_dn and h4_dn:
            bias = Bias.SELL
            confidence = 82 if (strong and not slope_up) else 68
            reason = f"D1+H4 aligned DOWNtrend (ADX_d1={adx_d1:.0f}) — confirm shorts"
        elif d1_up and h4_dn:
            # Daily up, H4 pulled back — this is the classic breakout-entry
            # window. Mild BUY so the council still confirms the edge here.
            bias = Bias.BUY
            confidence = 50
            reason = "D1 uptrend with H4 pullback — mild BUY (breakout window)"
        elif d1_dn and h4_up:
            bias = Bias.SELL
            confidence = 50
            reason = "D1 downtrend with H4 bounce — mild SELL"

        risk = RiskLevel.MEDIUM if strong else RiskLevel.HIGH
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=bias,
            confidence=int(confidence),
            risk_level=risk,
            reason=reason,
            valid_until=valid_until,
            metadata={
                "d1_ema20": d1_ema20,
                "d1_ema50": d1_ema50,
                "h4_ema20": h4_ema20,
                "h4_ema50": h4_ema50,
                "adx_d1": adx_d1,
                "d1_slope_up": bool(slope_up),
            },
        )

    def _neutral(self, snapshot: MarketSnapshot, valid_until, reason: str) -> AgentDecision:
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=Bias.NEUTRAL,
            confidence=0,
            risk_level=RiskLevel.HIGH,
            reason=reason,
            valid_until=valid_until,
        )
