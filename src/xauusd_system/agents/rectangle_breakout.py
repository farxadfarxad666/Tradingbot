from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.indicators import atr
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel


class RectangleBreakoutAgent(Agent):
    """Advisory M15 rectangle/range breakout agent.

    This is intentionally confirmation-only. It helps the system trade critical
    periods only when price first compresses in a clear rectangle and then
    breaks out; it must not open trades by itself.
    """

    name = "rectangle_breakout"

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        now = snapshot.tick.time
        valid_until = now + timedelta(minutes=10)
        candles = snapshot.candles_m15
        if len(candles) < 40:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.HIGH,
                reason="not enough M15 candles for rectangle breakout",
                valid_until=valid_until,
                metadata={"advisory_only": True},
            )

        window = candles[-25:-1]
        rectangle_high = max(candle.high for candle in window)
        rectangle_low = min(candle.low for candle in window)
        rectangle_width = rectangle_high - rectangle_low
        atr_value = atr(candles, 14)
        price = snapshot.tick.mid
        buffer_distance = max(atr_value * 0.08, 0.20)
        max_width = max(atr_value * 3.0, price * 0.0012)
        compact = rectangle_width <= max_width
        critical_time = snapshot.macro.high_impact_event_now or snapshot.macro.high_impact_event_soon
        breakout_up = compact and price > rectangle_high + buffer_distance
        breakdown_down = compact and price < rectangle_low - buffer_distance
        metadata = {
            "advisory_only": True,
            "critical_time": critical_time,
            "rectangle_high": round(rectangle_high, 5),
            "rectangle_low": round(rectangle_low, 5),
            "rectangle_width": round(rectangle_width, 5),
            "atr_m15": round(atr_value, 5),
            "max_width": round(max_width, 5),
            "buffer_distance": round(buffer_distance, 5),
            "compact": compact,
            "breakout_up": breakout_up,
            "breakdown_down": breakdown_down,
            "news_exception_candidate": critical_time and (breakout_up or breakdown_down),
        }
        if not compact:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.MEDIUM,
                reason="M15 rectangle too wide; no compression breakout",
                valid_until=valid_until,
                metadata=metadata,
            )

        confidence = 78 if critical_time else 68
        if breakout_up:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.BUY,
                confidence=confidence,
                risk_level=RiskLevel.MEDIUM,
                reason="critical rectangle breakout BUY" if critical_time else "M15 rectangle breakout BUY",
                valid_until=valid_until,
                metadata=metadata,
            )
        if breakdown_down:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.SELL,
                confidence=confidence,
                risk_level=RiskLevel.MEDIUM,
                reason="critical rectangle breakdown SELL" if critical_time else "M15 rectangle breakdown SELL",
                valid_until=valid_until,
                metadata=metadata,
            )
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=Bias.NEUTRAL,
            confidence=0,
            risk_level=RiskLevel.MEDIUM,
            reason="price still inside M15 rectangle",
            valid_until=valid_until,
            metadata=metadata,
        )
