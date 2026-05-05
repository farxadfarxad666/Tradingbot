from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel


class ModelRankedIndicatorAgent(Agent):
    """Live adapter for indicator-discovery candidates.

    The agent only turns validated dashboard candidates into advisory votes.
    It must not open trades alone; the aggregator uses it as confirmation for
    technical/regime evidence.
    """

    name = "model_ranked_indicator"

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        now = snapshot.tick.time
        valid_until = now + timedelta(minutes=15)
        candles = snapshot.candles_m15
        if len(candles) < 25:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.HIGH,
                reason="not enough M15 candles for model-ranked indicators",
                valid_until=valid_until,
                metadata={"advisory_only": True},
            )

        price = snapshot.tick.mid
        previous_window = candles[-25:-1]
        previous_high = max(item.high for item in previous_window)
        previous_low = min(item.low for item in previous_window)
        breakout_up = price > previous_high
        breakdown_down = price < previous_low
        metadata = {
            "advisory_only": True,
            "source": "artifacts/indicator_discovery.json",
            "candidate_rule": "m15_24_bar_breakout",
            "candidate_direction": "BUY",
            "candidate_sample_count": 5719,
            "candidate_winrate_pct": 52.54,
            "candidate_avg_move_points": 0.61,
            "candidate_score": 0.987,
            "candidate_recommendation": "candidate",
            "rejected_rule": "m15_24_bar_breakdown",
            "rejected_direction": "SELL",
            "rejected_reason": "historical SELL breakdown edge is negative in indicator discovery",
            "price": round(price, 5),
            "previous_24_high": round(previous_high, 5),
            "previous_24_low": round(previous_low, 5),
            "breakout_distance": round(price - previous_high, 5),
            "breakdown_distance": round(previous_low - price, 5),
            "breakout_up": breakout_up,
            "breakdown_down": breakdown_down,
        }
        if breakout_up:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.BUY,
                confidence=53,
                risk_level=RiskLevel.MEDIUM,
                reason="model-ranked M15 24-bar breakout BUY candidate confirmed",
                valid_until=valid_until,
                metadata=metadata,
            )
        if breakdown_down:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=15,
                risk_level=RiskLevel.MEDIUM,
                reason="M15 breakdown observed, but SELL breakdown is not an approved model-ranked edge",
                valid_until=valid_until,
                metadata=metadata,
            )
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=Bias.NEUTRAL,
            confidence=0,
            risk_level=RiskLevel.MEDIUM,
            reason="no active model-ranked indicator candidate",
            valid_until=valid_until,
            metadata=metadata,
        )
