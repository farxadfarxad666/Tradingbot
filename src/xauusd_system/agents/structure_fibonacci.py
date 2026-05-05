from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.market_structure import build_structure_opinion
from xauusd_system.models import AgentDecision, MarketSnapshot, RiskLevel


class StructureFibonacciAgent(Agent):
    """Advisory structure agent for Fibonacci and Elliott-style swing context."""

    name = "structure_fibonacci"

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        now = snapshot.tick.time
        opinion = build_structure_opinion(snapshot.candles_h1, snapshot.candles_m15)
        risk_level = RiskLevel.MEDIUM if opinion.confidence >= 45 else RiskLevel.HIGH
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=opinion.bias,
            confidence=opinion.confidence,
            risk_level=risk_level,
            reason=opinion.reason,
            valid_until=now + timedelta(minutes=15),
            metadata=opinion.metadata,
        )
