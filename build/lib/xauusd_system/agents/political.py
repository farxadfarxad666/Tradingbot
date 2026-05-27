from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.models import (
    AgentDecision,
    Bias,
    MarketSnapshot,
    PoliticalRegime,
    RiskLevel,
)


class PoliticalAgent(Agent):
    name = "political"

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        political = snapshot.political
        now = snapshot.tick.time
        valid_until = now + timedelta(hours=1)

        if political.regime == PoliticalRegime.EXTREME:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.EXTREME,
                reason=f"extreme geopolitical risk: {political.manual_note}",
                valid_until=valid_until,
            )

        safe_haven = political.safe_haven_pressure
        if safe_haven >= 0.35:
            bias = Bias.BUY
            confidence = int(min(safe_haven * 100, 85))
            reason = f"safe-haven pressure supports gold: {political.manual_note}"
        elif safe_haven <= -0.35:
            bias = Bias.SELL
            confidence = int(min(abs(safe_haven) * 100, 85))
            reason = f"risk-on pressure reduces gold demand: {political.manual_note}"
        else:
            bias = Bias.NEUTRAL
            confidence = 0
            reason = f"political background neutral: {political.manual_note}"

        if political.regime == PoliticalRegime.HIGH:
            risk = RiskLevel.HIGH
        elif political.regime == PoliticalRegime.CAUTION:
            risk = RiskLevel.MEDIUM
        else:
            risk = RiskLevel.LOW

        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=bias,
            confidence=confidence,
            risk_level=risk,
            reason=reason,
            valid_until=valid_until,
            metadata={
                "regime": political.regime.value,
                "safe_haven_pressure": political.safe_haven_pressure,
            },
        )

