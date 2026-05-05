from __future__ import annotations

from xauusd_system.agents.ai_base import AIJsonAgent
from xauusd_system.models import MarketSnapshot


class AIFundamentalAgent(AIJsonAgent):
    name = "ai_fundamental"

    def instructions(self) -> str:
        return (
            "You are a cautious XAUUSD fundamental analysis agent. "
            "Analyze only USD strength, Treasury yields, real yields, Fed expectations, inflation, "
            "jobs data, and high-impact event risk. Return only JSON with keys: bias, confidence, "
            "risk_level, reason. bias must be BUY, SELL, or NEUTRAL. confidence must be an integer "
            "from 0 to 100. risk_level must be LOW, MEDIUM, HIGH, or EXTREME. "
            "Do not recommend opening orders directly. Prefer NEUTRAL when macro "
            "evidence is mixed or stale."
        )

    def build_input(self, snapshot: MarketSnapshot, context: str) -> str:
        macro = snapshot.macro
        return (
            f"Symbol: {snapshot.symbol}\n"
            f"Price: {snapshot.tick.mid:.2f}\n"
            f"DXY trend: {macro.dxy_trend}\n"
            f"US 10Y trend: {macro.us10y_trend}\n"
            f"Real yield trend: {macro.real_yield_trend}\n"
            f"Fed bias: {macro.fed_bias}\n"
            f"Inflation surprise: {macro.inflation_surprise}\n"
            f"Jobs surprise: {macro.jobs_surprise}\n"
            f"High impact event now: {macro.high_impact_event_now}\n"
            f"High impact event soon: {macro.high_impact_event_soon}\n"
            f"Extra macro context:\n{context or 'No extra macro context provided.'}"
        )
