from __future__ import annotations

from xauusd_system.agents.ai_base import AIJsonAgent
from xauusd_system.models import MarketSnapshot


class AIMacroPoliticalAgent(AIJsonAgent):
    name = "ai_macro_political"

    def instructions(self) -> str:
        return (
            "You are a cautious XAUUSD macro-political analysis agent. "
            "Return only JSON with keys: bias, confidence, risk_level, reason, "
            "safe_haven_pressure. bias must be BUY, SELL, or NEUTRAL. "
            "confidence must be an integer from 0 to 100. "
            "risk_level must be LOW, MEDIUM, HIGH, or EXTREME. "
            "Do not recommend opening orders directly. "
            "If evidence is weak, return NEUTRAL with low confidence."
        )

    def build_input(self, snapshot: MarketSnapshot, context: str) -> str:
        macro = snapshot.macro
        political = snapshot.political
        return (
            f"Symbol: {snapshot.symbol}\n"
            f"Price: {snapshot.tick.mid:.2f}\n"
            f"Macro dxy_trend={macro.dxy_trend}, us10y_trend={macro.us10y_trend}, "
            f"real_yield_trend={macro.real_yield_trend}, fed_bias={macro.fed_bias}, "
            f"inflation_surprise={macro.inflation_surprise}, jobs_surprise={macro.jobs_surprise}, "
            f"high_impact_event_now={macro.high_impact_event_now}, "
            f"high_impact_event_soon={macro.high_impact_event_soon}\n"
            f"Political regime={political.regime.value}, "
            f"safe_haven_pressure={political.safe_haven_pressure}, note={political.manual_note}\n"
            f"External context/news:\n{context or 'No external context provided.'}"
        )
