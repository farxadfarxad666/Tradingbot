from __future__ import annotations

from xauusd_system.agents.ai_base import AIJsonAgent
from xauusd_system.models import AgentDecision, MarketSnapshot, PoliticalRegime


class AIMacroPoliticalAgent(AIJsonAgent):
    name = "ai_macro_political"

    # Abstain when there is no geopolitical / safe-haven tension to interpret.
    # This agent scored ~44% guessing direction on quiet days; its real value
    # is interpreting genuine safe-haven episodes, so only spend an LLM call
    # when the political regime is elevated, safe-haven pressure is non-trivial,
    # or a high-impact event is imminent.
    min_safe_haven_pressure: float = 0.2

    def _precheck(self, snapshot: MarketSnapshot) -> AgentDecision | None:
        political = snapshot.political
        macro = snapshot.macro
        elevated_regime = political.regime in {
            PoliticalRegime.CAUTION,
            PoliticalRegime.HIGH,
            PoliticalRegime.EXTREME,
        }
        has_pressure = abs(political.safe_haven_pressure) >= self.min_safe_haven_pressure
        event_imminent = macro.high_impact_event_now or macro.high_impact_event_soon
        if not (elevated_regime or has_pressure or event_imminent):
            return self._abstain(snapshot, "no_political_tension")
        return None

    def instructions(self) -> str:
        return (
            "You are a selective XAUUSD macro-political agent. A deterministic gate has confirmed there is "
            "genuine geopolitical / safe-haven tension or an imminent high-impact event to interpret — quiet "
            "days are already filtered out. Gold is the premier safe-haven: escalation, crisis, and flight-to-"
            "safety push it UP; de-escalation and risk-on push it DOWN. Read the political regime, the signed "
            "safe-haven_pressure (positive = gold-supportive), and any news note, and commit a bias ONLY when "
            "the safe-haven direction is clear. Calibrate confidence: 70-85 on a clear, active escalation/de-"
            "escalation; 50-65 on moderate tension; below 50 or ambiguous -> NEUTRAL. During high_impact_event_now "
            "prefer HIGH/EXTREME risk_level and avoid guessing into the spike. "
            "Return only JSON with keys: bias, confidence, risk_level, reason. "
            "bias BUY/SELL/NEUTRAL; confidence 0-100; risk_level LOW/MEDIUM/HIGH/EXTREME. "
            "The reason must state the safe-haven driver and its direction for gold. "
            "Do not recommend orders. When the safe-haven direction is unclear, NEUTRAL is correct."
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
