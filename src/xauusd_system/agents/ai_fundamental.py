from __future__ import annotations

from xauusd_system.agents.ai_base import AIJsonAgent
from xauusd_system.models import AgentDecision, MarketSnapshot


class AIFundamentalAgent(AIJsonAgent):
    name = "ai_fundamental"

    # Minimum magnitude across the macro trend fields below which there is no
    # macro signal to interpret — abstain without spending an LLM call. This is
    # the highest-hit-rate AI agent (~52.9%); keep its calls for when macro
    # actually moved rather than guessing on flat/stale data.
    min_macro_signal: float = 0.05

    def _precheck(self, snapshot: MarketSnapshot) -> AgentDecision | None:
        m = snapshot.macro
        magnitudes = [
            abs(m.dxy_trend),
            abs(m.us10y_trend),
            abs(m.real_yield_trend),
            abs(m.fed_bias),
            abs(m.inflation_surprise),
            abs(m.jobs_surprise),
        ]
        if max(magnitudes) < self.min_macro_signal and not m.high_impact_event_soon:
            return self._abstain(snapshot, "no_macro_signal_flat")
        return None

    def instructions(self) -> str:
        return (
            "You are a selective XAUUSD fundamental analysis agent. A deterministic gate has confirmed "
            "there is a non-trivial macro move to interpret. Reason about gold's well-known drivers: gold "
            "rises when the USD weakens, when real yields fall, and on dovish Fed / safe-haven demand; it "
            "falls on USD strength, rising real yields, and hawkish surprises. Weigh the fields and commit a "
            "bias ONLY when they point the SAME way; if USD and yields disagree, or data is stale, return "
            "NEUTRAL. Calibrate confidence: 70-85 only when multiple drivers align in one direction; 50-65 on "
            "a single clear driver; below 50 or mixed -> NEUTRAL. Treat high_impact_event_now as elevated risk "
            "(prefer NEUTRAL / HIGH risk_level — do not guess into a release). "
            "Return only JSON with keys: bias, confidence, risk_level, reason. "
            "bias BUY/SELL/NEUTRAL; confidence 0-100; risk_level LOW/MEDIUM/HIGH/EXTREME. "
            "The reason must cite which macro drivers drove the call and which (if any) disagreed. "
            "Do not recommend orders. When drivers conflict, NEUTRAL is the correct answer."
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
