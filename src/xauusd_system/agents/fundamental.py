from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel


class FundamentalAgent(Agent):
    name = "fundamental"

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        macro = snapshot.macro
        now = snapshot.tick.time
        valid_until = now + timedelta(hours=1)

        if macro.high_impact_event_now:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.EXTREME,
                reason="high-impact macro event is active",
                valid_until=valid_until,
            )

        score = 0.0
        reasons: list[str] = []

        if macro.dxy_trend > 0:
            score -= 20
            reasons.append(f"stronger USD pressures gold ({macro.dxy_source})")
        elif macro.dxy_trend < 0:
            score += 20
            reasons.append(f"weaker USD supports gold ({macro.dxy_source})")
        elif macro.dxy_source != "mt5":
            reasons.append(f"DXY unavailable from live MT5 source={macro.dxy_source}")

        if macro.us10y_trend > 0:
            score -= 20
            reasons.append("rising US 10Y yield pressures gold")
        elif macro.us10y_trend < 0:
            score += 20
            reasons.append("falling US 10Y yield supports gold")

        if macro.real_yield_trend > 0:
            score -= 25
            reasons.append("rising real yields pressure gold")
        elif macro.real_yield_trend < 0:
            score += 25
            reasons.append("falling real yields support gold")

        if macro.fed_bias > 0:
            score -= 15
            reasons.append("hawkish Fed bias pressures gold")
        elif macro.fed_bias < 0:
            score += 15
            reasons.append("dovish Fed bias supports gold")

        if macro.inflation_surprise > 0:
            score += 10
            reasons.append("inflation surprise supports hedge demand")
        elif macro.inflation_surprise < 0:
            score -= 10
            reasons.append("soft inflation reduces hedge demand")

        if macro.jobs_surprise > 0:
            score -= 10
            reasons.append("strong jobs data supports USD/yields")
        elif macro.jobs_surprise < 0:
            score += 10
            reasons.append("weak jobs data supports rate-cut expectations")

        if score >= 25:
            bias = Bias.BUY
        elif score <= -25:
            bias = Bias.SELL
        else:
            bias = Bias.NEUTRAL

        risk_level = RiskLevel.HIGH if macro.high_impact_event_soon else RiskLevel.MEDIUM
        if macro.high_impact_event_soon:
            reasons.append("high-impact macro event soon")

        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=bias,
            confidence=int(min(abs(score), 90)),
            risk_level=risk_level,
            reason=", ".join(reasons) or "macro background neutral",
            valid_until=valid_until,
            metadata={
                "dxy_trend": macro.dxy_trend,
                "dxy_source": macro.dxy_source,
                "us10y_trend": macro.us10y_trend,
                "real_yield_trend": macro.real_yield_trend,
                "fed_bias": macro.fed_bias,
                "inflation_surprise": macro.inflation_surprise,
                "jobs_surprise": macro.jobs_surprise,
            },
        )
