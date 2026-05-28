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

        def _mag(value: float) -> float:
            """Clamp magnitude to [0, 1] so weak signals get weak score and
            strong signals saturate at the cap. Previously dxy_trend=0.05 and
            dxy_trend=0.95 both contributed ±20 — now scaled."""
            return min(abs(float(value or 0.0)), 1.0)

        if macro.dxy_trend > 0:
            delta = 20.0 * _mag(macro.dxy_trend)
            score -= delta
            reasons.append(f"stronger USD pressures gold (-{delta:.1f}, {macro.dxy_source})")
        elif macro.dxy_trend < 0:
            delta = 20.0 * _mag(macro.dxy_trend)
            score += delta
            reasons.append(f"weaker USD supports gold (+{delta:.1f}, {macro.dxy_source})")
        elif macro.dxy_source != "mt5":
            reasons.append(f"DXY unavailable from live MT5 source={macro.dxy_source}")

        if macro.us10y_trend > 0:
            delta = 20.0 * _mag(macro.us10y_trend)
            score -= delta
            reasons.append(f"rising US 10Y yield pressures gold (-{delta:.1f})")
        elif macro.us10y_trend < 0:
            delta = 20.0 * _mag(macro.us10y_trend)
            score += delta
            reasons.append(f"falling US 10Y yield supports gold (+{delta:.1f})")

        if macro.real_yield_trend > 0:
            delta = 25.0 * _mag(macro.real_yield_trend)
            score -= delta
            reasons.append(f"rising real yields pressure gold (-{delta:.1f})")
        elif macro.real_yield_trend < 0:
            delta = 25.0 * _mag(macro.real_yield_trend)
            score += delta
            reasons.append(f"falling real yields support gold (+{delta:.1f})")

        if macro.fed_bias > 0:
            delta = 15.0 * _mag(macro.fed_bias)
            score -= delta
            reasons.append(f"hawkish Fed bias pressures gold (-{delta:.1f})")
        elif macro.fed_bias < 0:
            delta = 15.0 * _mag(macro.fed_bias)
            score += delta
            reasons.append(f"dovish Fed bias supports gold (+{delta:.1f})")

        if macro.inflation_surprise > 0:
            delta = 10.0 * _mag(macro.inflation_surprise)
            score += delta
            reasons.append(f"inflation surprise supports hedge demand (+{delta:.1f})")
        elif macro.inflation_surprise < 0:
            delta = 10.0 * _mag(macro.inflation_surprise)
            score -= delta
            reasons.append(f"soft inflation reduces hedge demand (-{delta:.1f})")

        if macro.jobs_surprise > 0:
            delta = 10.0 * _mag(macro.jobs_surprise)
            score -= delta
            reasons.append(f"strong jobs data supports USD/yields (-{delta:.1f})")
        elif macro.jobs_surprise < 0:
            delta = 10.0 * _mag(macro.jobs_surprise)
            score += delta
            reasons.append(f"weak jobs data supports rate-cut expectations (+{delta:.1f})")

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
