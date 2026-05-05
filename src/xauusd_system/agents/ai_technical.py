from __future__ import annotations

from xauusd_system.agents.ai_base import AIJsonAgent
from xauusd_system.indicators import adx, atr, ema, recent_high, recent_low, rsi
from xauusd_system.models import MarketSnapshot


class AITechnicalAgent(AIJsonAgent):
    name = "ai_technical"

    def instructions(self) -> str:
        return (
            "You are a cautious XAUUSD technical analysis agent. "
            "Analyze only chart structure, trend, momentum, volatility, support/resistance, "
            "and execution quality. Return only JSON with keys: bias, confidence, risk_level, reason. "
            "bias must be BUY, SELL, or NEUTRAL. confidence must be an integer from 0 to 100. "
            "risk_level must be LOW, MEDIUM, HIGH, or EXTREME. "
            "Do not recommend opening orders directly. Prefer NEUTRAL when the setup is unclear."
        )

    def build_input(self, snapshot: MarketSnapshot, context: str) -> str:
        h1_closes = [c.close for c in snapshot.candles_h1]
        m15_closes = [c.close for c in snapshot.candles_m15]
        ema50 = ema(h1_closes, 50)[-1] if len(h1_closes) >= 50 else 0.0
        ema200 = ema(h1_closes, 200)[-1] if len(h1_closes) >= 200 else 0.0
        return (
            f"Symbol: {snapshot.symbol}\n"
            f"Price: {snapshot.tick.mid:.2f}\n"
            "Spread policy: direction ignores spread, and RiskEngine does not block entries only because spread is wide.\n"
            f"H1 EMA50: {ema50:.2f}\n"
            f"H1 EMA200: {ema200:.2f}\n"
            f"H1 ADX14: {adx(snapshot.candles_h1, 14):.2f}\n"
            f"M15 RSI14: {rsi(m15_closes, 14):.2f}\n"
            f"M15 ATR14: {atr(snapshot.candles_m15, 14):.2f}\n"
            f"M15 recent support: {recent_low(snapshot.candles_m15, 24):.2f}\n"
            f"M15 recent resistance: {recent_high(snapshot.candles_m15, 24):.2f}\n"
            f"Extra technical context:\n{context or 'No extra technical context provided.'}"
        )
