from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.indicators import adx, ema
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel


class ModelRankedIndicatorAgent(Agent):
    """Multi-confirmation BUY-only indicator from artifacts/indicator_discovery.json.

    Indicator-discovery on 5y M15 GOLD found:
      - EMA50/EMA200 trend BUY      — WR 51.65%, n=37983, score 1.16
      - ADX+EMA trend BUY (ADX>=25) — WR 51.69%, n=22044, score 0.90
      - M15 24-bar breakout BUY     — WR 52.54%, n= 5719, score 0.99 (best candidate)
      - All SELL variants           — WR 45-47%, score 0 (no historical edge → disabled)

    Old implementation: emitted BUY on every tick where price > 24-bar high.
    Resulted in WR=0% across 41 live votes (meta_filter walk_forward 2026):
    persistent re-vote inflated confidence on the same signal, and breakout
    triggered intra-bar without close confirmation.

    New implementation: combines 4 BUY conditions on H1 + M15 close data, emits
    BUY only with at least 3 confirmations on the most recent CLOSED M15 bar.
    SELL is never emitted (no historical edge). Weight=0 in AgentWeights until
    backtest confirms the multi-confirmation variant — operator bumps weight
    in dashboard to bring live.
    """

    name = "model_ranked_indicator"

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        now = snapshot.tick.time
        valid_until = now + timedelta(minutes=15)
        m15 = snapshot.candles_m15
        h1 = snapshot.candles_h1
        if len(m15) < 30 or len(h1) < 210:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.HIGH,
                reason="not enough candles for multi-confirmation indicator",
                valid_until=valid_until,
                metadata={"advisory_only": True},
            )

        h1_closes = [c.close for c in h1]
        ema50_h1 = ema(h1_closes, 50)[-1]
        ema200_h1 = ema(h1_closes, 200)[-1]
        adx_h1 = adx(h1, 14)
        last_close = m15[-1].close
        previous_24 = m15[-25:-1]
        previous_24_high = max(c.high for c in previous_24)
        prev_bar_close = m15[-2].close
        prev_bar_high_24 = max(c.high for c in m15[-26:-2])

        cond_ema_trend = ema50_h1 > ema200_h1
        cond_price_above_trend = last_close > ema50_h1
        cond_adx_strength = adx_h1 >= 25.0
        cond_breakout_now = last_close > previous_24_high and prev_bar_close <= prev_bar_high_24

        confirmations = sum(
            [
                cond_ema_trend,
                cond_price_above_trend,
                cond_adx_strength,
                cond_breakout_now,
            ]
        )
        metadata = {
            "advisory_only": True,
            "source": "artifacts/indicator_discovery.json",
            "variant": "multi_confirmation_v2",
            "cond_ema_trend": bool(cond_ema_trend),
            "cond_price_above_trend": bool(cond_price_above_trend),
            "cond_adx_strength": bool(cond_adx_strength),
            "cond_breakout_now": bool(cond_breakout_now),
            "confirmations": confirmations,
            "ema50_h1": round(ema50_h1, 5),
            "ema200_h1": round(ema200_h1, 5),
            "adx_h1": round(adx_h1, 2),
            "previous_24_high": round(previous_24_high, 5),
            "last_close": round(last_close, 5),
            "sell_disabled_reason": "indicator_discovery: all SELL variants score=0 historically",
        }

        if confirmations >= 4:
            confidence = 70
            reason = "indicator-discovery 4/4 BUY confirmations on bar close"
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.BUY,
                confidence=confidence,
                risk_level=RiskLevel.MEDIUM,
                reason=reason,
                valid_until=valid_until,
                metadata=metadata,
            )
        if confirmations == 3:
            confidence = 50
            reason = "indicator-discovery 3/4 BUY confirmations on bar close"
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.BUY,
                confidence=confidence,
                risk_level=RiskLevel.MEDIUM,
                reason=reason,
                valid_until=valid_until,
                metadata=metadata,
            )
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=Bias.NEUTRAL,
            confidence=0,
            risk_level=RiskLevel.MEDIUM,
            reason=f"indicator-discovery {confirmations}/4 confirmations — below 3 threshold",
            valid_until=valid_until,
            metadata=metadata,
        )
