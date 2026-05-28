from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.indicators import adx, atr, ema, recent_high, recent_low, rsi
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel


class TechnicalAgent(Agent):
    name = "technical"

    def __init__(
        self,
        buy_threshold: float = 45.0,
        sell_threshold: float = -55.0,
        tick_volume_multiplier: float = 0.0,
        tick_volume_lookback: int = 20,
    ) -> None:
        # Asymmetric defaults: SELL needs deeper conviction because gold has
        # an overnight gap-up bias. TradingEngine overwrites these on each
        # evaluate_once call from runtime RiskConfig so dashboard edits land
        # without a restart.
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        # Tick-volume breakout filter (round-3 audit #6 / #8 — MISSING).
        # When > 0, the current M15 bar's tick_volume must be at least
        # `multiplier × SMA(tick_volume, lookback)` for `breakout_up` /
        # `breakdown_down` to be honored; otherwise the breakout reason is
        # demoted and no score bonus is awarded. 0 disables.
        self.tick_volume_multiplier = tick_volume_multiplier
        self.tick_volume_lookback = tick_volume_lookback

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        candles_h1 = snapshot.candles_h1
        candles_m15 = snapshot.candles_m15
        now = snapshot.tick.time
        valid_until = now + timedelta(minutes=15)

        if len(candles_h1) < 200 or len(candles_m15) < 50:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.HIGH,
                reason="not enough candle history",
                valid_until=valid_until,
            )

        h1_closes = [c.close for c in candles_h1]
        m15_closes = [c.close for c in candles_m15]
        ema50 = ema(h1_closes, 50)[-1]
        ema200 = ema(h1_closes, 200)[-1]
        trend_adx = adx(candles_h1, 14)
        current = snapshot.tick.mid
        m15_rsi = rsi(m15_closes, 14)
        m15_atr = atr(candles_m15, 14)
        resistance = recent_high(candles_m15, 24)
        support = recent_low(candles_m15, 24)
        # Breakout detection on bar CLOSE — not on tick mid. Intra-bar tick
        # cross of the 24-bar high re-fired BUY signals on every iteration
        # until the bar closed back below, inflating confidence on the same
        # event. Now we check whether the LAST closed bar's close broke
        # the prior 24-bar range AND the previous bar did not.
        last_close_m15 = candles_m15[-1].close
        previous_24 = candles_m15[-25:-1]
        previous_resistance = max((item.high for item in previous_24), default=resistance)
        previous_support = min((item.low for item in previous_24), default=support)
        prev_bar_close = candles_m15[-2].close if len(candles_m15) >= 2 else last_close_m15
        prev_24_for_prev = candles_m15[-26:-2] if len(candles_m15) >= 26 else previous_24
        prev_bar_prev_resistance = max((item.high for item in prev_24_for_prev), default=previous_resistance)
        prev_bar_prev_support = min((item.low for item in prev_24_for_prev), default=previous_support)
        breakout_up = (
            last_close_m15 > previous_resistance
            and prev_bar_close <= prev_bar_prev_resistance
        )
        breakdown_down = (
            last_close_m15 < previous_support
            and prev_bar_close >= prev_bar_prev_support
        )

        # Tick-volume confirmation: require the entry bar's tick volume to
        # exceed `multiplier × SMA(tick_volume, lookback)`. False breakouts
        # often occur on quiet bars; volume-confirmed breakouts have a
        # measurably better follow-through rate. Demotes breakout flags to
        # False when volume is insufficient. 0 multiplier disables.
        volume_confirmed = True
        if self.tick_volume_multiplier > 0 and (breakout_up or breakdown_down):
            lookback = max(2, int(self.tick_volume_lookback))
            recent_vols = [int(getattr(c, "tick_volume", 0) or 0) for c in candles_m15[-lookback:]]
            if recent_vols and any(v > 0 for v in recent_vols):
                sma_vol = sum(recent_vols) / len(recent_vols)
                current_vol = int(getattr(candles_m15[-1], "tick_volume", 0) or 0)
                if current_vol < self.tick_volume_multiplier * sma_vol:
                    volume_confirmed = False
        if not volume_confirmed:
            if breakout_up:
                breakout_up = False
            if breakdown_down:
                breakdown_down = False

        score = 0
        reasons: list[str] = []

        if ema50 > ema200:
            score += 35
            reasons.append("H1 EMA50 above EMA200")
        elif ema50 < ema200:
            score -= 35
            reasons.append("H1 EMA50 below EMA200")

        if current > ema50:
            score += 20
            reasons.append("price above H1 EMA50")
        elif current < ema50:
            score -= 20
            reasons.append("price below H1 EMA50")

        if trend_adx >= 20:
            score += 10 if score >= 0 else -10
            reasons.append("ADX confirms trend")
        else:
            reasons.append("ADX weak")

        if m15_rsi < 35 and score > 0:
            score += 10
            reasons.append("M15 pullback RSI supports buy")
        elif m15_rsi > 65 and score < 0:
            score -= 10
            reasons.append("M15 pullback RSI supports sell")

        if breakout_up:
            # indicator_discovery: m15_24_bar_breakout BUY = 52.54% WR over
            # 5719 samples, score 0.989 (best candidate). Now scored directly
            # (was orphaned before — metadata logged but no score impact).
            score += 15
            reasons.append("M15 breakout above previous 24-bar resistance (BUY +15)")
        elif breakdown_down:
            # indicator_discovery: m15_24_bar_breakdown SELL has score=0 (WR
            # 45.93%, no historical edge). Observed but not scored.
            reasons.append("M15 breakdown below previous 24-bar support observed (no SELL edge)")
        elif self.tick_volume_multiplier > 0 and not volume_confirmed:
            reasons.append(
                f"M15 break filtered: tick volume below "
                f"{self.tick_volume_multiplier:.2f}× SMA({self.tick_volume_lookback})"
            )

        confidence = min(abs(score), 95)
        # Asymmetric thresholds: gold has structural overnight gap-up bias,
        # so symmetric ±45 thresholds over-emit SELL signals that lose to
        # gap traps. Instance attributes set by TradingEngine from runtime
        # config (RiskConfig.technical_buy_threshold / sell_threshold).
        if score >= self.buy_threshold:
            bias = Bias.BUY
        elif score <= self.sell_threshold:
            bias = Bias.SELL
        else:
            bias = Bias.NEUTRAL

        risk_level = RiskLevel.MEDIUM if trend_adx >= 20 else RiskLevel.HIGH
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=bias,
            confidence=int(confidence),
            risk_level=risk_level,
            reason=", ".join(reasons) or "no technical edge",
            valid_until=valid_until,
            metadata={
                "ema50_h1": ema50,
                "ema200_h1": ema200,
                "adx_h1": trend_adx,
                "rsi_m15": m15_rsi,
                "atr_m15": m15_atr,
                "support_m15": support,
                "resistance_m15": resistance,
                "previous_24_support_m15": previous_support,
                "previous_24_resistance_m15": previous_resistance,
                "m15_24_bar_breakout": breakout_up,
                "m15_24_bar_breakdown": breakdown_down,
                "breakout_score_source": "model_ranked_indicator",
            },
        )
