from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.indicators import adx, atr, ema, recent_high, recent_low, rsi
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel


class GoldRegimeAgent(Agent):
    """XAUUSD-specific regime classifier.

    This agent converts the Strategy Lab findings into a conservative live
    opinion. It does not force trades in mixed regimes; it gives direction only
    when gold structure is clean enough for the current approved logic.

    Beyond the direction vote, every decision now also exposes:
    - `regime_strength_score` (0–100): how clean the regime is right now.
    - `regime_degraded_from_previous` (bool): True when the score dropped by
      ≥ 20 vs the last call (clean trend → mixed). Lets PositionManager and
      the upcoming meta_filter tighten exits when structure weakens instead
      of waiting for a full reversal to register.
    """

    name = "gold_regime"

    # Maps regime label → strength score. Clean trends are the only setups
    # the strategy lab approves; mixed setups are advisory at best; the
    # neutral fallback (anything else) is unstructured noise.
    _REGIME_STRENGTH: dict[str, int] = {
        "gold_bull_trend_strong": 100,
        "gold_bear_trend_strong": 100,
        "gold_bull_trend_soft": 70,
        "gold_bear_trend_soft": 70,
        "gold_mixed_reclaim_strong": 55,
        "gold_mixed_reject_strong": 55,
        "gold_mixed_reclaim_soft": 35,
        "gold_mixed_reject_soft": 35,
    }
    _DEGRADATION_THRESHOLD: int = 20

    def __init__(self) -> None:
        self._previous_regime: str | None = None
        self._previous_strength: int | None = None

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        now = snapshot.tick.time
        valid_until = now + timedelta(minutes=15)
        if len(snapshot.candles_h1) < 200 or len(snapshot.candles_m15) < 50:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.HIGH,
                reason="not enough GOLD candle history",
                valid_until=valid_until,
            )

        h1_closes = [candle.close for candle in snapshot.candles_h1]
        m15_closes = [candle.close for candle in snapshot.candles_m15]
        ema50_h1 = ema(h1_closes, 50)[-1]
        ema200_h1 = ema(h1_closes, 200)[-1]
        price = snapshot.tick.mid
        adx_h1 = adx(snapshot.candles_h1, 14)
        rsi_m15 = rsi(m15_closes, 14)
        atr_m15 = atr(snapshot.candles_m15, 14)
        support_m15 = recent_low(snapshot.candles_m15, 24)
        resistance_m15 = recent_high(snapshot.candles_m15, 24)
        regime = _gold_regime(
            price=price,
            ema50_h1=ema50_h1,
            ema200_h1=ema200_h1,
            adx_h1=adx_h1,
        )

        bias = Bias.NEUTRAL
        confidence = 0
        reason = f"{regime}: gold structure is mixed; wait for validated breakout or rejection"

        if regime.startswith("gold_bull_trend"):
            bias = Bias.BUY
            confidence = 70 if "strong" in regime else 64
            reason = f"{regime}: historical GOLD blueprint favors BUY in clean bull trend"
        elif regime.startswith("gold_bear_trend"):
            bias = Bias.SELL
            confidence = 70 if "strong" in regime else 64
            reason = f"{regime}: clean bear structure favors SELL until reclaim"
        elif regime == "gold_mixed_reclaim_strong" and price > resistance_m15 and rsi_m15 < 72:
            bias = Bias.BUY
            confidence = 78
            reason = "gold_mixed_reclaim_strong: SHORT-horizon BUY after confirmed M15 resistance breakout"
        elif regime == "gold_mixed_reject_strong" and price < support_m15 and rsi_m15 > 28:
            bias = Bias.SELL
            confidence = 78
            reason = "gold_mixed_reject_strong: SHORT-horizon SELL after confirmed M15 support breakdown"

        risk = RiskLevel.MEDIUM if adx_h1 >= 20 else RiskLevel.HIGH

        regime_strength = self._REGIME_STRENGTH.get(regime, 0)
        degraded = (
            self._previous_strength is not None
            and regime_strength + self._DEGRADATION_THRESHOLD <= self._previous_strength
        )
        previous_regime = self._previous_regime
        previous_strength = self._previous_strength
        self._previous_regime = regime
        self._previous_strength = regime_strength

        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=bias,
            confidence=confidence,
            risk_level=risk,
            reason=reason,
            valid_until=valid_until,
            metadata={
                "regime": regime,
                "regime_strength_score": regime_strength,
                "regime_degraded_from_previous": bool(degraded),
                "previous_regime": previous_regime,
                "previous_regime_strength": previous_strength,
                "ema50_h1": ema50_h1,
                "ema200_h1": ema200_h1,
                "adx_h1": adx_h1,
                "rsi_m15": rsi_m15,
                "atr_m15": atr_m15,
                "support_m15": support_m15,
                "resistance_m15": resistance_m15,
                "strategy_lab_source": "artifacts/gold_strategy_blueprint.json",
            },
        )


def _gold_regime(*, price: float, ema50_h1: float, ema200_h1: float, adx_h1: float) -> str:
    price_above_ema50 = price > ema50_h1
    ema50_above_ema200 = ema50_h1 > ema200_h1
    strong_adx = adx_h1 >= 28.0
    if ema50_above_ema200 and price_above_ema50:
        return "gold_bull_trend_strong" if strong_adx else "gold_bull_trend_soft"
    if not ema50_above_ema200 and not price_above_ema50:
        return "gold_bear_trend_strong" if strong_adx else "gold_bear_trend_soft"
    if not ema50_above_ema200 and price_above_ema50:
        return "gold_mixed_reclaim_strong" if strong_adx else "gold_mixed_reclaim_soft"
    return "gold_mixed_reject_strong" if strong_adx else "gold_mixed_reject_soft"
