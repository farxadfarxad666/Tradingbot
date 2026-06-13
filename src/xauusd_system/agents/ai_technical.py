from __future__ import annotations

from xauusd_system.agents.ai_base import AIJsonAgent
from xauusd_system.indicators import adx, atr, ema, recent_high, recent_low, rsi
from xauusd_system.models import AgentDecision, MarketSnapshot


class AITechnicalAgent(AIJsonAgent):
    name = "ai_technical"

    # Deterministic abstention thresholds. The agent's job is reframed from
    # "guess direction" (where it scored ~44% across all conditions) to
    # "confirm a CLEAN, trending setup, else stay out". Below this H1 ADX the
    # market is chop and direction calls are noise; an H1-vs-D1 trend conflict
    # is also a no-trade by construction.
    min_adx_for_ai: float = 20.0
    min_h1_candles: int = 200

    def _precheck(self, snapshot: MarketSnapshot) -> AgentDecision | None:
        h1 = snapshot.candles_h1
        if len(h1) < self.min_h1_candles:
            return self._abstain(snapshot, "insufficient_h1_history")
        closes = [c.close for c in h1]
        ema50 = ema(closes, 50)[-1]
        ema200 = ema(closes, 200)[-1]
        adx_h1 = adx(h1, 14)
        if adx_h1 < self.min_adx_for_ai:
            return self._abstain(snapshot, f"no_trend_adx={adx_h1:.1f}")
        d1 = getattr(snapshot, "candles_d1", []) or []
        if len(d1) >= 200:
            d1_closes = [c.close for c in d1]
            h1_bull = ema50 > ema200
            d1_bull = ema(d1_closes, 50)[-1] > ema(d1_closes, 200)[-1]
            if h1_bull != d1_bull:
                return self._abstain(snapshot, "mtf_conflict_h1_vs_d1")
        return None

    def instructions(self) -> str:
        return (
            "You are a selective XAUUSD technical CONFIRMATION agent in a multi-agent system. "
            "You are NOT asked to predict direction in all conditions — a deterministic gate has "
            "already confirmed the market is trending (H1 ADX >= 20) and higher timeframes do not "
            "conflict. Your job: judge whether THIS setup is a clean, high-quality continuation in "
            "the established trend direction, and abstain (NEUTRAL) the moment the picture is messy. "
            "Gold has a structural BUY edge on M15-H1 breakouts (5y: 52.54% WR on BUY breakout, ~0 edge "
            "on SELL breakdown), so demand stronger confluence for SELL than BUY. "
            "Commit a directional bias ONLY when: trend alignment (D1/H4/H1) agrees, the entry is a clean "
            "breakout/pullback (not mid-range chop), and tick-volume confirms (>1.2x avg). Otherwise NEUTRAL. "
            "Calibrate confidence honestly: 75-90 only on full multi-timeframe alignment + volume confirmation; "
            "55-70 on partial confluence; below 55 or any conflict -> NEUTRAL. Overconfidence is penalised. "
            "Return only JSON with keys: bias, confidence, risk_level, reason. "
            "bias must be BUY, SELL, or NEUTRAL; confidence 0-100; risk_level LOW/MEDIUM/HIGH/EXTREME. "
            "The reason must name the multi-timeframe picture and the single thing that would invalidate the setup. "
            "Do not recommend orders. When unsure, NEUTRAL is the correct, rewarded answer."
        )

    def build_input(self, snapshot: MarketSnapshot, context: str) -> str:
        h1 = snapshot.candles_h1
        m15 = snapshot.candles_m15
        m5 = snapshot.candles_m5
        h4 = getattr(snapshot, "candles_h4", []) or []
        d1 = getattr(snapshot, "candles_d1", []) or []
        h1_closes = [c.close for c in h1]
        m15_closes = [c.close for c in m15]
        ema50_h1 = ema(h1_closes, 50)[-1] if len(h1_closes) >= 50 else 0.0
        ema200_h1 = ema(h1_closes, 200)[-1] if len(h1_closes) >= 200 else 0.0
        ema50_d1 = ema([c.close for c in d1], 50)[-1] if len(d1) >= 50 else 0.0
        ema200_d1 = ema([c.close for c in d1], 200)[-1] if len(d1) >= 200 else 0.0
        ema50_h4 = ema([c.close for c in h4], 50)[-1] if len(h4) >= 50 else 0.0

        last_m15 = m15[-1] if m15 else None
        prev_m15 = m15[-2] if len(m15) >= 2 else None
        last_close = last_m15.close if last_m15 else snapshot.tick.mid
        prev_close = prev_m15.close if prev_m15 else last_close

        previous_24 = m15[-25:-1] if len(m15) >= 25 else []
        prev_resistance = max((c.high for c in previous_24), default=0.0) if previous_24 else 0.0
        prev_support = min((c.low for c in previous_24), default=0.0) if previous_24 else 0.0

        prev_24_for_prev = m15[-26:-2] if len(m15) >= 26 else previous_24
        prev_bar_prev_resistance = max((c.high for c in prev_24_for_prev), default=prev_resistance)
        prev_bar_prev_support = min((c.low for c in prev_24_for_prev), default=prev_support)
        breakout_up_now = (
            last_close > prev_resistance and prev_close <= prev_bar_prev_resistance
        ) if last_m15 and previous_24 else False
        breakdown_down_now = (
            last_close < prev_support and prev_close >= prev_bar_prev_support
        ) if last_m15 and previous_24 else False

        recent_volumes = [int(c.tick_volume or 0) for c in m15[-20:]]
        avg_volume = (sum(recent_volumes) / len(recent_volumes)) if recent_volumes else 0.0
        current_volume = int(last_m15.tick_volume or 0) if last_m15 else 0
        volume_ratio = (current_volume / avg_volume) if avg_volume > 0 else 0.0

        last_candle_body = abs(last_close - last_m15.open) if last_m15 else 0.0
        last_candle_range = (last_m15.high - last_m15.low) if last_m15 else 0.0
        body_ratio = (last_candle_body / last_candle_range) if last_candle_range > 0 else 0.0
        candle_direction = (
            "bullish" if last_m15 and last_close > last_m15.open
            else "bearish" if last_m15 and last_close < last_m15.open
            else "doji"
        )

        # M5 intraday momentum: last 12 bars (1 hour of M5)
        m5_closes = [c.close for c in m5[-12:]] if m5 else []
        m5_rsi = rsi([c.close for c in m5], 14) if len(m5) > 14 else 50.0
        m5_atr = atr(m5, 14) if len(m5) > 14 else 0.0
        m5_change_pct = (
            (m5_closes[-1] - m5_closes[0]) / m5_closes[0] * 100.0
            if len(m5_closes) >= 2 and m5_closes[0] > 0
            else 0.0
        )
        m5_last_3_dir = (
            "up" if len(m5) >= 3 and m5[-1].close > m5[-2].close > m5[-3].close
            else "down" if len(m5) >= 3 and m5[-1].close < m5[-2].close < m5[-3].close
            else "mixed"
        )

        return (
            f"Symbol: {snapshot.symbol}\n"
            f"Tick Price: {snapshot.tick.mid:.2f}  Spread: {snapshot.tick.spread:.3f}\n"
            f"Last M15 close: {last_close:.2f}  open: {last_m15.open if last_m15 else 0:.2f}  candle: {candle_direction} body_ratio={body_ratio:.2f}\n"
            "Spread policy: direction ignores spread, and RiskEngine does not block entries only because spread is wide.\n"
            f"\nMulti-timeframe trend:\n"
            f"  D1 EMA50: {ema50_d1:.2f}  EMA200: {ema200_d1:.2f}  alignment: {'BULL' if ema50_d1 > ema200_d1 > 0 else 'BEAR' if ema50_d1 < ema200_d1 and ema50_d1 > 0 else 'N/A'}\n"
            f"  H4 EMA50: {ema50_h4:.2f}  (price vs EMA: {'above' if last_close > ema50_h4 and ema50_h4 > 0 else 'below' if ema50_h4 > 0 else 'N/A'})\n"
            f"  H1 EMA50: {ema50_h1:.2f}  EMA200: {ema200_h1:.2f}  alignment: {'BULL' if ema50_h1 > ema200_h1 else 'BEAR'}\n"
            f"  H1 ADX14 (Wilder): {adx(h1, 14):.2f}  (trend strength)\n"
            f"\nM15 momentum + structure:\n"
            f"  RSI14: {rsi(m15_closes, 14):.2f}  ATR14: {atr(m15, 14):.2f}\n"
            f"  24-bar resistance: {recent_high(m15, 24):.2f}  support: {recent_low(m15, 24):.2f}\n"
            f"  Prev 24-bar resistance (excl. last): {prev_resistance:.2f}  support: {prev_support:.2f}\n"
            f"  Fresh breakout UP on last close: {breakout_up_now}\n"
            f"  Fresh breakdown DOWN on last close: {breakdown_down_now}\n"
            f"\nM5 intraday momentum (last hour):\n"
            f"  RSI14: {m5_rsi:.2f}  ATR14: {m5_atr:.4f}\n"
            f"  Last 12 bars price change: {m5_change_pct:+.2f}%\n"
            f"  Last 3 M5 closes direction: {m5_last_3_dir}\n"
            f"\nVolume:\n"
            f"  Last bar tick_volume: {current_volume}  20-bar avg: {avg_volume:.0f}  ratio: {volume_ratio:.2f}x\n"
            f"  (>1.5x = strong confirmation; <0.7x = weak/false breakout risk)\n"
            f"\nMacro context:\n"
            f"  DXY trend: {snapshot.macro.dxy_trend:.3f} ({snapshot.macro.dxy_source})\n"
            f"  US10Y trend: {snapshot.macro.us10y_trend:.3f}\n"
            f"  high_impact_event_now: {snapshot.macro.high_impact_event_now}  soon: {snapshot.macro.high_impact_event_soon}\n"
            f"\nExtra technical context:\n{context or 'No extra technical context provided.'}"
        )
