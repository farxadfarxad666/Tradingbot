"""Candlestick-pattern agent — reads the SHAPE of the candles, not indicators.

The other technical agents read derived indicators (EMA/ADX/RSI/breakouts).
None of them look at the raw candle anatomy — engulfings, pin bars, dojis —
the price-action signals a discretionary trader reads directly off the chart.

This agent inspects the last closed D1 candle (the edge's primary timeframe),
confirmed by the last closed H4 candle, and votes in the direction of a clean
reversal/continuation pattern. Doji / indecision → abstain. It is one more
INDEPENDENT view on the entry bar, deliberately deterministic (no ML, fully
testable) so it can be walk-forward validated like every other agent.
"""
from __future__ import annotations

from datetime import timedelta

from xauusd_system.agents.base import Agent
from xauusd_system.models import AgentDecision, Bias, Candle, MarketSnapshot, RiskLevel

_MIN_D1 = 3
_MIN_H4 = 3


def _body(c: Candle) -> float:
    return abs(c.close - c.open)


def _rng(c: Candle) -> float:
    return max(c.high - c.low, 1e-9)


def _upper_wick(c: Candle) -> float:
    return c.high - max(c.open, c.close)


def _lower_wick(c: Candle) -> float:
    return min(c.open, c.close) - c.low


def _is_bull(c: Candle) -> bool:
    return c.close > c.open


def _pattern(prev: Candle, cur: Candle) -> tuple[str, int]:
    """Return (signal, confidence) for the candle pair. signal in BUY/SELL/NONE."""
    body = _body(cur)
    rng = _rng(cur)
    # Doji / indecision — body is a tiny fraction of the range.
    if body <= 0.1 * rng:
        return "NONE", 0
    # Engulfing — current body fully covers the previous body, opposite colour.
    if (not _is_bull(prev)) and _is_bull(cur) and cur.close >= prev.open and cur.open <= prev.close:
        return "BUY", 72
    if _is_bull(prev) and (not _is_bull(cur)) and cur.open >= prev.close and cur.close <= prev.open:
        return "SELL", 72
    # Pin bars / hammer / shooting star — long rejection wick vs a small body.
    if _lower_wick(cur) >= 2.0 * body and _upper_wick(cur) <= body:
        return "BUY", 64
    if _upper_wick(cur) >= 2.0 * body and _lower_wick(cur) <= body:
        return "SELL", 64
    return "NONE", 0


class CandlestickAgent(Agent):
    name = "candlestick"

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        now = snapshot.tick.time
        valid_until = now + timedelta(hours=4)
        d1 = snapshot.candles_d1
        h4 = snapshot.candles_h4
        if len(d1) < _MIN_D1 or len(h4) < _MIN_H4:
            return self._neutral(snapshot, valid_until, "insufficient candle history")

        d1_sig, d1_conf = _pattern(d1[-2], d1[-1])
        h4_sig, _ = _pattern(h4[-2], h4[-1])

        if d1_sig == "NONE":
            return self._neutral(snapshot, valid_until, "no clean candlestick pattern on D1")

        confidence = d1_conf
        reason = f"D1 {('bull' if d1_sig=='BUY' else 'bear')} pattern"
        # H4 confirmation boosts conviction; H4 contradiction tempers it.
        if h4_sig == d1_sig:
            confidence = min(confidence + 12, 90)
            reason += " + H4 confirms"
        elif h4_sig != "NONE":
            confidence = max(confidence - 20, 0)
            reason += " (H4 disagrees)"

        bias = Bias.BUY if d1_sig == "BUY" else Bias.SELL
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=bias,
            confidence=int(confidence),
            risk_level=RiskLevel.MEDIUM,
            reason=reason,
            valid_until=valid_until,
            metadata={"d1_pattern": d1_sig, "h4_pattern": h4_sig},
        )

    def _neutral(self, snapshot: MarketSnapshot, valid_until, reason: str) -> AgentDecision:
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=Bias.NEUTRAL,
            confidence=0,
            risk_level=RiskLevel.HIGH,
            reason=reason,
            valid_until=valid_until,
        )
