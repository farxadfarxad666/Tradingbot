"""Mean-reversion agent for XAUUSD range/chop regimes.

Round-3 audit #5 + review 15:18 ownership. The system was 100% trend-
following before this — gold spends 40-50% of time in chop/range
regimes, and we were emitting NEUTRAL on all of them. This agent fills
that gap with three independent mean-reversion signals, fused into one
direction vote:

1. **Session-anchored VWAP bands.** UTC-day VWAP with rolling std
   produces 1σ/2σ/2.5σ bands. Touching the upper band ⇒ SELL bias;
   touching the lower ⇒ BUY bias. Beyond 2.5σ the gravitational pull
   weakens (Stoikov, microprice 2017) so we cap the bias confidence.

2. **M15 z-score on a 60-bar rolling window** (≈ 15 hours). When
   |z| ≥ 2 the price is statistically extended; entry on a return
   toward z=0. Cheaper-to-compute Ornstein-Uhlenbeck proxy without
   needing a calibrated half-life.

3. **Asian-session sweep + retest** (22:00-02:00 UTC). If price punches
   the Asian range high/low then reverses back inside within a few
   candles, fade the sweep. Coinmonks Goldmine strategy publishes
   ~82% WR for this on M15; we discount to ~60-65% expectation.

The agent ONLY emits a directional bias when the current regime looks
like range/chop:

- ADX(14) from H1 candles **< adx_max** (default 25 — trend strength
  too weak to ride).
- M15 ATR(10)/ATR(50) ratio **in [0.75, 1.25]** (volatility neither
  exploding nor dead).

Outside the range regime the agent stays NEUTRAL and out of the way.
The aggregator gives it a low default weight; flip to non-zero to
test in live. Default 0 — observation only until walk-forward proves
edge.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from statistics import fmean, pstdev

from xauusd_system.agents.base import Agent
from xauusd_system.indicators import adx, atr
from xauusd_system.models import AgentDecision, Bias, Candle, MarketSnapshot, RiskLevel


class MeanReversionAgent(Agent):
    """VWAP + z-score + Asian-sweep fade, gated to range regimes only."""

    name = "mean_reversion"

    def __init__(
        self,
        *,
        adx_max: float = 25.0,
        atr_ratio_min: float = 0.75,
        atr_ratio_max: float = 1.25,
        z_score_window: int = 60,
        z_score_entry: float = 2.0,
        vwap_band_sigma: float = 2.0,
        asian_window_utc: tuple[int, int] = (22, 2),
        asian_lookback_m15_bars: int = 16,
    ) -> None:
        self.adx_max = adx_max
        self.atr_ratio_min = atr_ratio_min
        self.atr_ratio_max = atr_ratio_max
        self.z_score_window = z_score_window
        self.z_score_entry = z_score_entry
        self.vwap_band_sigma = vwap_band_sigma
        self.asian_window_utc = asian_window_utc
        self.asian_lookback_m15_bars = asian_lookback_m15_bars

    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        valid_until = snapshot.tick.time + timedelta(minutes=15)
        candles_m15 = snapshot.candles_m15
        candles_h1 = snapshot.candles_h1
        price = snapshot.tick.mid

        if len(candles_m15) < max(50, self.z_score_window) or len(candles_h1) < 30:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.HIGH,
                reason="not enough candle history for mean-reversion",
                valid_until=valid_until,
            )

        # --- Regime filter: trade only in chop/range regimes ---
        regime_adx = adx(candles_h1, 14)
        atr_short = atr(candles_m15, 10)
        atr_long = atr(candles_m15, 50)
        atr_ratio = (atr_short / atr_long) if atr_long > 0 else 0.0
        in_range_regime = (
            regime_adx < self.adx_max
            and self.atr_ratio_min <= atr_ratio <= self.atr_ratio_max
        )
        if not in_range_regime:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.LOW,
                reason=(
                    f"regime not range: ADX={regime_adx:.1f} (max {self.adx_max:.1f}) "
                    f"atr_ratio={atr_ratio:.2f}"
                ),
                valid_until=valid_until,
                metadata={
                    "regime_adx": regime_adx,
                    "atr_ratio": atr_ratio,
                    "in_range_regime": False,
                    "advisory_only": True,
                },
            )

        # --- Signal 1: session-anchored VWAP bands ---
        vwap, vwap_std = _session_vwap_stats(candles_m15, snapshot.tick.time)
        upper_band = vwap + self.vwap_band_sigma * vwap_std
        lower_band = vwap - self.vwap_band_sigma * vwap_std
        vwap_bias = Bias.NEUTRAL
        if vwap_std > 0:
            if price >= upper_band:
                vwap_bias = Bias.SELL  # extended above → revert down
            elif price <= lower_band:
                vwap_bias = Bias.BUY  # extended below → revert up

        # --- Signal 2: M15 z-score ---
        closes = [c.close for c in candles_m15[-self.z_score_window:]]
        mean_c = fmean(closes)
        std_c = pstdev(closes) if len(closes) > 1 else 0.0
        z = (price - mean_c) / std_c if std_c > 0 else 0.0
        z_bias = Bias.NEUTRAL
        if z >= self.z_score_entry:
            z_bias = Bias.SELL
        elif z <= -self.z_score_entry:
            z_bias = Bias.BUY

        # --- Signal 3: Asian sweep + retest fade ---
        asian_bias, asian_note = _asian_sweep_signal(
            candles_m15,
            current_time=snapshot.tick.time,
            price=price,
            window=self.asian_window_utc,
            lookback_bars=self.asian_lookback_m15_bars,
        )

        # --- Combine: count agreements; only act if ≥2 of 3 align ---
        votes = [vwap_bias, z_bias, asian_bias]
        buys = sum(1 for v in votes if v == Bias.BUY)
        sells = sum(1 for v in votes if v == Bias.SELL)
        bias = Bias.NEUTRAL
        confidence = 0
        notes: list[str] = [
            f"range regime ADX={regime_adx:.1f} atr_ratio={atr_ratio:.2f}",
            f"vwap={vwap:.2f}±{vwap_std:.2f}σ bias={vwap_bias.value}",
            f"z_score={z:+.2f} bias={z_bias.value}",
            f"asian: {asian_note}",
        ]
        if buys >= 2 and sells == 0:
            bias = Bias.BUY
            confidence = 50 + min(buys, 3) * 10  # 60 / 70 / 80
        elif sells >= 2 and buys == 0:
            bias = Bias.SELL
            confidence = 50 + min(sells, 3) * 10

        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=bias,
            confidence=confidence,
            risk_level=RiskLevel.MEDIUM,
            reason="; ".join(notes),
            valid_until=valid_until,
            metadata={
                "regime_adx": regime_adx,
                "atr_ratio": atr_ratio,
                "in_range_regime": True,
                "vwap": vwap,
                "vwap_std": vwap_std,
                "z_score": z,
                "vwap_bias": vwap_bias.value,
                "z_bias": z_bias.value,
                "asian_bias": asian_bias.value,
                "advisory_only": False,
            },
        )


def _session_vwap_stats(
    candles_m15: list[Candle],
    tick_time: datetime,
) -> tuple[float, float]:
    """Session-anchored VWAP + std. Session = current UTC day from 00:00.

    Std is over typical-price (HLC/3) deviations from VWAP, volume-weighted.
    Returns (vwap, std). Falls back to (last_close, 0) if no in-session
    bars are available.
    """
    if tick_time.tzinfo is None:
        tick_time = tick_time.replace(tzinfo=timezone.utc)
    session_start = tick_time.replace(hour=0, minute=0, second=0, microsecond=0)
    session_bars: list[Candle] = []
    for candle in candles_m15:
        ts = candle.time
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        if ts >= session_start:
            session_bars.append(candle)
    if not session_bars:
        return candles_m15[-1].close if candles_m15 else 0.0, 0.0
    total_vol = 0.0
    sum_pv = 0.0
    typical_prices: list[tuple[float, float]] = []
    for c in session_bars:
        tp = (c.high + c.low + c.close) / 3.0
        vol = float(c.tick_volume or 0) or 1.0
        total_vol += vol
        sum_pv += tp * vol
        typical_prices.append((tp, vol))
    if total_vol <= 0:
        return session_bars[-1].close, 0.0
    vwap = sum_pv / total_vol
    var_num = 0.0
    for tp, vol in typical_prices:
        var_num += vol * (tp - vwap) ** 2
    variance = var_num / total_vol
    std = variance ** 0.5 if variance > 0 else 0.0
    return vwap, std


def _asian_sweep_signal(
    candles_m15: list[Candle],
    *,
    current_time: datetime,
    price: float,
    window: tuple[int, int],
    lookback_bars: int,
) -> tuple[Bias, str]:
    """Detect Asian-session sweep + retest fade.

    Build the Asian range high/low from the most recent contiguous block
    of M15 bars whose hour ∈ [window_start, window_end] (with wraparound
    at midnight). If the current price recently traded OUTSIDE that
    range and is now back INSIDE, emit a fade bias toward the centre of
    the range. Returns (bias, note).
    """
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    start_h, end_h = window
    asian_bars: list[Candle] = []
    for candle in candles_m15[-lookback_bars * 6:]:  # look back enough M15 to span Asian
        ts = candle.time
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        hour = ts.hour
        in_window = (
            (start_h <= hour or hour < end_h)
            if start_h > end_h  # wraparound (e.g. 22..02)
            else (start_h <= hour < end_h)
        )
        if in_window:
            asian_bars.append(candle)
    if len(asian_bars) < 4:
        return Bias.NEUTRAL, "no Asian range yet"
    a_high = max(c.high for c in asian_bars)
    a_low = min(c.low for c in asian_bars)
    if a_high <= a_low:
        return Bias.NEUTRAL, "degenerate Asian range"
    # Scan the bars AFTER the Asian session ended (London onwards) for a
    # sweep that broke and then closed back inside.
    post_asian: list[Candle] = []
    encountered_asian = False
    for candle in candles_m15[-lookback_bars * 6:]:
        if candle in asian_bars:
            encountered_asian = True
            continue
        if encountered_asian:
            post_asian.append(candle)
    swept_high = any(c.high > a_high for c in post_asian)
    swept_low = any(c.low < a_low for c in post_asian)
    inside_now = a_low <= price <= a_high
    if swept_high and inside_now:
        return Bias.SELL, f"swept Asian high {a_high:.2f}, back inside — fade short"
    if swept_low and inside_now:
        return Bias.BUY, f"swept Asian low {a_low:.2f}, back inside — fade long"
    return Bias.NEUTRAL, "no sweep+retest fade"
