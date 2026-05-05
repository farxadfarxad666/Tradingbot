from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import sin

from xauusd_system.models import (
    Candle,
    MacroState,
    MarketSnapshot,
    PoliticalRegime,
    PoliticalState,
    Tick,
)


class MockMarketData:
    def snapshot(self, symbol: str = "GOLD") -> MarketSnapshot:
        now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        h1 = self._candles(now, 260, timedelta(hours=1), base=2340.0, drift=0.33, wave=7.0)
        m15 = self._candles(now, 120, timedelta(minutes=15), base=h1[-1].close - 8.0, drift=0.08, wave=3.5)
        m5 = self._candles(now, 120, timedelta(minutes=5), base=m15[-1].close - 3.0, drift=0.03, wave=1.4)
        price = m5[-1].close
        tick = Tick(time=now, bid=price - 0.05, ask=price + 0.05)
        return MarketSnapshot(
            symbol=symbol,
            tick=tick,
            candles_m5=m5,
            candles_m15=m15,
            candles_h1=h1,
            macro=MacroState(
                dxy_trend=-0.2,
                us10y_trend=-0.1,
                real_yield_trend=-0.2,
                fed_bias=-0.1,
                inflation_surprise=0.1,
                jobs_surprise=-0.1,
                high_impact_event_now=False,
                high_impact_event_soon=False,
            ),
            political=PoliticalState(
                regime=PoliticalRegime.NORMAL,
                safe_haven_pressure=0.2,
                manual_note="mock baseline",
            ),
        )

    @staticmethod
    def _candles(
        end: datetime,
        count: int,
        step: timedelta,
        base: float,
        drift: float,
        wave: float,
    ) -> list[Candle]:
        candles: list[Candle] = []
        previous_close = base
        start = end - (count - 1) * step
        for index in range(count):
            t = start + index * step
            trend = index * drift
            noise = sin(index / 5.0) * wave
            close = base + trend + noise
            open_price = previous_close
            high = max(open_price, close) + 1.15
            low = min(open_price, close) - 1.15
            candles.append(
                Candle(
                    time=t,
                    open=round(open_price, 2),
                    high=round(high, 2),
                    low=round(low, 2),
                    close=round(close, 2),
                    tick_volume=1000 + index,
                )
            )
            previous_close = close
        return candles
