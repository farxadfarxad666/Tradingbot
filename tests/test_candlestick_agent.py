"""CandlestickAgent — raw price-action patterns on D1+H4."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from xauusd_system.agents.candlestick import CandlestickAgent
from xauusd_system.models import Bias, Candle, MacroState, MarketSnapshot, PoliticalState, Tick

_BASE = datetime(2026, 4, 1, tzinfo=timezone.utc)


def _c(o: float, h: float, l: float, cl: float, i: int = 0) -> Candle:
    return Candle(time=_BASE + timedelta(days=i), open=o, high=h, low=l, close=cl)


def _snap(d1: list[Candle], h4: list[Candle]) -> MarketSnapshot:
    return MarketSnapshot(
        symbol="XAUUSD",
        tick=Tick(time=_BASE + timedelta(days=5), bid=2000.0, ask=2000.0),
        candles_m5=[], candles_m15=[], candles_h1=[],
        candles_h4=h4, candles_d1=d1,
        macro=MacroState(), political=PoliticalState(),
    )


def test_bullish_engulfing_votes_buy() -> None:
    # prev red 2010->1990, current green 1985->2015 engulfs it.
    d1 = [_c(2050, 2055, 2045, 2050, 0), _c(2010, 2012, 1988, 1990, 1), _c(1985, 2016, 1984, 2015, 2)]
    h4 = list(d1)
    dec = CandlestickAgent().analyze(_snap(d1, h4))
    assert dec.bias == Bias.BUY
    assert dec.confidence >= 70  # engulfing + H4 confirm


def test_bearish_engulfing_votes_sell() -> None:
    d1 = [_c(1950, 1955, 1945, 1950, 0), _c(1990, 2012, 1988, 2010, 1), _c(2015, 2016, 1984, 1985, 2)]
    h4 = list(d1)
    dec = CandlestickAgent().analyze(_snap(d1, h4))
    assert dec.bias == Bias.SELL


def test_doji_is_neutral() -> None:
    # tiny body vs large range = indecision.
    d1 = [_c(2000, 2005, 1995, 2001, 0), _c(2000, 2003, 1997, 2000, 1), _c(2000, 2040, 1960, 2000.5, 2)]
    dec = CandlestickAgent().analyze(_snap(d1, list(d1)))
    assert dec.bias == Bias.NEUTRAL
