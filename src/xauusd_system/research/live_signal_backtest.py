"""Live-signal backtest contract (Claude audit 2.1).

The legacy backtest (`research/backtest.py:_strict_signal`) runs a hardcoded
EMA/RSI/ADX rule that shares ZERO code with production. Live trading runs the
13-agent `SignalAggregator`. Any equity curve from the legacy path is the
performance of a strategy that does not run in production.

This module closes that gap. It reconstructs a `MarketSnapshot` from the
historical M15 candle series (resampling H1, mapping fundamentals.csv ->
MacroState, political.csv -> PoliticalState, calendar -> blackout flags) and
runs the SAME agent classes and the SAME `SignalAggregator.combine` the live
engine uses. Fidelity is by construction: the signal code path is identical;
only the snapshot is rebuilt from history.

Determinism / honesty notes:
  - The 3 AI/LLM agents are NOT run (no historical LLM votes exist for an
    arbitrary past bar). Their static weight is 0 unless provider=="openai",
    so omitting them matches a live tick where AI returned NEUTRAL/disabled.
  - Dynamic hit-rate weighting defaults OFF here: it reads the CURRENT
    agent_performance artifact, which would be lookahead bias on a past bar.
    Enable explicitly only for a "replay today's config" study.
  - H1 candles use only fully-closed hours relative to the current M15 bar,
    so no intrabar future leaks into the higher-timeframe view.
"""
from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timedelta, timezone

from xauusd_system.agents import (
    CandlestickAgent,
    CorrelationVetoAgent,
    FundamentalAgent,
    GoldRegimeAgent,
    MeanReversionAgent,
    ModelRankedIndicatorAgent,
    PoliticalAgent,
    RectangleBreakoutAgent,
    StructureFibonacciAgent,
    TechnicalAgent,
    TrendContextAgent,
    VolatilityRegimeAgent,
)
from xauusd_system.research.daily_swing import resample_timeframe
from xauusd_system.config import AgentWeights
from xauusd_system.core.aggregator import SignalAggregator
from xauusd_system.models import (
    Candle,
    MacroState,
    MarketSnapshot,
    PoliticalState,
    Tick,
    TradingHorizon,
)
from xauusd_system.research.dataset import FundamentalRow, PoliticalRow


# Window sizes handed to the agents. They never need more than this (H1 EMA200
# warmup is the binding constraint at ~210), so slicing keeps each per-bar
# agent call O(window) instead of O(history).
_M15_WINDOW = 250
_H1_WINDOW = 300
# Closed H4/D1 buckets handed to the higher-timeframe trend agent (D1 EMA50
# warmup ~50 needs comfortably more than 55).
_HTF_WINDOW = 130
# Minimum closed H1 candles before any agent can produce a trend opinion.
_MIN_H1 = 210
_MIN_M15 = 80


def resample_h1(m15_candles: list[Candle]) -> list[Candle]:
    """Aggregate an M15 series into hour-floored H1 candles (OHLCV)."""
    if not m15_candles:
        return []
    h1: list[Candle] = []
    bucket_start: datetime | None = None
    o = h = l = c = 0.0
    vol = 0
    for candle in m15_candles:
        hour = candle.time.replace(minute=0, second=0, microsecond=0)
        if bucket_start is None or hour != bucket_start:
            if bucket_start is not None:
                h1.append(Candle(time=bucket_start, open=o, high=h, low=l, close=c, tick_volume=vol))
            bucket_start = hour
            o, h, l, c, vol = candle.open, candle.high, candle.low, candle.close, 0
        h = max(h, candle.high)
        l = min(l, candle.low)
        c = candle.close
        vol += int(candle.tick_volume or 0)
    if bucket_start is not None:
        h1.append(Candle(time=bucket_start, open=o, high=h, low=l, close=c, tick_volume=vol))
    return h1


class LiveSignalEvaluator:
    """Reconstructs snapshots and runs the live agents+aggregator per bar.

    Build once per backtest, then call :meth:`evaluate(m15_candles, index)`
    for each bar — mirroring the ``(action, reason)`` contract of
    ``backtest._strict_signal`` so it can be dropped into the existing loop.
    """

    def __init__(
        self,
        *,
        symbol: str,
        m15_candles: list[Candle],
        fundamentals: list[FundamentalRow],
        politics: list[PoliticalRow],
        news_times: list[datetime],
        horizon: TradingHorizon,
        weights: AgentWeights | None = None,
        dynamic_weighting: bool = False,
        consensus_mode: bool = False,
        consensus_min_agents: int = 5,
        consensus_min_fraction: float = 0.6,
        agent_names: list[str] | None = None,
    ) -> None:
        self.symbol = symbol
        self.horizon = horizon
        all_agents = [
            ("technical", TechnicalAgent()),
            ("trend_context", TrendContextAgent()),
            ("candlestick", CandlestickAgent()),
            ("gold_regime", GoldRegimeAgent()),
            ("model_ranked_indicator", ModelRankedIndicatorAgent()),
            ("structure_fibonacci", StructureFibonacciAgent()),
            ("rectangle_breakout", RectangleBreakoutAgent()),
            ("fundamental", FundamentalAgent()),
            ("political", PoliticalAgent()),
            ("correlation_veto", CorrelationVetoAgent()),
            ("volatility_regime", VolatilityRegimeAgent()),
            ("mean_reversion", MeanReversionAgent()),
        ]
        if agent_names is not None:
            keep = set(agent_names)
            all_agents = [(n, a) for n, a in all_agents if n in keep]
        self._agents = [agent for _, agent in all_agents]
        self._aggregator = SignalAggregator(
            weights or AgentWeights(),
            dynamic_weighting=dynamic_weighting,
            consensus_mode=consensus_mode,
            consensus_min_agents=consensus_min_agents,
            consensus_min_fraction=consensus_min_fraction,
        )
        # Pre-resample H1 once; index its bucket-start times for O(log n) lookup.
        self._h1 = resample_h1(m15_candles)
        self._h1_starts = [candle.time for candle in self._h1]
        # H4 + D1 for the higher-timeframe trend authority (TrendContextAgent).
        # Epoch-floored buckets (same as the swing edge's resample) so the
        # agent's trend view matches the timeframe the edge actually trades.
        self._h4 = resample_timeframe(m15_candles, 4)
        self._h4_starts = [candle.time for candle in self._h4]
        self._d1 = resample_timeframe(m15_candles, 24)
        self._d1_starts = [candle.time for candle in self._d1]
        self._fundamentals = fundamentals
        self._fund_times = [row.time for row in fundamentals]
        self._politics = politics
        self._pol_times = [row.time for row in politics]
        self._news_times = sorted(news_times)

    def evaluate(self, m15_candles: list[Candle], index: int) -> tuple[str, str]:
        snapshot = self.build_snapshot(m15_candles, index)
        if snapshot is None:
            return "NO_TRADE", "insufficient_history"
        decisions = [agent.analyze(snapshot) for agent in self._agents]
        signal = self._aggregator.combine(
            self.symbol, decisions, snapshot.tick.time, self.horizon
        )
        action = signal.action.value
        if action not in {"BUY", "SELL"}:
            return "NO_TRADE", str(signal.forecast.get("basis", "aggregator_no_trade"))
        return action, f"aggregator_{action.lower()}"

    def build_snapshot(self, m15_candles: list[Candle], index: int) -> MarketSnapshot | None:
        if index < 0 or index >= len(m15_candles):
            return None
        current = m15_candles[index]
        now = current.time
        m15_window = m15_candles[max(0, index - _M15_WINDOW + 1) : index + 1]
        if len(m15_window) < _MIN_M15:
            return None
        # Only fully-closed H1 hours (start + 1h <= now) — no intrabar leak.
        closed_cutoff = now - timedelta(hours=1)
        h1_count = bisect_right(self._h1_starts, closed_cutoff)
        h1_window = self._h1[max(0, h1_count - _H1_WINDOW) : h1_count]
        if len(h1_window) < _MIN_H1:
            return None
        # Only fully-closed H4 / D1 buckets (start + period <= now) — the
        # bucket that contains `now` is still in progress, so exclude it: no
        # intrabar future leaks into the higher-timeframe trend view.
        h4_count = bisect_right(self._h4_starts, now - timedelta(hours=4))
        h4_window = self._h4[max(0, h4_count - _HTF_WINDOW) : h4_count]
        d1_count = bisect_right(self._d1_starts, now - timedelta(hours=24))
        d1_window = self._d1[max(0, d1_count - _HTF_WINDOW) : d1_count]
        tick = Tick(time=now, bid=current.close, ask=current.close)
        return MarketSnapshot(
            symbol=self.symbol,
            tick=tick,
            candles_m5=[],
            candles_m15=list(m15_window),
            candles_h1=list(h1_window),
            candles_h4=list(h4_window),
            candles_d1=list(d1_window),
            macro=self._macro_at(now),
            political=self._political_at(now),
        )

    def _macro_at(self, now: datetime) -> MacroState:
        row = self._latest(self._fundamentals, self._fund_times, now)
        event_now, event_soon = self._blackout_flags(now)
        if row is None:
            return MacroState(
                high_impact_event_now=event_now, high_impact_event_soon=event_soon
            )
        return MacroState(
            dxy_trend=row.dxy_trend,
            dxy_source="fundamentals",
            us10y_trend=row.us10y_trend,
            real_yield_trend=row.real_yield_trend,
            fed_bias=row.fed_bias,
            inflation_surprise=row.inflation_surprise,
            jobs_surprise=row.jobs_surprise,
            high_impact_event_now=event_now,
            high_impact_event_soon=event_soon,
        )

    def _political_at(self, now: datetime) -> PoliticalState:
        row = self._latest(self._politics, self._pol_times, now)
        if row is None:
            return PoliticalState()
        return PoliticalState(
            regime=row.regime,
            safe_haven_pressure=row.safe_haven_pressure,
            manual_note=f"backtest@{now.isoformat()}",
        )

    def _blackout_flags(self, now: datetime) -> tuple[bool, bool]:
        """Mirror EconomicCalendar.blackout_flags (before=60min, after=30min)."""
        event_now = False
        event_soon = False
        # Scan only the local neighbourhood of events around `now`.
        lo = bisect_right(self._news_times, now - timedelta(minutes=30)) - 1
        for j in range(max(0, lo), len(self._news_times)):
            event_time = self._news_times[j]
            if event_time - now > timedelta(minutes=60):
                break
            start = event_time - timedelta(minutes=60)
            end = event_time + timedelta(minutes=30)
            if start <= now <= end:
                event_now = True
            elif now < event_time and event_time - now <= timedelta(minutes=60):
                event_soon = True
        return event_now, event_soon

    @staticmethod
    def _latest(rows: list, times: list[datetime], now: datetime):
        if not rows:
            return None
        position = bisect_right(times, now) - 1
        return rows[position] if position >= 0 else None
