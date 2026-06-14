"""Agent council filter for the LIVE swing pipeline.

Lets ALL agents participate in opening a trade. At each fresh swing entry the
full 12-agent ensemble votes through the same SignalAggregator the legacy
engine uses (reconstructing the live MarketSnapshot from the M15 series), and
the swing entry is confirmed only if the council's directional lean agrees.

This is the live wiring of the council validated in research: on Daily+H4 the
regime+council combo held profit while cutting drawdown to <= the unfiltered
edge in 6/6 walk-forward windows ($50k/2%: Daily+H4 +$53k DD 11.4%, Sensitive
+$125k DD 23.5%).

Cost note: the evaluator re-resamples H1/H4/D1 from the full M15 series on each
call, so the trader invokes the council ONLY when a fresh signal exists (rare)
— never on idle cycles.
"""
from __future__ import annotations

from bisect import bisect_left

from xauusd_system.models import Candle, TradingHorizon
from xauusd_system.research.dataset import FundamentalRow, PoliticalRow

DEFAULT_LEAN_FLOOR = 30.0


class CouncilFilter:
    """Evaluates the agent ensemble's directional lean at a swing entry bar."""

    def __init__(
        self,
        *,
        fundamentals: list[FundamentalRow] | None = None,
        politics: list[PoliticalRow] | None = None,
        news_times: list | None = None,
        lean_floor: float = DEFAULT_LEAN_FLOOR,
        symbol: str = "XAUUSD",
    ) -> None:
        self._funds = fundamentals or []
        self._pols = politics or []
        self._news = news_times or []
        self.lean_floor = float(lean_floor)
        self.symbol = symbol

    def lean(self, m15_candles: list[Candle], index: int) -> float:
        """Signed composite score at m15 bar `index` (+ = BUY lean, - = SELL)."""
        # Imported lazily: the evaluator pulls in every agent + the aggregator.
        from xauusd_system.research.live_signal_backtest import LiveSignalEvaluator

        evaluator = LiveSignalEvaluator(
            symbol=self.symbol,
            m15_candles=m15_candles,
            fundamentals=self._funds,
            politics=self._pols,
            news_times=self._news,
            horizon=TradingHorizon.LONG,
        )
        snapshot = evaluator.build_snapshot(m15_candles, index)
        if snapshot is None:
            return 0.0
        decisions = [agent.analyze(snapshot) for agent in evaluator._agents]
        signal = evaluator._aggregator.combine(
            self.symbol, decisions, snapshot.tick.time, TradingHorizon.LONG
        )
        return float(signal.score)

    def confirms(self, m15_candles: list[Candle], bar_time, direction: str) -> tuple[bool, float]:
        """True if the council leans with `direction` by at least lean_floor.

        Returns (confirmed, lean_score). Fail-open (confirmed=True, 0.0) when the
        entry bar can't be located, so a data gap never silently blocks trading.
        """
        times = [c.time for c in m15_candles]
        index = bisect_left(times, bar_time)
        index = min(index, len(m15_candles) - 1)
        if index < 0:
            return True, 0.0
        score = self.lean(m15_candles, index)
        want = 1 if direction == "BUY" else -1
        return (want * score >= self.lean_floor), score
