from __future__ import annotations

from dataclasses import dataclass

from xauusd_system.agents import (
    AIFundamentalAgent,
    AIMacroPoliticalAgent,
    AITechnicalAgent,
    CorrelationVetoAgent,
    FundamentalAgent,
    GoldRegimeAgent,
    MeanReversionAgent,
    ModelRankedIndicatorAgent,
    PoliticalAgent,
    RectangleBreakoutAgent,
    StructureFibonacciAgent,
    TechnicalAgent,
    VolatilityRegimeAgent,
)
from xauusd_system.ai.provider import build_llm_provider
from xauusd_system.config import AppConfig
from xauusd_system.core.aggregator import SignalAggregator
from xauusd_system.core.execution import ExecutionEngine
from xauusd_system.core.horizon import HorizonAssessment, HorizonSelector
from xauusd_system.core.risk import RiskEngine
from xauusd_system.core.trader_brain import TraderBrain
from xauusd_system.data.market_hours import is_forex_open, market_closed_reason
from xauusd_system.knowledge import KnowledgeAssessment, TradingKnowledgeBase
from xauusd_system.models import (
    AccountState,
    AgentDecision,
    Bias,
    CompositeSignal,
    ExecutionResult,
    MarketSnapshot,
    RiskDecision,
    RiskLevel,
    TradeRequest,
    TradingHorizon,
)


def _neutral_ai_decision(agent: Any, snapshot: MarketSnapshot, name: str) -> AgentDecision:
    """Audit-2 C-C: return a deterministic NEUTRAL decision when an AI thread
    crashes inside the executor. We do NOT re-call ``agent.analyze`` here —
    the OpenAI SDK already retries transient errors via ``max_retries`` and
    a second sync attempt only burns wall-clock under sustained rate-limit.
    """
    from datetime import timedelta

    return AgentDecision(
        agent=getattr(agent, "name", f"ai_{name}"),
        symbol=snapshot.symbol,
        bias=Bias.NEUTRAL,
        confidence=0,
        risk_level=RiskLevel.LOW,
        reason="AI agent threw inside parallel executor; returning NEUTRAL "
        "(SDK retries already attempted)",
        valid_until=snapshot.tick.time + timedelta(minutes=5),
        metadata={"provider": "error", "fallback": "engine_threadpool"},
    )


@dataclass(frozen=True)
class EngineResult:
    signal: CompositeSignal
    risk: RiskDecision
    trade_request: TradeRequest | None
    execution: ExecutionResult
    knowledge: KnowledgeAssessment
    horizon: HorizonAssessment


class TradingEngine:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.base_agents = [
            TechnicalAgent(),
            GoldRegimeAgent(),
            ModelRankedIndicatorAgent(),
            StructureFibonacciAgent(),
            RectangleBreakoutAgent(),
            FundamentalAgent(),
            PoliticalAgent(),
            # Advisory agents — bring DXY correlation + volatility regime
            # into the live aggregator (previously tested but unwired).
            CorrelationVetoAgent(),
            VolatilityRegimeAgent(),
            # Range-regime mean-reversion agent. Default weight=0 in
            # AgentWeights — observation only until walk-forward proves
            # edge; operator bumps weight in dashboard to bring it live.
            MeanReversionAgent(),
        ]
        provider = build_llm_provider(use_openai=True)
        self.ai_agents = {
            "technical": AITechnicalAgent(provider=provider),
            "fundamental": AIFundamentalAgent(provider=provider),
            "macro_political": AIMacroPoliticalAgent(provider=provider),
        }
        self.aggregator = SignalAggregator(
            config.weights,
            dynamic_weighting=getattr(config.risk, "dynamic_agent_weighting_enabled", True),
            dynamic_weight_min_samples=getattr(config.risk, "dynamic_weight_min_samples", 500),
            use_calibrated_confidence=getattr(config.risk, "use_calibrated_confidence", False),
            consensus_mode=getattr(config.risk, "consensus_mode_enabled", False),
            consensus_min_agents=getattr(config.risk, "consensus_min_agents", 5),
            consensus_min_fraction=getattr(config.risk, "consensus_min_fraction", 0.6),
        )
        self.risk_engine = RiskEngine(config.symbol, config.risk)
        self.execution_engine = ExecutionEngine(config.risk)
        self.knowledge_base = TradingKnowledgeBase(config.symbol)
        self.horizon_selector = HorizonSelector()
        self.trader_brain = TraderBrain(
            self.aggregator,
            self.risk_engine,
            self.execution_engine,
            self.knowledge_base,
            self.horizon_selector,
        )

    def evaluate_once(
        self,
        snapshot: MarketSnapshot,
        account: AccountState,
        *,
        enable_ai: bool = False,
        enable_ai_technical: bool = False,
        enable_ai_fundamental: bool = False,
        enable_ai_macro_political: bool = False,
        ai_context: str = "",
        ai_technical_context: str = "",
        ai_fundamental_context: str = "",
        ai_macro_political_context: str = "",
        trading_horizon: TradingHorizon = TradingHorizon.LONG,
    ) -> EngineResult:
        self._sync_agent_runtime_config()
        decisions = [agent.analyze(snapshot) for agent in self.base_agents]
        ai_settings = {
            "technical": (
                enable_ai or enable_ai_technical,
                ai_technical_context or ai_context,
            ),
            "fundamental": (
                enable_ai or enable_ai_fundamental,
                ai_fundamental_context or ai_context,
            ),
            "macro_political": (
                enable_ai or enable_ai_macro_political,
                ai_macro_political_context or ai_context,
            ),
        }
        disable_ai_runtime = bool(getattr(self.config.risk, "disable_ai_agents", False))
        # Per-agent AI kill list (audit 0.2). Named agents are forced off so no
        # OpenAI call is made (cost) and they contribute zero weight. Keyed by
        # full agent name ("ai_technical"); ai_agents dict keys are the short
        # form ("technical"), so we compare against "ai_{name}".
        disabled_ai_names = {
            str(n) for n in getattr(self.config.risk, "disabled_ai_agents", ()) or ()
        }
        # Skip OpenAI calls when forex market is closed (weekend). XAUUSD ticks
        # freeze Friday 21:00 UTC → Sunday 22:00 UTC, so running AI on stale
        # data is wasted spend. Returns NEUTRAL via the mock fallback path.
        market_is_open = is_forex_open(snapshot.tick.time)
        market_skip_reason = "" if market_is_open else market_closed_reason(snapshot.tick.time)
        # Run AI agents in parallel: a single 30s OpenAI hang must not stall the
        # 60s trader tick. Each agent.analyze() handles its own exceptions and
        # returns a NEUTRAL decision on failure, so we only need to fan out the
        # wall-clock cost.
        ai_jobs: list[tuple[str, "object", "object", bool]] = []
        for name, agent in self.ai_agents.items():
            enabled, context = ai_settings[name]
            if disable_ai_runtime or not market_is_open:
                enabled = False
            if f"ai_{name}" in disabled_ai_names:
                enabled = False
            agent.enabled = enabled
            ai_jobs.append((name, agent, context, enabled))

        if not ai_jobs:
            ai_decisions = []
        elif all(not enabled for *_, enabled in ai_jobs):
            # Fast path: nothing enabled, no thread-pool overhead.
            ai_decisions = [agent.analyze(snapshot, context=context) for _, agent, context, _ in ai_jobs]
        else:
            import concurrent.futures
            ai_decisions = [None] * len(ai_jobs)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(ai_jobs)) as pool:
                futures = {
                    pool.submit(agent.analyze, snapshot, context=context): idx
                    for idx, (_, agent, context, _) in enumerate(ai_jobs)
                }
                for fut in concurrent.futures.as_completed(futures):
                    idx = futures[fut]
                    try:
                        ai_decisions[idx] = fut.result()
                    except Exception:  # pragma: no cover - agent.analyze already swallows
                        # Audit-2 C-C: no synchronous fallback retry. The
                        # per-agent analyze() already catches exceptions and
                        # returns NEUTRAL; the OpenAI SDK retries 429/5xx via
                        # max_retries=2. Re-running synchronously here just
                        # doubles wall-clock burn under sustained rate-limit
                        # without improving the outcome.
                        name, agent, _ctx, _enabled = ai_jobs[idx]
                        ai_decisions[idx] = _neutral_ai_decision(agent, snapshot, name)
        decisions.extend(ai_decisions)
        horizon_risk_config, horizon_symbol_config = self.config.risk.for_horizon(
            trading_horizon.value,
            self.config.symbol,
        )
        self.trader_brain.risk_engine = RiskEngine(horizon_symbol_config, horizon_risk_config)
        self.trader_brain.execution_engine = ExecutionEngine(horizon_risk_config)
        result = self.trader_brain.decide_and_execute(
            snapshot,
            account,
            decisions,
            trading_horizon,
        )
        return EngineResult(
            signal=result.signal,
            risk=result.risk,
            trade_request=result.trade_request,
            execution=result.execution,
            knowledge=result.knowledge,
            horizon=result.horizon,
        )

    def _sync_agent_runtime_config(self) -> None:
        """Push runtime RiskConfig knobs into stateful base_agents.

        base_agents are constructed once but trader_loop reloads risk_config
        on every iteration. Without this sync, dashboard edits to TechnicalAgent
        thresholds (and any future agent knobs) require a process restart.
        """
        for agent in self.base_agents:
            if isinstance(agent, TechnicalAgent):
                agent.buy_threshold = float(
                    getattr(self.config.risk, "technical_buy_threshold", agent.buy_threshold)
                )
                agent.sell_threshold = float(
                    getattr(self.config.risk, "technical_sell_threshold", agent.sell_threshold)
                )
                agent.tick_volume_multiplier = float(
                    getattr(self.config.risk, "tick_volume_breakout_multiplier", agent.tick_volume_multiplier)
                )
                agent.tick_volume_lookback = int(
                    getattr(self.config.risk, "tick_volume_lookback_bars", agent.tick_volume_lookback)
                )
