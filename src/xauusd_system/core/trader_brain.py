from __future__ import annotations

from dataclasses import dataclass

from xauusd_system.core.aggregator import SignalAggregator
from xauusd_system.core.execution import ExecutionEngine
from xauusd_system.core.horizon import HorizonAssessment, HorizonSelector
from xauusd_system.core.risk import RiskEngine
from xauusd_system.knowledge import KnowledgeAssessment, TradingKnowledgeBase
from xauusd_system.models import (
    AccountState,
    AgentDecision,
    CompositeSignal,
    ExecutionResult,
    MarketSnapshot,
    RiskDecision,
    TradeRequest,
)


@dataclass(frozen=True)
class TraderBrainResult:
    signal: CompositeSignal
    risk: RiskDecision
    trade_request: TradeRequest | None
    execution: ExecutionResult
    knowledge: KnowledgeAssessment
    horizon: HorizonAssessment


class TraderBrain:
    """Central trading decision layer.

    Agents only produce opinions. TraderBrain is the only component that can
    convert those opinions into an approved trade request.
    """

    def __init__(
        self,
        aggregator: SignalAggregator,
        risk_engine: RiskEngine,
        execution_engine: ExecutionEngine,
        knowledge_base: TradingKnowledgeBase,
        horizon_selector: HorizonSelector,
    ) -> None:
        self.aggregator = aggregator
        self.risk_engine = risk_engine
        self.execution_engine = execution_engine
        self.knowledge_base = knowledge_base
        self.horizon_selector = horizon_selector

    def decide_and_execute(
        self,
        snapshot: MarketSnapshot,
        account: AccountState,
        agent_decisions: list[AgentDecision],
        trading_horizon,
    ) -> TraderBrainResult:
        horizon = self.horizon_selector.assess(trading_horizon, agent_decisions)
        signal = self.aggregator.combine(snapshot.symbol, agent_decisions, snapshot.tick.time, trading_horizon)
        knowledge = self.knowledge_base.assess(snapshot, signal, agent_decisions)
        risk = self.risk_engine.evaluate(signal, snapshot, account)
        trade_request = self.execution_engine.build_request(snapshot.symbol, risk)
        execution = self.execution_engine.execute_mock(trade_request)
        return TraderBrainResult(
            signal=signal,
            risk=risk,
            trade_request=trade_request,
            execution=execution,
            knowledge=knowledge,
            horizon=horizon,
        )
