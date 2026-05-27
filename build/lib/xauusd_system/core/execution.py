from __future__ import annotations

from uuid import uuid4

from xauusd_system.config import RiskConfig
from xauusd_system.models import ExecutionResult, RiskDecision, TradeAction, TradeRequest


class ExecutionEngine:
    def __init__(self, risk_config: RiskConfig) -> None:
        self.risk_config = risk_config

    def build_request(self, symbol: str, decision: RiskDecision) -> TradeRequest | None:
        if (
            not decision.allowed
            or decision.action == TradeAction.NO_TRADE
            or decision.stop_loss is None
            or decision.take_profit is None
        ):
            return None
        return TradeRequest(
            symbol=symbol,
            action=decision.action,
            lot_size=decision.lot_size,
            stop_loss=decision.stop_loss,
            take_profit=decision.take_profit,
            comment="xauusd-system",
        )

    def execute_mock(self, request: TradeRequest | None) -> ExecutionResult:
        if request is None:
            return ExecutionResult(False, None, "no approved trade request")
        if not self.risk_config.live_trading_enabled:
            return ExecutionResult(
                accepted=True,
                order_id=f"MOCK-{uuid4().hex[:10]}",
                message=(
                    f"mock accepted {request.action.value} {request.lot_size} "
                    f"{request.symbol} sl={request.stop_loss} tp={request.take_profit}"
                ),
            )
        return ExecutionResult(False, None, "live trading requires MT5Connector.send_order")

