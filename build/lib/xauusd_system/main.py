from __future__ import annotations

from xauusd_system.config import AppConfig
from xauusd_system.core.engine import TradingEngine
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.models import AccountState


def main() -> None:
    config = AppConfig()
    snapshot = MockMarketData().snapshot(symbol=config.symbol.symbol_candidates[0])
    account = AccountState(
        balance=config.default_account_balance,
        equity=config.default_account_balance,
        daily_realized_pnl=0.0,
        open_positions=0,
    )
    result = TradingEngine(config).evaluate_once(snapshot, account)

    print(f"symbol={snapshot.symbol}")
    print(f"price={snapshot.tick.mid:.2f} spread={snapshot.tick.spread:.2f}")
    print(f"horizon={result.horizon.horizon.value}")
    print(f"signal={result.signal.action.value} score={result.signal.score} risk={result.signal.risk_level.value}")
    for reason in result.signal.reasons:
        print(f"- {reason}")
    print(f"risk_allowed={result.risk.allowed} reason={result.risk.reason}")
    print(
        "risk_plan="
        f"lot={result.risk.lot_size} sl={result.risk.stop_loss} "
        f"tp={result.risk.take_profit} risk_amount={result.risk.risk_amount}"
    )
    for note in result.knowledge.notes:
        print(f"knowledge_note={note}")
    for warning in result.knowledge.warnings:
        print(f"knowledge_warning={warning}")
    for note in result.horizon.notes:
        print(f"horizon_note={note}")
    for warning in result.horizon.warnings:
        print(f"horizon_warning={warning}")
    print(f"execution={result.execution.accepted} {result.execution.message}")


if __name__ == "__main__":
    main()
