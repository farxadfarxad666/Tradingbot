from __future__ import annotations

import argparse
from datetime import datetime, timezone

from xauusd_system.data.live_source import LiveDataSource
from xauusd_system.env import load_env_file
from xauusd_system.journal import TradeJournal


DEFAULT_HORIZONS = [15, 60, 240, 1440]


class OutcomeTracker:
    def __init__(self, journal: TradeJournal | None = None, live_source: LiveDataSource | None = None) -> None:
        self.journal = journal or TradeJournal()
        self.live_source = live_source or LiveDataSource()

    def evaluate(self, *, symbol: str = "GOLD", horizons: list[int] | None = None) -> int:
        current_price = self.live_source.snapshot(symbol=symbol).tick.mid
        evaluated_at = datetime.now(timezone.utc)
        count = 0
        for horizon in horizons or DEFAULT_HORIZONS:
            for decision in self.journal.pending_outcomes(horizon_minutes=horizon, now=evaluated_at):
                if str(decision["symbol"]) != symbol:
                    continue
                price_before = float(decision["price"])
                action = str(decision["action"])
                move_points = round(current_price - price_before, 2)
                direction_correct = _direction_correct(action, move_points)
                self.journal.record_outcome(
                    decision_id=int(decision["id"]),
                    horizon_minutes=horizon,
                    evaluated_at=evaluated_at,
                    price_after=round(current_price, 2),
                    move_points=move_points,
                    direction_correct=direction_correct,
                )
                count += 1
        self.journal.sync_trade_outcomes_from_deals(symbol=symbol)
        return count


def _direction_correct(action: str, move_points: float) -> bool | None:
    if action == "BUY":
        return move_points > 0
    if action == "SELL":
        return move_points < 0
    return None


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Evaluate journal outcomes after fixed horizons.")
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--horizons", default="15,60,240,1440")
    args = parser.parse_args()
    horizons = [int(item.strip()) for item in args.horizons.split(",") if item.strip()]
    count = OutcomeTracker().evaluate(symbol=args.symbol, horizons=horizons)
    print(f"outcomes_recorded={count}")


if __name__ == "__main__":
    main()
