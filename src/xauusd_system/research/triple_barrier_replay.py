from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Literal

from xauusd_system.models import Candle


BarrierOutcome = Literal["win", "loss", "timeout", "ambiguous", "not_matured"]


@dataclass(frozen=True)
class TripleBarrierLabel:
    entry_time: str
    action: str
    entry_price: float
    stop_loss: float
    take_profit: float
    vertical_barrier_time: str | None
    outcome: BarrierOutcome
    exit_time: str | None
    exit_price: float | None
    bars_held: int
    mfe_points: float
    mae_points: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def label_triple_barrier(
    candles: list[Candle],
    *,
    entry_time: datetime,
    action: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    horizon_bars: int,
    point: float = 0.01,
) -> TripleBarrierLabel:
    """Label one candidate entry by TP/SL/time barrier.

    Same-candle TP+SL hits are intentionally `ambiguous`, never wins. Use M1
    or tick data for production promotion; M15 labels are scouting only.
    """

    normalized_action = action.upper()
    if normalized_action not in {"BUY", "SELL"}:
        raise ValueError(f"action must be BUY or SELL, got {action!r}")
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be positive")
    if point <= 0:
        raise ValueError("point must be positive")
    if not candles:
        return _empty_label(
            entry_time=entry_time,
            action=normalized_action,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason="no candles",
        )

    index = _entry_index(candles, entry_time)
    if index is None:
        return _empty_label(
            entry_time=entry_time,
            action=normalized_action,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason="entry after last candle",
        )

    end_index = min(index + horizon_bars, len(candles) - 1)
    future = candles[index + 1 : end_index + 1]
    if not future:
        return _empty_label(
            entry_time=entry_time,
            action=normalized_action,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason="no future candles",
        )

    mfe_points = 0.0
    mae_points = 0.0
    for offset, candle in enumerate(future, start=1):
        mfe_points, mae_points = _update_excursions(
            action=normalized_action,
            candle=candle,
            entry_price=entry_price,
            point=point,
            mfe_points=mfe_points,
            mae_points=mae_points,
        )
        hit_tp, hit_sl = _barrier_hits(
            action=normalized_action,
            candle=candle,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )
        if hit_tp and hit_sl:
            return TripleBarrierLabel(
                entry_time=entry_time.isoformat(),
                action=normalized_action,
                entry_price=round(entry_price, 5),
                stop_loss=round(stop_loss, 5),
                take_profit=round(take_profit, 5),
                vertical_barrier_time=candles[end_index].time.isoformat(),
                outcome="ambiguous",
                exit_time=candle.time.isoformat(),
                exit_price=None,
                bars_held=offset,
                mfe_points=round(mfe_points, 2),
                mae_points=round(mae_points, 2),
                reason="tp and sl touched inside same candle",
            )
        if hit_tp:
            return TripleBarrierLabel(
                entry_time=entry_time.isoformat(),
                action=normalized_action,
                entry_price=round(entry_price, 5),
                stop_loss=round(stop_loss, 5),
                take_profit=round(take_profit, 5),
                vertical_barrier_time=candles[end_index].time.isoformat(),
                outcome="win",
                exit_time=candle.time.isoformat(),
                exit_price=round(take_profit, 5),
                bars_held=offset,
                mfe_points=round(mfe_points, 2),
                mae_points=round(mae_points, 2),
                reason="take_profit touched before stop_loss",
            )
        if hit_sl:
            return TripleBarrierLabel(
                entry_time=entry_time.isoformat(),
                action=normalized_action,
                entry_price=round(entry_price, 5),
                stop_loss=round(stop_loss, 5),
                take_profit=round(take_profit, 5),
                vertical_barrier_time=candles[end_index].time.isoformat(),
                outcome="loss",
                exit_time=candle.time.isoformat(),
                exit_price=round(stop_loss, 5),
                bars_held=offset,
                mfe_points=round(mfe_points, 2),
                mae_points=round(mae_points, 2),
                reason="stop_loss touched before take_profit",
            )

    final = candles[end_index]
    matured = end_index == index + horizon_bars
    return TripleBarrierLabel(
        entry_time=entry_time.isoformat(),
        action=normalized_action,
        entry_price=round(entry_price, 5),
        stop_loss=round(stop_loss, 5),
        take_profit=round(take_profit, 5),
        vertical_barrier_time=final.time.isoformat(),
        outcome="timeout" if matured else "not_matured",
        exit_time=final.time.isoformat(),
        exit_price=round(final.close, 5),
        bars_held=len(future),
        mfe_points=round(mfe_points, 2),
        mae_points=round(mae_points, 2),
        reason="vertical barrier reached" if matured else "not enough future candles",
    )


def _entry_index(candles: list[Candle], entry_time: datetime) -> int | None:
    times = [candle.time for candle in candles]
    index = bisect_left(times, entry_time)
    if index >= len(candles):
        return None
    return index


def _barrier_hits(*, action: str, candle: Candle, stop_loss: float, take_profit: float) -> tuple[bool, bool]:
    if action == "BUY":
        return candle.high >= take_profit, candle.low <= stop_loss
    return candle.low <= take_profit, candle.high >= stop_loss


def _update_excursions(
    *,
    action: str,
    candle: Candle,
    entry_price: float,
    point: float,
    mfe_points: float,
    mae_points: float,
) -> tuple[float, float]:
    if action == "BUY":
        mfe = max(mfe_points, (candle.high - entry_price) / point)
        mae = max(mae_points, (entry_price - candle.low) / point)
        return mfe, mae
    mfe = max(mfe_points, (entry_price - candle.low) / point)
    mae = max(mae_points, (candle.high - entry_price) / point)
    return mfe, mae


def _empty_label(
    *,
    entry_time: datetime,
    action: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    reason: str,
) -> TripleBarrierLabel:
    return TripleBarrierLabel(
        entry_time=entry_time.isoformat(),
        action=action,
        entry_price=round(entry_price, 5),
        stop_loss=round(stop_loss, 5),
        take_profit=round(take_profit, 5),
        vertical_barrier_time=None,
        outcome="not_matured",
        exit_time=None,
        exit_price=None,
        bars_held=0,
        mfe_points=0.0,
        mae_points=0.0,
        reason=reason,
    )
