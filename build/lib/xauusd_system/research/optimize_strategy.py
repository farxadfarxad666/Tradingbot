from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

from xauusd_system.models import TradingHorizon
from xauusd_system.research.backtest import BacktestConfig, BacktestReport, run_backtest


@dataclass(frozen=True)
class CandidateResult:
    horizon: str
    min_adx: float
    min_ema_gap: float
    atr_stop_multiplier: float
    take_profit_r_multiple: float
    risk_per_trade_pct: float
    train_expectancy_r: float
    train_return_pct: float
    train_max_dd_pct: float
    train_trades: int
    validation_expectancy_r: float
    validation_return_pct: float
    validation_max_dd_pct: float
    validation_trades: int
    forward_expectancy_r: float
    forward_return_pct: float
    forward_max_dd_pct: float
    forward_trades: int
    score: float
    accepted: bool


def optimize_horizon(
    *,
    horizon: TradingHorizon,
    price_path: str | Path,
    fundamentals_path: str | Path,
    political_path: str | Path,
    calendar_path: str | Path,
) -> list[CandidateResult]:
    base = BacktestConfig.for_horizon(horizon)
    candidates: list[CandidateResult] = []
    for min_adx, min_ema_gap, atr_mult, rr in product(
        _adx_grid(horizon),
        _ema_gap_grid(horizon),
        _atr_grid(horizon),
        _rr_grid(horizon),
    ):
        cfg = replace(
            base,
            max_trades_per_day=_horizon_daily_cap(horizon),
            min_adx=min_adx,
            min_ema_gap=min_ema_gap,
            atr_stop_multiplier=atr_mult,
            take_profit_r_multiple=rr,
        )
        train, _ = run_backtest(
            price_path=price_path,
            fundamentals_path=fundamentals_path,
            political_path=political_path,
            calendar_path=calendar_path,
            config=cfg,
            from_date="2021-04-27",
            to_date="2024-12-31",
        )
        validation, _ = run_backtest(
            price_path=price_path,
            fundamentals_path=fundamentals_path,
            political_path=political_path,
            calendar_path=calendar_path,
            config=cfg,
            from_date="2025-01-01",
            to_date="2025-12-31",
        )
        forward, _ = run_backtest(
            price_path=price_path,
            fundamentals_path=fundamentals_path,
            political_path=political_path,
            calendar_path=calendar_path,
            config=cfg,
            from_date="2026-01-01",
            to_date="2026-04-27",
        )
        accepted = _accepted(train, validation)
        score = _score(train, validation, forward)
        candidates.append(
            CandidateResult(
                horizon=horizon.value,
                min_adx=min_adx,
                min_ema_gap=min_ema_gap,
                atr_stop_multiplier=atr_mult,
                take_profit_r_multiple=rr,
                risk_per_trade_pct=cfg.risk_per_trade_pct,
                train_expectancy_r=train.expectancy_r,
                train_return_pct=train.return_pct,
                train_max_dd_pct=train.max_drawdown_pct,
                train_trades=train.trade_count,
                validation_expectancy_r=validation.expectancy_r,
                validation_return_pct=validation.return_pct,
                validation_max_dd_pct=validation.max_drawdown_pct,
                validation_trades=validation.trade_count,
                forward_expectancy_r=forward.expectancy_r,
                forward_return_pct=forward.return_pct,
                forward_max_dd_pct=forward.max_drawdown_pct,
                forward_trades=forward.trade_count,
                score=round(score, 4),
                accepted=accepted,
            )
        )
    return sorted(candidates, key=lambda item: (item.accepted, item.score), reverse=True)


def save_candidates(candidates: list[CandidateResult], *, json_path: str | Path, csv_path: str | Path) -> None:
    json_target = Path(json_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps([asdict(item) for item in candidates], indent=2), encoding="utf-8")
    csv_target = Path(csv_path)
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    if not candidates:
        csv_target.write_text("", encoding="utf-8")
        return
    with csv_target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(candidates[0]).keys()))
        writer.writeheader()
        for item in candidates:
            writer.writerow(asdict(item))


def _accepted(train: BacktestReport, validation: BacktestReport) -> bool:
    return (
        train.trade_count >= 30
        and validation.trade_count >= 10
        and train.expectancy_r > 0.0
        and validation.expectancy_r > 0.0
        and train.max_drawdown_pct <= 15.0
        and validation.max_drawdown_pct <= 15.0
    )


def _score(train: BacktestReport, validation: BacktestReport, forward: BacktestReport) -> float:
    return (
        train.expectancy_r * 0.25
        + validation.expectancy_r * 0.55
        + forward.expectancy_r * 0.20
        - max(train.max_drawdown_pct, validation.max_drawdown_pct) / 100.0
    )


def _adx_grid(horizon: TradingHorizon) -> list[float]:
    if horizon == TradingHorizon.SHORT:
        return [28.0, 32.0, 36.0]
    if horizon == TradingHorizon.LONG:
        return [22.0, 26.0, 30.0]
    return [24.0, 28.0, 32.0]


def _ema_gap_grid(horizon: TradingHorizon) -> list[float]:
    if horizon == TradingHorizon.LONG:
        return [0.001, 0.0015, 0.002]
    return [0.001, 0.0015, 0.0025]


def _atr_grid(horizon: TradingHorizon) -> list[float]:
    if horizon == TradingHorizon.SHORT:
        return [0.9, 1.1, 1.3]
    if horizon == TradingHorizon.LONG:
        return [1.8, 2.2, 2.6]
    return [1.2, 1.5, 1.8]


def _rr_grid(horizon: TradingHorizon) -> list[float]:
    if horizon == TradingHorizon.SHORT:
        return [1.0, 1.2, 1.5]
    if horizon == TradingHorizon.LONG:
        return [2.0, 2.5, 3.0]
    return [1.5, 1.8, 2.2]


def _horizon_daily_cap(horizon: TradingHorizon) -> int:
    return 5 if horizon == TradingHorizon.SHORT else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward grid optimizer for strict GOLD strategy rules.")
    parser.add_argument("--horizon", choices=[item.value for item in TradingHorizon], default=TradingHorizon.LONG.value)
    parser.add_argument("--prices", default="data/raw/xauusd_prices.csv")
    parser.add_argument("--fundamentals", default="data/raw/fundamentals.csv")
    parser.add_argument("--politics", default="data/raw/political.csv")
    parser.add_argument("--calendar", default="data/raw/economic_calendar.csv")
    parser.add_argument("--json-output", default=None)
    parser.add_argument("--csv-output", default=None)
    args = parser.parse_args()

    horizon = TradingHorizon(args.horizon)
    json_output = args.json_output or f"artifacts/optimizer_{horizon.value.lower()}.json"
    csv_output = args.csv_output or f"artifacts/optimizer_{horizon.value.lower()}.csv"
    candidates = optimize_horizon(
        horizon=horizon,
        price_path=args.prices,
        fundamentals_path=args.fundamentals,
        political_path=args.politics,
        calendar_path=args.calendar,
    )
    save_candidates(candidates, json_path=json_output, csv_path=csv_output)
    best = candidates[0] if candidates else None
    if best is None:
        print("candidates=0")
        return
    print(
        f"candidates={len(candidates)} accepted={sum(1 for item in candidates if item.accepted)} "
        f"best_horizon={best.horizon} accepted={best.accepted} score={best.score} "
        f"params=min_adx:{best.min_adx},ema_gap:{best.min_ema_gap},atr:{best.atr_stop_multiplier},rr:{best.take_profit_r_multiple} "
        f"train_exp={best.train_expectancy_r} val_exp={best.validation_expectancy_r} fwd_exp={best.forward_expectancy_r}"
    )
    print(f"json={json_output}")
    print(f"csv={csv_output}")


if __name__ == "__main__":
    main()
