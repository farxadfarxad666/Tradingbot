from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from xauusd_system.models import Candle, PoliticalRegime


@dataclass(frozen=True)
class FundamentalRow:
    time: datetime
    dxy_trend: float = 0.0
    us10y_trend: float = 0.0
    real_yield_trend: float = 0.0
    fed_bias: float = 0.0
    inflation_surprise: float = 0.0
    jobs_surprise: float = 0.0


@dataclass(frozen=True)
class PoliticalRow:
    time: datetime
    regime: PoliticalRegime = PoliticalRegime.NORMAL
    safe_haven_pressure: float = 0.0
    note: str = ""


@dataclass(frozen=True)
class TrainingExample:
    time: datetime
    features: dict[str, float]
    label: str
    future_return: float


def load_price_csv(path: str | Path) -> list[Candle]:
    rows: list[Candle] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                Candle(
                    time=_parse_time(row["time"]),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    tick_volume=int(float(row.get("tick_volume") or 0)),
                )
            )
    return rows


def load_fundamental_csv(path: str | Path) -> list[FundamentalRow]:
    rows: list[FundamentalRow] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                FundamentalRow(
                    time=_parse_time(row["time"]),
                    dxy_trend=float(row.get("dxy_trend") or 0.0),
                    us10y_trend=float(row.get("us10y_trend") or 0.0),
                    real_yield_trend=float(row.get("real_yield_trend") or 0.0),
                    fed_bias=float(row.get("fed_bias") or 0.0),
                    inflation_surprise=float(row.get("inflation_surprise") or 0.0),
                    jobs_surprise=float(row.get("jobs_surprise") or 0.0),
                )
            )
    return rows


def load_political_csv(path: str | Path) -> list[PoliticalRow]:
    rows: list[PoliticalRow] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                PoliticalRow(
                    time=_parse_time(row["time"]),
                    regime=PoliticalRegime(row.get("regime") or PoliticalRegime.NORMAL.value),
                    safe_haven_pressure=float(row.get("safe_haven_pressure") or 0.0),
                    note=row.get("note") or "",
                )
            )
    return rows


def _parse_time(value: str) -> datetime:
    value = value.strip().replace("Z", "+00:00")
    return datetime.fromisoformat(value)

