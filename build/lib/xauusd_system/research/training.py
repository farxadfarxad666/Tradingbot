from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from xauusd_system.research.dataset import (
    FundamentalRow,
    PoliticalRow,
    TrainingExample,
    load_fundamental_csv,
    load_political_csv,
    load_price_csv,
)
from xauusd_system.research.features import build_feature_cache, build_feature_row
from xauusd_system.research.labeling import label_future_return


@dataclass(frozen=True)
class TrainingProfile:
    symbol: str
    start_date: str
    end_date: str
    sample_count: int
    label_counts: dict[str, int]
    feature_means_by_label: dict[str, dict[str, float]]
    notes: list[str]


def build_training_examples(
    price_path: str | Path,
    fundamental_path: str | Path | None = None,
    political_path: str | Path | None = None,
    *,
    horizon_bars: int = 12,
    threshold: float = 0.0025,
) -> list[TrainingExample]:
    candles = load_price_csv(price_path)
    fundamentals: list[FundamentalRow] = (
        load_fundamental_csv(fundamental_path) if fundamental_path and Path(fundamental_path).exists() else []
    )
    politics: list[PoliticalRow] = (
        load_political_csv(political_path) if political_path and Path(political_path).exists() else []
    )

    examples: list[TrainingExample] = []
    cache = build_feature_cache(candles)
    start_index = 200
    stop_index = max(start_index, len(candles) - horizon_bars)
    for index in range(start_index, stop_index):
        features = build_feature_row(candles, index, fundamentals, politics, cache)
        label, future_return = label_future_return(candles, index, horizon_bars, threshold)
        examples.append(
            TrainingExample(
                time=candles[index].time,
                features=features,
                label=label,
                future_return=future_return,
            )
        )
    return examples


def build_training_profile(
    examples: list[TrainingExample],
    *,
    symbol: str = "GOLD",
    start_date: str = "2021-04-27",
    end_date: str = "2026-04-27",
) -> TrainingProfile:
    counts = Counter(example.label for example in examples)
    sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    label_counts: dict[str, int] = defaultdict(int)

    for example in examples:
        label_counts[example.label] += 1
        for name, value in example.features.items():
            sums[example.label][name] += value

    means: dict[str, dict[str, float]] = {}
    for label, feature_sums in sums.items():
        count = max(label_counts[label], 1)
        means[label] = {name: value / count for name, value in feature_sums.items()}

    notes = [
        "Profile summarizes historical regimes; it is not a guarantee of future profitability.",
        "Use only after out-of-sample and forward testing.",
        "Keep risk engine veto authority above learned profile output.",
    ]
    return TrainingProfile(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        sample_count=len(examples),
        label_counts=dict(counts),
        feature_means_by_label=means,
        notes=notes,
    )


def save_training_profile(profile: TrainingProfile, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(asdict(profile), indent=2), encoding="utf-8")


def load_training_profile(path: str | Path) -> TrainingProfile | None:
    source = Path(path)
    if not source.exists():
        return None
    data = json.loads(source.read_text(encoding="utf-8"))
    return TrainingProfile(**data)


def default_profile_path() -> Path:
    return Path("artifacts") / "training_profile.json"


def five_year_date_range() -> tuple[str, str]:
    return "2021-04-27", date(2026, 4, 27).isoformat()
