from __future__ import annotations

from datetime import datetime, timedelta, timezone

from xauusd_system.models import Candle
from xauusd_system.research.dataset import TrainingExample
from xauusd_system.research.features import build_feature_row
from xauusd_system.research.labeling import label_future_return
from xauusd_system.research.strategy_miner import mine_strategy_candidates
from xauusd_system.research.training import build_training_profile


def _candles(count: int = 240) -> list[Candle]:
    start = datetime(2021, 4, 27, tzinfo=timezone.utc)
    rows: list[Candle] = []
    for index in range(count):
        close = 1800.0 + index * 0.5
        rows.append(
            Candle(
                time=start + timedelta(hours=index),
                open=close - 0.2,
                high=close + 1.0,
                low=close - 1.0,
                close=close,
                tick_volume=1000,
            )
        )
    return rows


def test_feature_builder_creates_technical_macro_political_features() -> None:
    candles = _candles()

    features = build_feature_row(candles, 220, [], [])

    assert "ema50_distance" in features
    assert "real_yield_trend" in features
    assert "political_regime_score" in features


def test_label_future_return_marks_buy_move() -> None:
    label, future_return = label_future_return(_candles(), 200, horizon_bars=12, threshold=0.001)

    assert label == "BUY"
    assert future_return > 0


def test_training_profile_summarizes_examples() -> None:
    example = TrainingExample(
        time=datetime(2021, 4, 27, tzinfo=timezone.utc),
        features={"ema50_distance": 0.1, "dxy_trend": -0.2},
        label="BUY",
        future_return=0.01,
    )

    profile = build_training_profile([example], symbol="GOLD")

    assert profile.sample_count == 1
    assert profile.label_counts["BUY"] == 1
    assert profile.feature_means_by_label["BUY"]["dxy_trend"] == -0.2


def test_strategy_miner_ranks_rules_across_splits() -> None:
    candles = _candles(360)

    candidates = mine_strategy_candidates(candles, horizon_bars=8, step=2, cost_points=0.0)

    assert candidates
    assert candidates[0].score >= candidates[-1].score
    assert {item.family for item in candidates} & {"technical", "fundamental", "political", "combo"}
    assert candidates[0].train.sample_count > 0
    assert candidates[0].recommendation in {"candidate", "watch", "reject"}
