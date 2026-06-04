"""Observability-only score calibration in SignalAggregator.

The aggregator must record both raw and calibrated confidence in
math_breakdown when a mapping artifact is present, but it must NOT change
the action / threshold decision based on the calibrated value — that
requires walk-forward validation first.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.config import AppConfig
from xauusd_system.core.aggregator import SignalAggregator
from xauusd_system.models import (
    AgentDecision,
    Bias,
    RiskLevel,
    TradingHorizon,
)


def _make_decision(agent: str, bias: Bias, confidence: int, *, snapshot_time: datetime) -> AgentDecision:
    return AgentDecision(
        agent=agent,
        symbol="GOLD",
        bias=bias,
        confidence=confidence,
        risk_level=RiskLevel.MEDIUM,
        reason="test",
        valid_until=snapshot_time + timedelta(minutes=15),
        metadata={"adx_h1": 30.0, "rsi_m15": 50.0, "atr_m15": 5.0},
    )


def test_aggregator_emits_absent_calibration_when_no_mapping(tmp_path: Path) -> None:
    """When the artifact is missing the aggregator must surface that fact
    explicitly so post-mortem analysis can distinguish 'no mapping' from
    'mapping says raw == calibrated'."""
    config = AppConfig()
    missing = tmp_path / "calibration_mapping.json"
    aggregator = SignalAggregator(config.weights, calibration_path=missing)
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 75, snapshot_time=now)

    signal = aggregator.combine("GOLD", [technical], now, TradingHorizon.SHORT)

    math = signal.forecast["math_breakdown"]
    assert math["calibration_source"] == "absent"
    assert math["calibrated_confidence"] is None


def test_aggregator_applies_isotonic_mapping_when_artifact_present(tmp_path: Path) -> None:
    """When a valid mapping is present the aggregator records calibrated
    confidence alongside raw final_confidence — never replacing it."""
    config = AppConfig()
    mapping_path = tmp_path / "calibration_mapping.json"
    # Synthetic mapping that down-rates high raw confidence (a typical
    # finding: model is over-confident on the high tail).
    mapping_path.write_text(
        json.dumps(
            {
                "status": "calibration-mapping-ready",
                "sample_count": 200,
                "in_sample_brier": 0.21,
                "mapping_points": [
                    {"raw_probability": 0.0, "calibrated_probability": 0.0},
                    {"raw_probability": 0.5, "calibrated_probability": 0.45},
                    {"raw_probability": 0.9, "calibrated_probability": 0.6},
                    {"raw_probability": 1.0, "calibrated_probability": 0.7},
                ],
            }
        ),
        encoding="utf-8",
    )
    aggregator = SignalAggregator(config.weights, calibration_path=mapping_path)
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 90, snapshot_time=now)

    signal = aggregator.combine("GOLD", [technical], now, TradingHorizon.SHORT)

    math = signal.forecast["math_breakdown"]
    assert math["calibration_source"] == "isotonic_mapping_artifact"
    raw = math["final_confidence"]
    calibrated = math["calibrated_confidence"]
    assert calibrated is not None
    # The mapping is monotonic and maps the high tail down — calibrated
    # must be strictly below raw for confidence in the 70-100 band.
    assert calibrated < raw, f"calibration should down-rate raw={raw}, got calibrated={calibrated}"
    assert math["calibration_gap"] == round(calibrated - raw, 2)


def test_aggregator_does_not_use_calibrated_confidence_for_action(tmp_path: Path) -> None:
    """Safety: the action and threshold decision must still come from raw
    final_confidence. Calibration is observability-only until walk-forward
    proves it generalises."""
    config = AppConfig()
    mapping_path = tmp_path / "calibration_mapping.json"
    # Mapping that crushes calibrated confidence to ~5% — if the
    # aggregator used calibrated_confidence for thresholding, the BUY
    # would become NO_TRADE.
    mapping_path.write_text(
        json.dumps(
            {
                "status": "calibration-mapping-ready",
                "sample_count": 200,
                "in_sample_brier": 0.21,
                "mapping_points": [
                    {"raw_probability": 0.0, "calibrated_probability": 0.0},
                    {"raw_probability": 1.0, "calibrated_probability": 0.05},
                ],
            }
        ),
        encoding="utf-8",
    )
    aggregator = SignalAggregator(config.weights, calibration_path=mapping_path)
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 80, snapshot_time=now)

    signal = aggregator.combine("GOLD", [technical], now, TradingHorizon.SHORT)

    math = signal.forecast["math_breakdown"]
    assert math["calibrated_confidence"] is not None
    assert math["calibrated_confidence"] < 10.0
    # The action must still be derived from raw confidence (above the
    # SHORT-horizon 70 threshold), not the crushed calibrated value.
    if math["final_confidence"] >= math["threshold"]:
        assert signal.action.value == "BUY"


def test_aggregator_ignores_mapping_with_wrong_status(tmp_path: Path) -> None:
    """A file with the wrong status must be treated as absent so a partial
    or stale artifact doesn't silently change runtime behaviour."""
    config = AppConfig()
    mapping_path = tmp_path / "calibration_mapping.json"
    mapping_path.write_text(
        json.dumps(
            {
                "status": "something-else",
                "mapping_points": [
                    {"raw_probability": 0.0, "calibrated_probability": 0.0},
                    {"raw_probability": 1.0, "calibrated_probability": 1.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    aggregator = SignalAggregator(config.weights, calibration_path=mapping_path)
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 75, snapshot_time=now)

    signal = aggregator.combine("GOLD", [technical], now, TradingHorizon.SHORT)

    assert signal.forecast["math_breakdown"]["calibration_source"] == "absent"


def test_aggregator_ignores_mapping_with_too_few_points(tmp_path: Path) -> None:
    config = AppConfig()
    mapping_path = tmp_path / "calibration_mapping.json"
    mapping_path.write_text(
        json.dumps(
            {
                "status": "calibration-mapping-ready",
                "mapping_points": [{"raw_probability": 0.5, "calibrated_probability": 0.4}],
            }
        ),
        encoding="utf-8",
    )
    aggregator = SignalAggregator(config.weights, calibration_path=mapping_path)
    now = datetime.now(timezone.utc)
    technical = _make_decision("technical", Bias.BUY, 75, snapshot_time=now)

    signal = aggregator.combine("GOLD", [technical], now, TradingHorizon.SHORT)

    assert signal.forecast["math_breakdown"]["calibration_source"] == "absent"
