"""Calibrated-confidence decision switch (Claude audit 3.3).

Calibration was observability-only. With RiskConfig.use_calibrated_confidence
on AND a mapping artifact present, the aggregator must use the calibrated
confidence for the threshold/action decision; off, it must keep using raw.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.config import AppConfig
from xauusd_system.core.aggregator import SignalAggregator
from xauusd_system.models import AgentDecision, Bias, RiskLevel, TradeAction, TradingHorizon


def _decision(snapshot_time: datetime) -> AgentDecision:
    return AgentDecision(
        agent="technical",
        symbol="GOLD",
        bias=Bias.BUY,
        confidence=80,
        risk_level=RiskLevel.MEDIUM,
        reason="test",
        valid_until=snapshot_time + timedelta(minutes=15),
        metadata={"adx_h1": 30.0, "rsi_m15": 50.0, "atr_m15": 5.0},
    )


def _downrating_mapping(path: Path) -> None:
    # raw prob -> half: 0.90 -> 0.45 (i.e. 90% confidence -> 45%, below the
    # SHORT threshold of 70).
    payload = {
        "status": "calibration-mapping-ready",
        "mapping_points": [
            {"raw_probability": 0.0, "calibrated_probability": 0.0},
            {"raw_probability": 1.0, "calibrated_probability": 0.5},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_calibration_off_uses_raw_confidence_for_action(tmp_path: Path) -> None:
    mapping = tmp_path / "calibration_mapping.json"
    _downrating_mapping(mapping)
    now = datetime.now(timezone.utc)
    agg = SignalAggregator(
        AppConfig().weights, calibration_path=mapping, use_calibrated_confidence=False
    )
    signal = agg.combine("GOLD", [_decision(now)], now, TradingHorizon.SHORT)
    # Raw confidence (80 + adx bonus) >= 70 -> trades; calibration recorded only.
    assert signal.action == TradeAction.BUY
    assert signal.forecast["math_breakdown"]["decision_confidence_source"] == "raw"
    assert signal.forecast["math_breakdown"]["calibrated_confidence"] is not None


def test_calibration_on_uses_calibrated_confidence_for_action(tmp_path: Path) -> None:
    mapping = tmp_path / "calibration_mapping.json"
    _downrating_mapping(mapping)
    now = datetime.now(timezone.utc)
    agg = SignalAggregator(
        AppConfig().weights, calibration_path=mapping, use_calibrated_confidence=True
    )
    signal = agg.combine("GOLD", [_decision(now)], now, TradingHorizon.SHORT)
    # Calibrated confidence (~45) < threshold 70 -> stand down.
    assert signal.action == TradeAction.NO_TRADE
    assert signal.forecast["math_breakdown"]["decision_confidence_source"] == "calibrated"


def test_calibration_on_but_no_mapping_falls_back_to_raw(tmp_path: Path) -> None:
    missing = tmp_path / "absent.json"
    now = datetime.now(timezone.utc)
    agg = SignalAggregator(
        AppConfig().weights, calibration_path=missing, use_calibrated_confidence=True
    )
    signal = agg.combine("GOLD", [_decision(now)], now, TradingHorizon.SHORT)
    assert signal.action == TradeAction.BUY
    assert signal.forecast["math_breakdown"]["decision_confidence_source"] == "raw"
