"""H1 — promotion_gate shadow_match lookup.

These tests verify the lookup helper that tags every decision with the gate
verdict without blocking live entries. The goal is to enable later A/B WR
comparison by `shadow_match.status`.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from xauusd_system.research import shadow_match as shadow_module


@pytest.fixture(autouse=True)
def _reset_cache():
    shadow_module.reset_cache_for_tests()
    yield
    shadow_module.reset_cache_for_tests()


def _write_gate(path: Path, setups: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": "ok", "setups": setups}), encoding="utf-8")


def test_no_setup_id_returns_no_setup_identity(tmp_path: Path) -> None:
    gate = tmp_path / "gate.json"
    _write_gate(gate, [])
    out = shadow_module.shadow_match_for(None, gate_path=gate)
    assert out["status"] == "no_setup_identity"
    assert out["setup_id"] is None
    assert out["gate_present"] is True


def test_setup_id_not_in_gate_returns_unmatched(tmp_path: Path) -> None:
    gate = tmp_path / "gate.json"
    _write_gate(gate, [{"setup_id": "setup:v1:gold:buy:trend", "status": "promoted"}])
    out = shadow_module.shadow_match_for("setup:v1:gold:sell:rangedrop", gate_path=gate)
    assert out["status"] == "unmatched"
    assert out["setup_id"] == "setup:v1:gold:sell:rangedrop"
    assert out["gate_present"] is True


def test_setup_id_matches_promoted(tmp_path: Path) -> None:
    gate = tmp_path / "gate.json"
    _write_gate(
        gate,
        [
            {
                "setup_id": "setup:v1:gold:buy:trend",
                "status": "promoted",
                "risk_tier": "A",
                "rationale": "stable WR",
            }
        ],
    )
    out = shadow_module.shadow_match_for("setup:v1:gold:buy:trend", gate_path=gate)
    assert out["status"] == "promoted"
    assert out["risk_tier"] == "A"
    assert out["rationale"] == "stable WR"


def test_gate_missing_returns_unmatched_with_flag(tmp_path: Path) -> None:
    gate = tmp_path / "nonexistent.json"
    out = shadow_module.shadow_match_for("setup:v1:gold:buy:trend", gate_path=gate)
    assert out["status"] == "unmatched"
    assert out["gate_present"] is False


def test_gate_corrupt_returns_unmatched(tmp_path: Path) -> None:
    gate = tmp_path / "gate.json"
    gate.write_text("not json{", encoding="utf-8")
    out = shadow_module.shadow_match_for("setup:v1:gold:buy:trend", gate_path=gate)
    assert out["status"] == "unmatched"


def test_cache_picks_up_mtime_change(tmp_path: Path) -> None:
    gate = tmp_path / "gate.json"
    _write_gate(gate, [{"setup_id": "alpha", "status": "candidate"}])

    out1 = shadow_module.shadow_match_for("alpha", gate_path=gate)
    assert out1["status"] == "candidate"

    # Bump mtime by writing new content with status=promoted
    import time as _t

    _t.sleep(0.05)  # ensure mtime tick
    _write_gate(gate, [{"setup_id": "alpha", "status": "promoted", "risk_tier": "B"}])

    out2 = shadow_module.shadow_match_for("alpha", gate_path=gate)
    assert out2["status"] == "promoted"
    assert out2["risk_tier"] == "B"


def test_shadow_match_from_signal_with_dict() -> None:
    """Accepts dict signals (post-asdict) and extracts setup_id properly."""
    signal_dict = {
        "forecast": {
            "setup_identity": {"setup_id": "setup:v1:gold:buy:trend"},
            "contract_version": "v2",
        }
    }
    out = shadow_module.shadow_match_from_signal(signal_dict, gate_path=Path("nonexistent.json"))
    assert out["setup_id"] == "setup:v1:gold:buy:trend"


def test_shadow_match_from_signal_with_no_forecast() -> None:
    out = shadow_module.shadow_match_from_signal({}, gate_path=Path("nonexistent.json"))
    assert out["status"] == "no_setup_identity"


def test_shadow_match_from_signal_with_object() -> None:
    """Accepts engine SignalDecision (object with .forecast attribute)."""
    class FakeSignal:
        forecast = {"setup_identity": {"setup_id": "setup:v1:gold:sell:x"}}

    out = shadow_module.shadow_match_from_signal(FakeSignal(), gate_path=Path("nonexistent.json"))
    assert out["setup_id"] == "setup:v1:gold:sell:x"
