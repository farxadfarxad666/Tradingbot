from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from xauusd_system.config import (
    AppConfig,
    load_runtime_app_config,
    save_runtime_app_config,
)


def _make_config(min_signal_score: float = 75.0) -> AppConfig:
    base = AppConfig()
    return replace(base, risk=replace(base.risk, min_signal_score=min_signal_score))


def test_save_runtime_app_config_writes_target_path(tmp_path: Path) -> None:
    target = tmp_path / "risk_config.json"
    save_runtime_app_config(_make_config(82.0), target, risk_mode="berserk")

    assert target.exists()
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["risk_mode"] == "berserk"
    assert payload["risk"]["min_signal_score"] == 82.0


def test_save_runtime_app_config_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "risk_config.json"
    save_runtime_app_config(_make_config(70.0), target)

    leftovers = [p.name for p in tmp_path.iterdir() if p.name != target.name]
    assert leftovers == []


def test_save_runtime_app_config_preserves_previous_on_failure(tmp_path: Path) -> None:
    """If the replace step fails, the previously-saved config must be intact
    so that trader_loop's next reload does not lose its overrides."""
    target = tmp_path / "risk_config.json"
    save_runtime_app_config(_make_config(60.0), target, risk_mode="safe")
    original_text = target.read_text(encoding="utf-8")

    with patch("xauusd_system.config.os.replace", side_effect=OSError("simulated fail")):
        with pytest.raises(OSError, match="simulated fail"):
            save_runtime_app_config(_make_config(90.0), target, risk_mode="berserk")

    # Original file must be unchanged byte-for-byte.
    assert target.read_text(encoding="utf-8") == original_text
    # No temp file leaked despite the exception.
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != target.name]
    assert leftovers == []


def test_save_runtime_app_config_overwrites_existing_atomically(tmp_path: Path) -> None:
    target = tmp_path / "risk_config.json"
    save_runtime_app_config(_make_config(55.0), target, risk_mode="safe")
    save_runtime_app_config(_make_config(95.0), target, risk_mode="berserk")

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["risk_mode"] == "berserk"
    assert payload["risk"]["min_signal_score"] == 95.0


def test_load_runtime_app_config_reads_saved_state(tmp_path: Path) -> None:
    target = tmp_path / "risk_config.json"
    save_runtime_app_config(_make_config(73.0), target)

    loaded = load_runtime_app_config(path=target)
    assert loaded.risk.min_signal_score == 73.0
