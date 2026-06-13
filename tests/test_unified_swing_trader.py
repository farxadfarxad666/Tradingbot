"""Unified pipeline — swing edge + agent risk gates."""
from __future__ import annotations

from dataclasses import replace

from xauusd_system.config import AppConfig
from xauusd_system.research.swing_trader import SwingPaperTrader, SwingTraderState
from xauusd_system.research.unified_swing_trader import (
    SENSITIVE_LIBRARY,
    build_unified_trader,
    make_risk_gate,
)

SIG = {"direction": "BUY", "entry_price": 2600.0, "stop_loss": 2580.0, "atr": 10.0, "bar_time": "2026-06-10T10:00:00+00:00"}


def test_sensitive_library_three_bricks() -> None:
    assert {b.name for b in SENSITIVE_LIBRARY} == {"daily_swing", "h4_swing", "h2_swing"}


def test_gate_allows_clean_entry_and_sizes_lot() -> None:
    gate = make_risk_gate(risk_pct=0.01)
    allow, reason, lot = gate("daily_swing", SIG, SwingTraderState(balance=50_000.0))
    assert allow and reason == "ok"
    # 1% of $50k over a $20 stop on 100oz/lot -> ~0.25 lot.
    assert lot and lot > 0.01


def test_gate_vetoes_anti_hedge() -> None:
    gate = make_risk_gate(risk_pct=0.01)
    st = SwingTraderState(balance=50_000.0, open_positions={"h4_swing": {"direction": "SELL"}})
    allow, reason, _ = gate("daily_swing", SIG, st)
    assert not allow and "anti-hedge" in reason


def test_gate_vetoes_max_positions() -> None:
    cfg = replace(AppConfig().risk, max_open_positions=1)
    gate = make_risk_gate(risk_pct=0.01, config=cfg)
    st = SwingTraderState(balance=50_000.0, open_positions={"daily_swing": {"direction": "BUY"}})
    # same-direction (not a hedge) but at the position cap.
    allow, reason, _ = gate("h4_swing", SIG, st)
    assert not allow and "max_open_positions" in reason


def test_gate_caps_lot_to_single_loss_usd() -> None:
    cfg = replace(AppConfig().risk, max_single_loss_usd=200.0)
    gate = make_risk_gate(risk_pct=0.02, config=cfg)  # 2% of 50k = $1000 risk, capped to $200
    allow, reason, lot = gate("daily_swing", SIG, SwingTraderState(balance=50_000.0))
    assert allow
    # $200 cap over $20 stop on 100oz -> 0.1 lot ceiling.
    assert lot <= 0.10 + 1e-9


def test_gate_vetoes_session_blocked_sell_hour() -> None:
    cfg = replace(AppConfig().risk, session_blocked_sell_hours_utc=(10,))
    gate = make_risk_gate(risk_pct=0.01, config=cfg)
    sell = {**SIG, "direction": "SELL", "stop_loss": 2620.0}
    allow, reason, _ = gate("daily_swing", sell, SwingTraderState(balance=50_000.0))
    assert not allow and "session_blocked" in reason


def test_build_unified_trader_has_filter() -> None:
    tr = build_unified_trader(risk_pct=0.01, balance=50_000.0, state_path="data/runtime/test_unified_tmp.json", calendar_path=None)
    assert isinstance(tr, SwingPaperTrader)
    assert tr.entry_filter is not None
