"""Live agent-council wiring — all agents vote on opening a trade."""
from __future__ import annotations

from xauusd_system.research.regime_filter import REGIME_BULL
from xauusd_system.research.swing_trader import SwingTraderState
from xauusd_system.research.unified_swing_trader import build_unified_trader, make_risk_gate

_BUY = {
    "direction": "BUY", "entry_price": 2600.0, "stop_loss": 2580.0, "atr": 10.0,
    "bar_time": "2026-06-10T10:00:00+00:00", "regime": REGIME_BULL,
}


def test_gate_vetoes_when_council_does_not_confirm() -> None:
    gate = make_risk_gate(risk_pct=0.01)
    sig = {**_BUY, "council_confirmed": False, "council_lean": -12.0}
    allow, reason, _ = gate("daily_swing", sig, SwingTraderState(balance=50_000.0))
    assert not allow and "council" in reason


def test_gate_allows_when_council_confirms() -> None:
    gate = make_risk_gate(risk_pct=0.01)
    sig = {**_BUY, "council_confirmed": True, "council_lean": 55.0}
    allow, reason, lot = gate("daily_swing", sig, SwingTraderState(balance=50_000.0))
    assert allow and reason == "ok" and lot and lot > 0


def test_gate_allows_when_no_council_tag() -> None:
    # Missing tag (council not wired) must not block.
    gate = make_risk_gate(risk_pct=0.01)
    allow, reason, _ = gate("daily_swing", dict(_BUY), SwingTraderState(balance=50_000.0))
    assert allow and reason == "ok"


def test_build_unified_trader_council_toggle() -> None:
    on = build_unified_trader(state_path="data/runtime/_t_council_on.json", enable_council=True, calendar_path=None)
    off = build_unified_trader(state_path="data/runtime/_t_council_off.json", enable_council=False, calendar_path=None)
    assert on.council_fn is not None
    assert off.council_fn is None
