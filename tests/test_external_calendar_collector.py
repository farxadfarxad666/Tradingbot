from __future__ import annotations

from xauusd_system.data.external_calendar_collector import _impact_from_importance


def test_impact_from_importance() -> None:
    assert _impact_from_importance("3") == "HIGH"
    assert _impact_from_importance("High") == "HIGH"
    assert _impact_from_importance("2") == "MEDIUM"
    assert _impact_from_importance("1") == "LOW"
    assert _impact_from_importance("") == "MEDIUM"

