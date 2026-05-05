from __future__ import annotations

from types import SimpleNamespace

from xauusd_system.mt5_account import _open_risk_amount


def test_open_risk_ignores_buy_stop_above_entry() -> None:
    positions = [
        SimpleNamespace(type=0, price_open=100.0, sl=101.0, volume=0.01),
    ]

    assert _open_risk_amount(positions, contract_size=100.0) == 0.0


def test_open_risk_ignores_sell_stop_below_entry() -> None:
    positions = [
        SimpleNamespace(type=1, price_open=100.0, sl=99.0, volume=0.01),
    ]

    assert _open_risk_amount(positions, contract_size=100.0) == 0.0


def test_open_risk_counts_unprotected_distance_to_loss_stop() -> None:
    positions = [
        SimpleNamespace(type=1, price_open=100.0, sl=105.0, volume=0.02),
    ]

    assert _open_risk_amount(positions, contract_size=100.0) == 10.0
