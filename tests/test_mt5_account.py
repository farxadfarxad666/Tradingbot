from __future__ import annotations

from types import SimpleNamespace

from xauusd_system.mt5_account import BOT_MAGIC, _is_bot_managed_position, _open_risk_amount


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


def test_no_stop_position_is_treated_as_manual_not_bot_managed() -> None:
    position = SimpleNamespace(magic=BOT_MAGIC, comment="xauusd-system", sl=0.0)

    assert not _is_bot_managed_position(position)


def test_bot_managed_position_requires_bot_identity_and_stop_loss() -> None:
    bot_position = SimpleNamespace(magic=BOT_MAGIC, comment="xauusd-system", sl=105.0)
    same_magic_manual = SimpleNamespace(magic=BOT_MAGIC, comment="manual same magic", sl=105.0)
    manual_position = SimpleNamespace(magic=0, comment="manual", sl=105.0)

    assert _is_bot_managed_position(bot_position)
    assert not _is_bot_managed_position(same_magic_manual)
    assert not _is_bot_managed_position(manual_position)
