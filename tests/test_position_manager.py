from __future__ import annotations

from datetime import datetime, timezone

from xauusd_system.models import Candle
from xauusd_system.position_manager import (
    BOT_MAGIC,
    POSITION_TYPE_BUY,
    POSITION_TYPE_SELL,
    PositionSnapshot,
    build_basket_guard_plans,
    build_breakeven_plan,
    build_partial_close_volume,
    build_protection_plan,
    build_r_multiple_management_plan,
    build_trailing_plan,
)


def _position(**overrides) -> PositionSnapshot:
    values = {
        "ticket": 1,
        "symbol": "GOLD",
        "type": POSITION_TYPE_BUY,
        "volume": 0.01,
        "price_open": 4700.0,
        "price_current": 4704.0,
        "sl": 0.0,
        "tp": 0.0,
        "profit": 4.0,
        "comment": "test",
    }
    values.update(overrides)
    return PositionSnapshot(**values)


def test_protection_plan_for_unprotected_buy() -> None:
    plan = build_protection_plan(_position(), sl_distance=5.0, tp_distance=8.0, digits=2)

    assert plan.sl == 4695.0
    assert plan.tp == 4708.0


def test_protection_plan_for_unprotected_sell() -> None:
    plan = build_protection_plan(
        _position(type=POSITION_TYPE_SELL, price_current=4696.0),
        sl_distance=5.0,
        tp_distance=8.0,
        digits=2,
    )

    assert plan.sl == 4705.0
    assert plan.tp == 4692.0


def test_protection_plan_for_profitable_sell_keeps_tp_below_current_price() -> None:
    plan = build_protection_plan(
        _position(type=POSITION_TYPE_SELL, price_open=4704.81, price_current=4696.11),
        sl_distance=5.0,
        tp_distance=5.0,
        digits=2,
    )

    assert plan.sl == 4709.81
    assert plan.tp == 4691.11


def test_breakeven_plan_moves_buy_stop_above_open() -> None:
    plan = build_breakeven_plan(_position(price_current=4703.0), min_profit_distance=2.0, buffer_distance=0.2, digits=2)

    assert plan is not None
    assert plan.sl == 4700.2


def test_breakeven_plan_does_not_worsen_existing_buy_stop() -> None:
    plan = build_breakeven_plan(
        _position(price_current=4703.0, sl=4701.0),
        min_profit_distance=2.0,
        buffer_distance=0.2,
        digits=2,
    )

    assert plan is None


def test_trailing_plan_for_sell_locks_profit() -> None:
    plan = build_trailing_plan(
        _position(type=POSITION_TYPE_SELL, price_current=4695.0, sl=0.0),
        min_profit_distance=3.0,
        trail_distance=2.0,
        digits=2,
    )

    assert plan is not None
    assert plan.sl == 4697.0


def test_trailing_plan_does_not_worsen_existing_sell_stop() -> None:
    plan = build_trailing_plan(
        _position(type=POSITION_TYPE_SELL, price_current=4695.0, sl=4696.0),
        min_profit_distance=3.0,
        trail_distance=2.0,
        digits=2,
    )

    assert plan is None


def test_r_multiple_plan_moves_sell_to_breakeven_from_tp_implied_risk() -> None:
    plan = build_r_multiple_management_plan(
        _position(
            type=POSITION_TYPE_SELL,
            price_open=4620.0,
            price_current=4610.0,
            sl=4635.0,
            tp=4597.5,
        ),
        breakeven_at_r=0.60,
        breakeven_buffer_r=0.05,
        trail_start_r=1.20,
        trail_distance_r=0.65,
        target_r=1.50,
        digits=2,
    )

    assert plan is not None
    assert plan.action == "risk_reward"
    assert plan.sl == 4619.25
    assert plan.tp == 4597.5


def test_r_multiple_plan_default_breakeven_starts_at_one_r() -> None:
    before_one_r = build_r_multiple_management_plan(
        _position(
            type=POSITION_TYPE_BUY,
            price_open=4600.0,
            price_current=4609.0,
            sl=4590.0,
            tp=4615.0,
        ),
        breakeven_at_r=1.00,
        breakeven_buffer_r=0.00,
        digits=2,
    )
    at_one_r = build_r_multiple_management_plan(
        _position(
            type=POSITION_TYPE_BUY,
            price_open=4600.0,
            price_current=4610.0,
            sl=4590.0,
            tp=4615.0,
        ),
        breakeven_at_r=1.00,
        breakeven_buffer_r=0.00,
        digits=2,
    )

    assert before_one_r is None
    assert at_one_r is not None
    assert at_one_r.sl == 4600.0


def test_r_multiple_plan_locks_half_r_after_one_and_half_r() -> None:
    plan = build_r_multiple_management_plan(
        _position(
            type=POSITION_TYPE_BUY,
            price_open=4600.0,
            price_current=4615.0,
            sl=4600.0,
            tp=4620.0,
        ),
        breakeven_at_r=1.00,
        breakeven_buffer_r=0.00,
        lock_at_r=1.50,
        lock_profit_r=0.50,
        trail_start_r=2.00,
        target_r=2.00,
        digits=2,
    )

    assert plan is not None
    assert plan.sl == 4605.0
    assert "partial profit lock" in plan.reason


def test_r_multiple_plan_trails_sell_after_profit_threshold() -> None:
    plan = build_r_multiple_management_plan(
        _position(
            type=POSITION_TYPE_SELL,
            price_open=4620.0,
            price_current=4599.0,
            sl=4619.25,
            tp=4597.5,
        ),
        breakeven_at_r=0.60,
        breakeven_buffer_r=0.05,
        trail_start_r=1.20,
        trail_distance_r=0.65,
        target_r=1.50,
        digits=2,
    )

    assert plan is not None
    assert plan.sl == 4608.75


def test_r_multiple_plan_uses_structure_atr_trailing_for_strong_profit() -> None:
    now = datetime.now(timezone.utc)
    candles = [
        Candle(time=now, open=0.0, high=4590.0, low=4578.0, close=4585.0),
        Candle(time=now, open=0.0, high=4588.0, low=4579.0, close=4584.0),
        Candle(time=now, open=0.0, high=4586.0, low=4580.0, close=4583.0),
    ]
    plan = build_r_multiple_management_plan(
        _position(
            type=POSITION_TYPE_SELL,
            price_open=4620.0,
            price_current=4575.0,
            sl=4612.5,
            tp=4590.0,
        ),
        breakeven_at_r=1.00,
        breakeven_buffer_r=0.00,
        lock_at_r=1.50,
        lock_profit_r=0.50,
        trail_start_r=2.00,
        trail_distance_r=5.00,
        target_r=3.00,
        candles_m15=candles,
        digits=2,
    )

    assert plan is not None
    assert plan.sl == 4595.62
    assert "structure/ATR trailing" in plan.reason


def test_r_multiple_plan_never_closes_profitable_position() -> None:
    plan = build_r_multiple_management_plan(
        _position(
            type=POSITION_TYPE_SELL,
            price_open=4620.0,
            price_current=4595.0,
            sl=4619.25,
            tp=4590.0,
            profit=25.0,
        ),
        breakeven_at_r=0.60,
        breakeven_buffer_r=0.05,
        trail_start_r=1.20,
        trail_distance_r=0.65,
        target_r=1.50,
        digits=2,
    )

    assert plan is not None
    assert plan.action == "risk_reward"
    assert plan.tp == 4590.0
    assert plan.sl is not None


def test_r_multiple_plan_sets_missing_take_profit() -> None:
    plan = build_r_multiple_management_plan(
        _position(
            type=POSITION_TYPE_BUY,
            price_open=4600.0,
            price_current=4601.0,
            sl=4590.0,
            tp=0.0,
        ),
        breakeven_at_r=0.60,
        breakeven_buffer_r=0.05,
        trail_start_r=1.20,
        trail_distance_r=0.65,
        target_r=1.50,
        digits=2,
    )

    assert plan is not None
    assert plan.tp == 4615.0
    assert plan.sl == 4590.0


def test_basket_guard_moves_profitable_series_to_breakeven() -> None:
    plans = build_basket_guard_plans(
        [
            _position(
                ticket=1,
                type=POSITION_TYPE_SELL,
                price_open=4620.0,
                price_current=4610.0,
                sl=4635.0,
                tp=4597.5,
                profit=4.0,
            ),
            _position(
                ticket=2,
                type=POSITION_TYPE_SELL,
                price_open=4625.0,
                price_current=4610.0,
                sl=4640.0,
                tp=4602.5,
                profit=6.0,
            ),
        ],
        basket_breakeven_at_r=0.25,
        basket_lock_at_r=0.75,
        basket_lock_profit_r=0.10,
        target_r=1.50,
        contract_size=100.0,
        digits=2,
    )

    assert [plan.ticket for plan in plans] == [1, 2]
    assert [plan.sl for plan in plans] == [4620.0, 4625.0]
    assert all(plan.action == "basket_guard" for plan in plans)


def test_basket_guard_locks_profit_when_basket_is_strong() -> None:
    plans = build_basket_guard_plans(
        [
            _position(
                ticket=1,
                type=POSITION_TYPE_SELL,
                price_open=4620.0,
                price_current=4600.0,
                sl=4635.0,
                tp=4597.5,
                profit=20.0,
            ),
            _position(
                ticket=2,
                type=POSITION_TYPE_SELL,
                price_open=4625.0,
                price_current=4600.0,
                sl=4640.0,
                tp=4602.5,
                profit=25.0,
            ),
        ],
        basket_breakeven_at_r=0.25,
        basket_lock_at_r=0.75,
        basket_lock_profit_r=0.10,
        target_r=1.50,
        contract_size=100.0,
        digits=2,
    )

    assert [plan.sl for plan in plans] == [4618.5, 4623.5]


def test_partial_close_volume_closes_half_and_leaves_minimum() -> None:
    volume = build_partial_close_volume(
        _position(
            type=POSITION_TYPE_SELL,
            volume=0.03,
            price_open=4620.0,
            price_current=4605.0,
            sl=4635.0,
            tp=4597.5,
        ),
        partial_close_at_r=1.0,
        partial_close_fraction=0.5,
        target_r=1.5,
        volume_min=0.01,
        volume_step=0.01,
    )

    assert volume == 0.01


def test_partial_close_prefers_real_stop_loss_over_far_take_profit() -> None:
    volume = build_partial_close_volume(
        _position(
            type=POSITION_TYPE_SELL,
            volume=0.02,
            price_open=4620.0,
            price_current=4612.5,
            sl=4635.0,
            tp=4380.0,
        ),
        partial_close_at_r=0.5,
        partial_close_fraction=0.5,
        target_r=1.5,
        volume_min=0.01,
        volume_step=0.01,
    )

    assert volume == 0.01


def test_partial_close_volume_skips_minimum_lot_position() -> None:
    volume = build_partial_close_volume(
        _position(
            type=POSITION_TYPE_SELL,
            volume=0.01,
            price_open=4620.0,
            price_current=4605.0,
            sl=4635.0,
            tp=4597.5,
        ),
        partial_close_at_r=1.0,
        partial_close_fraction=0.5,
        target_r=1.5,
        volume_min=0.01,
        volume_step=0.01,
    )

    assert volume is None


def test_position_without_stop_loss_is_not_bot_managed_even_with_bot_magic() -> None:
    position = _position(magic=BOT_MAGIC, comment="xauusd-system", sl=0.0, tp=4590.0)

    assert not position.managed_by_bot


def test_position_with_stop_loss_magic_and_xauusd_comment_is_bot_managed() -> None:
    position = _position(magic=BOT_MAGIC, comment="xauusd-system", sl=4635.0, tp=4590.0)
    same_magic_manual = _position(magic=BOT_MAGIC, comment="manual same magic", sl=4635.0, tp=4590.0)

    assert position.managed_by_bot
    assert not same_magic_manual.managed_by_bot
