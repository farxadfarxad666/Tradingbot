"""Operator config — single source of truth, validation, fail-safe, prop overrides."""
from __future__ import annotations

from xauusd_system.research.portfolio_config import (
    PortfolioConfig, apply_updates, load_config, save_config)


def test_defaults_and_derived() -> None:
    c = PortfolioConfig()
    assert c.per_trade_risk_pct == 0.006
    assert abs(c.total_risk_budget - 0.108) < 1e-9          # 0.006 * 18
    assert c.effective_daily_stop_pct == 0.05               # own limit (prop off)
    assert c.effective_total_stop_pct == 0.10


def test_save_load_roundtrip(tmp_path) -> None:
    p = tmp_path / "cfg.json"
    save_config(PortfolioConfig(per_trade_risk_pct=0.005, max_concurrent=12,
                                base_capital=200_000.0, symbols=("GOLD", "BTCUSD")), p)
    back = load_config(p)
    assert back.per_trade_risk_pct == 0.005 and back.max_concurrent == 12
    assert back.base_capital == 200_000.0 and back.symbols == ("GOLD", "BTCUSD")
    assert abs(back.total_risk_budget - 0.06) < 1e-9        # 0.005 * 12


def test_validation_clamps_insane_values(tmp_path) -> None:
    p = tmp_path / "cfg.json"
    c = apply_updates({"per_trade_risk_pct": 9.0, "max_concurrent": 9999,
                       "total_stop_pct": 5.0, "max_per_symbol": 0}, path=p)
    assert c.per_trade_risk_pct <= 0.02    # <= 2% per-field
    assert c.max_concurrent == 50          # <= 50
    assert c.total_stop_pct == 0.90        # <= 90%
    assert c.max_per_symbol == 1           # >= 1
    assert c.total_risk_budget <= 0.20     # H3: derived budget product is capped


def test_total_risk_budget_product_capped(tmp_path) -> None:
    # audit H3: per_trade 2% and max_concurrent 50 each pass the per-field clamp, but
    # their PRODUCT (100% of balance) must be capped — per_trade is scaled DOWN so the
    # aggregate open-risk budget can never exceed MAX_TOTAL_RISK_BUDGET (20%).
    p = tmp_path / "cfg.json"
    c = apply_updates({"per_trade_risk_pct": 0.02, "max_concurrent": 50}, path=p)
    assert c.total_risk_budget <= 0.20
    assert abs(c.per_trade_risk_pct - 0.004) < 1e-9       # 0.20 / 50
    c2 = apply_updates({"per_trade_risk_pct": 0.006, "max_concurrent": 18}, path=p)
    assert abs(c2.per_trade_risk_pct - 0.006) < 1e-9      # a safe combo is untouched


def test_nan_inf_clamp_to_safe_low_not_ceiling(tmp_path) -> None:
    # audit H1: NaN/inf would otherwise clamp to the UPPER bound (max risk + loosest
    # kill-switch). Must fall to the SAFE low end instead.
    p = tmp_path / "cfg.json"
    c = apply_updates({"per_trade_risk_pct": float("nan"), "total_stop_pct": float("inf"),
                       "daily_stop_pct": float("nan")}, path=p)
    assert c.per_trade_risk_pct == 0.0005   # low end, NOT the 0.02 ceiling
    assert c.total_stop_pct == 0.01
    assert c.daily_stop_pct == 0.005


def test_corrupt_file_fails_safe_to_defaults(tmp_path) -> None:
    p = tmp_path / "cfg.json"
    p.write_text("{ not json", encoding="utf-8")
    assert load_config(p).per_trade_risk_pct == 0.006      # defaults, never raises


def test_prop_mode_overrides_kill_limits(tmp_path) -> None:
    p = tmp_path / "cfg.json"
    c = apply_updates({"prop_mode": True, "prop_daily_dd_pct": 4.0, "prop_max_dd_pct": 8.0}, path=p)
    assert c.effective_daily_stop_pct == 0.04   # prop overrides own 5%
    assert c.effective_total_stop_pct == 0.08   # prop overrides own 10%
    c2 = apply_updates({"prop_mode": False}, path=p)
    assert c2.effective_daily_stop_pct == 0.05 and c2.effective_total_stop_pct == 0.10


def test_conviction_config_clamps_and_toggles(tmp_path) -> None:
    p = tmp_path / "cfg.json"
    assert PortfolioConfig().conviction_sizing is False and PortfolioConfig().conviction_cap == 3
    c = apply_updates({"conviction_sizing": True, "conviction_cap": 9}, path=p)
    assert c.conviction_sizing is True and c.conviction_cap == 4   # clamped to 2-4
    c2 = apply_updates({"conviction_cap": 1}, path=p)
    assert c2.conviction_cap == 2


def test_derisk_config_clamps(tmp_path) -> None:
    p = tmp_path / "cfg.json"
    assert PortfolioConfig().derisk_enabled is False
    c = apply_updates({"derisk_enabled": True, "derisk_floor_pct": 0.5, "derisk_mult": 5.0}, path=p)
    assert c.derisk_enabled is True and c.derisk_floor_pct == 0.09 and c.derisk_mult == 1.0  # clamped


def test_model_swap_toggle(tmp_path) -> None:
    p = tmp_path / "cfg.json"
    assert PortfolioConfig().model_swap is True              # default: model swap
    assert apply_updates({"model_swap": False}, path=p).model_swap is False


def test_conviction_mult_is_risk_neutralish() -> None:
    from xauusd_system.research.portfolio import conviction_mult
    # cap<=1 disables; higher alignment => bigger; div keeps avg ~1 (1->down, 3->up)
    assert conviction_mult(2, 1) == 1.0
    assert conviction_mult(1, 3) < 1.0 < conviction_mult(3, 3)
    assert conviction_mult(4, 3) == conviction_mult(3, 3)   # capped at 3


def test_symbols_dedupe_upper_and_never_empty(tmp_path) -> None:
    p = tmp_path / "cfg.json"
    c = apply_updates({"symbols": ["gold", "GOLD", " btcusd "]}, path=p)
    assert c.symbols == ("GOLD", "BTCUSD")      # uppercased + deduped
    c2 = apply_updates({"symbols": []}, path=p)
    assert len(c2.symbols) >= 1                  # never empty -> defaults


def test_presets_apply_and_clamp(tmp_path) -> None:
    from xauusd_system.research.portfolio_config import PRESETS, apply_preset
    p = tmp_path / "cfg.json"
    c = apply_preset("challenge", path=p)
    assert c.per_trade_risk_pct == 0.005 and c.conviction_cap == 4 and c.prop_dd_type == "static"
    c2 = apply_preset("income", path=p)
    assert c2.per_trade_risk_pct == 0.0012 and c2.derisk_enabled is True
    # presets must not touch the instrument set
    assert c2.symbols == c.symbols
    import pytest
    with pytest.raises(ValueError):
        apply_preset("nope", path=p)
