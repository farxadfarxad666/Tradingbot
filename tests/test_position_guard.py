from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import xauusd_system.position_guard as guard_module
from xauusd_system.position_guard import (
    GuardConfig,
    GuardState,
    _load_max_single_loss,
    _tick,
    _Logger,
    _StatusWriter,
)
from xauusd_system.position_manager import PositionSnapshot, PositionActionResult


def _snapshot(*, ticket: int, profit: float, side: int = 1, sl: float = 1.0) -> PositionSnapshot:
    """SELL position by default (side=1) with bot magic + comment so managed_by_bot is True."""
    return PositionSnapshot(
        ticket=ticket,
        symbol="GOLD",
        type=side,
        volume=0.10,
        price_open=2400.0,
        price_current=2410.0,
        sl=sl,
        tp=2380.0,
        profit=profit,
        comment="xauusd guard test",
        magic=260427,
    )


@pytest.fixture
def tmp_runtime(tmp_path: Path) -> Path:
    (tmp_path / "data" / "runtime" / "logs").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def base_config(tmp_runtime: Path) -> GuardConfig:
    return GuardConfig(
        symbol="GOLD",
        tick_seconds=30,
        floating_loss_multiplier=1.1,
        risk_config_path=str(tmp_runtime / "risk_config.json"),
        status_path=str(tmp_runtime / "data" / "runtime" / "position_guard_status.json"),
        log_path=str(tmp_runtime / "data" / "runtime" / "logs" / "position_guard.log"),
        dry_run=False,
    )


def _write_risk_config(
    path: str,
    max_single_loss_usd: float,
    *,
    max_total_open_risk_pct: float = 10.0,
) -> None:
    Path(path).write_text(
        json.dumps(
            {
                "risk": {
                    "max_single_loss_usd": max_single_loss_usd,
                    "max_total_open_risk_pct": max_total_open_risk_pct,
                }
            }
        ),
        encoding="utf-8",
    )


def _patch_manager(monkeypatch, positions: list[PositionSnapshot], *, equity: float = 10000.0) -> MagicMock:
    """Replace PositionManager with a context-manager mock; return the close-call mock."""
    close_mock = MagicMock(
        side_effect=lambda pos, *, execute, comment: PositionActionResult(
            pos.ticket,
            "close",
            executed=execute,
            accepted=True,
            message="ok",
            order_send_retcode=10009,
            symbol=pos.symbol,
        )
    )
    fake_manager = MagicMock()
    fake_manager.positions.return_value = positions
    fake_manager._close_position = close_mock
    fake_manager.__enter__ = MagicMock(return_value=fake_manager)
    fake_manager.__exit__ = MagicMock(return_value=None)
    # Audit-2 C-B: basket guard reads MT5 account equity via manager.mt5.
    fake_account_info = MagicMock(equity=equity)
    fake_mt5 = MagicMock()
    fake_mt5.account_info.return_value = fake_account_info
    fake_manager.mt5 = fake_mt5

    def _factory(*args, **kwargs):
        return fake_manager

    monkeypatch.setattr(guard_module, "PositionManager", _factory)
    return close_mock


# ---------- Audit-2 C-B: basket-aware guard ----------

def test_basket_guard_fires_on_distributed_bleed(base_config, monkeypatch) -> None:
    """4 legs at -$450 each = -$1800 basket. Equity 10k × 10% × 0.9 = -$900 threshold.
    Basket loss (-1800) <= threshold (-900) → close worst until basket above threshold.
    No single position trips per-position threshold (-1650), so this is exactly the
    case the old per-position-only guard missed."""
    _write_risk_config(base_config.risk_config_path, 1500.0, max_total_open_risk_pct=10.0)
    close_mock = _patch_manager(
        monkeypatch,
        [
            _snapshot(ticket=1, profit=-450.0),
            _snapshot(ticket=2, profit=-450.0),
            _snapshot(ticket=3, profit=-450.0),
            _snapshot(ticket=4, profit=-450.0),
        ],
        equity=10_000.0,
    )

    state = GuardState()
    logger = _Logger(Path(base_config.log_path))
    status_writer = _StatusWriter(Path(base_config.status_path))
    _tick(base_config, state, logger, status_writer, Path(base_config.risk_config_path))

    assert close_mock.call_count >= 2
    assert state.last_close_kind == "basket"
    assert state.last_basket_threshold_usd == pytest.approx(-900.0)


def test_basket_guard_skipped_when_basket_above_threshold(base_config, monkeypatch) -> None:
    """Basket -$500 vs threshold -$900: no basket close. No per-position breach either."""
    _write_risk_config(base_config.risk_config_path, 1500.0, max_total_open_risk_pct=10.0)
    close_mock = _patch_manager(
        monkeypatch,
        [
            _snapshot(ticket=1, profit=-250.0),
            _snapshot(ticket=2, profit=-250.0),
        ],
        equity=10_000.0,
    )

    state = GuardState()
    logger = _Logger(Path(base_config.log_path))
    status_writer = _StatusWriter(Path(base_config.status_path))
    _tick(base_config, state, logger, status_writer, Path(base_config.risk_config_path))

    assert close_mock.call_count == 0
    assert state.last_close_kind is None


def test_basket_guard_disabled_without_max_total_open_risk_pct(base_config, monkeypatch) -> None:
    """If max_total_open_risk_pct=0, basket guard is off — only per-position fires."""
    _write_risk_config(base_config.risk_config_path, 1500.0, max_total_open_risk_pct=0.0)
    close_mock = _patch_manager(
        monkeypatch,
        [_snapshot(ticket=1, profit=-450.0), _snapshot(ticket=2, profit=-450.0)],
    )

    state = GuardState()
    logger = _Logger(Path(base_config.log_path))
    status_writer = _StatusWriter(Path(base_config.status_path))
    _tick(base_config, state, logger, status_writer, Path(base_config.risk_config_path))

    # No basket close (disabled), no per-position close (none below -$1650)
    assert close_mock.call_count == 0
    assert state.last_basket_threshold_usd == 0.0


def test_load_max_single_loss_reads_field(tmp_path: Path) -> None:
    p = tmp_path / "risk.json"
    p.write_text(json.dumps({"risk": {"max_single_loss_usd": 1500.0}}), encoding="utf-8")
    assert _load_max_single_loss(p) == 1500.0


def test_load_max_single_loss_missing_returns_zero(tmp_path: Path) -> None:
    p = tmp_path / "nope.json"
    assert _load_max_single_loss(p) == 0.0


def test_load_max_single_loss_corrupt_returns_zero(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("not json{", encoding="utf-8")
    assert _load_max_single_loss(p) == 0.0


def test_tick_disabled_when_cap_is_zero(base_config: GuardConfig, monkeypatch) -> None:
    _write_risk_config(base_config.risk_config_path, 0.0, max_total_open_risk_pct=0.0)
    close_mock = _patch_manager(monkeypatch, [_snapshot(ticket=1, profit=-9999.0)])

    state = GuardState()
    logger = _Logger(Path(base_config.log_path))
    status_writer = _StatusWriter(Path(base_config.status_path))
    _tick(base_config, state, logger, status_writer, Path(base_config.risk_config_path))

    assert close_mock.call_count == 0
    assert state.last_max_single_loss_usd == 0.0
    assert state.last_threshold_usd == 0.0
    assert state.closes_total == 0


def test_tick_no_violators_does_not_close(base_config: GuardConfig, monkeypatch) -> None:
    # Disable basket guard (max_total_open_risk_pct=0) to keep this test as a
    # per-position-only assertion. Audit-2 C-B added basket logic which would
    # otherwise catch the -$1690 distributed loss.
    _write_risk_config(base_config.risk_config_path, 1500.0, max_total_open_risk_pct=0.0)
    # threshold = -1650; positions all above (small/no loss)
    close_mock = _patch_manager(
        monkeypatch,
        [
            _snapshot(ticket=10, profit=-100.0),
            _snapshot(ticket=11, profit=-1640.99),  # just above threshold
            _snapshot(ticket=12, profit=50.0),
        ],
    )

    state = GuardState()
    logger = _Logger(Path(base_config.log_path))
    status_writer = _StatusWriter(Path(base_config.status_path))
    _tick(base_config, state, logger, status_writer, Path(base_config.risk_config_path))

    assert close_mock.call_count == 0
    assert state.last_positions_count == 3
    assert state.last_threshold_usd == pytest.approx(-1650.0)


def test_tick_closes_single_violator(base_config: GuardConfig, monkeypatch) -> None:
    _write_risk_config(base_config.risk_config_path, 1500.0)
    close_mock = _patch_manager(
        monkeypatch,
        [
            _snapshot(ticket=20, profit=-200.0),
            _snapshot(ticket=21, profit=-2500.0),  # violator (below -1650)
            _snapshot(ticket=22, profit=50.0),
        ],
    )

    state = GuardState()
    logger = _Logger(Path(base_config.log_path))
    status_writer = _StatusWriter(Path(base_config.status_path))
    _tick(base_config, state, logger, status_writer, Path(base_config.risk_config_path))

    assert close_mock.call_count == 1
    closed_pos = close_mock.call_args.args[0]
    assert closed_pos.ticket == 21
    assert state.closes_total == 1
    assert state.closes_today == 1
    assert state.last_close is not None
    assert state.last_close["ticket"] == 21


def test_tick_closes_multiple_violators_worst_first(base_config: GuardConfig, monkeypatch) -> None:
    _write_risk_config(base_config.risk_config_path, 1500.0)
    close_mock = _patch_manager(
        monkeypatch,
        [
            _snapshot(ticket=30, profit=-1700.0),  # violator
            _snapshot(ticket=31, profit=-3000.0),  # worst violator
            _snapshot(ticket=32, profit=-1660.0),  # violator (just below)
        ],
    )

    state = GuardState()
    logger = _Logger(Path(base_config.log_path))
    status_writer = _StatusWriter(Path(base_config.status_path))
    _tick(base_config, state, logger, status_writer, Path(base_config.risk_config_path))

    assert close_mock.call_count == 3
    closed_tickets_in_order = [call.args[0].ticket for call in close_mock.call_args_list]
    # Worst (most-negative profit) first
    assert closed_tickets_in_order == [31, 30, 32]


def test_tick_dry_run_does_not_send_execute(base_config: GuardConfig, monkeypatch) -> None:
    _write_risk_config(base_config.risk_config_path, 1500.0)
    base_config.dry_run = True
    close_mock = _patch_manager(
        monkeypatch,
        [_snapshot(ticket=40, profit=-5000.0)],
    )

    state = GuardState()
    logger = _Logger(Path(base_config.log_path))
    status_writer = _StatusWriter(Path(base_config.status_path))
    _tick(base_config, state, logger, status_writer, Path(base_config.risk_config_path))

    assert close_mock.call_count == 1
    # execute=False kwarg means PositionManager will report it as dry-run
    assert close_mock.call_args.kwargs.get("execute") is False


def test_tick_writes_status_heartbeat(base_config: GuardConfig, monkeypatch) -> None:
    _write_risk_config(base_config.risk_config_path, 1500.0)
    _patch_manager(monkeypatch, [_snapshot(ticket=50, profit=-100.0)])

    state = GuardState()
    logger = _Logger(Path(base_config.log_path))
    status_writer = _StatusWriter(Path(base_config.status_path))
    _tick(base_config, state, logger, status_writer, Path(base_config.risk_config_path))

    assert Path(base_config.status_path).exists()
    payload = json.loads(Path(base_config.status_path).read_text(encoding="utf-8"))
    assert payload["running"] is True
    assert "updated_at" in payload
    assert payload["state"]["last_positions_count"] == 1
