"""Multi-instrument portfolio — sizing + combination (no DB needed)."""
from __future__ import annotations

from datetime import datetime, timezone

from xauusd_system.research.portfolio import PortfolioTrade, instrument_trades, simulate_portfolio


def _t(sym, mo, r):
    return PortfolioTrade(symbol=sym, direction="BUY", exit_time=datetime(2026, mo, 15, tzinfo=timezone.utc), r_multiple=r)


def test_simulate_r_multiple_sizing() -> None:
    # one +2R trade at 1% risk on $50k -> +$1000 (2 * 1% * 50k).
    res = simulate_portfolio([_t("GOLD", 1, 2.0)], risk_pct=0.01, balance=50_000.0)
    assert abs(res.net_profit - 1000.0) < 1e-6
    assert res.per_symbol["GOLD"]["trades"] == 1


def test_simulate_combines_symbols_and_drawdown() -> None:
    trades = [_t("GOLD", 1, 3.0), _t("BTCUSD", 2, -1.0), _t("SP500", 3, 1.0)]
    res = simulate_portfolio(trades, risk_pct=0.005, balance=50_000.0)
    assert set(res.per_symbol) == {"GOLD", "BTCUSD", "SP500"}
    assert res.max_drawdown_pct > 0  # the -1R trade creates a drawdown
    assert res.net_profit > 0


def test_instrument_trades_empty_on_short_history() -> None:
    assert instrument_trades("GOLD", candles_provider=lambda *a, **k: []) == []
