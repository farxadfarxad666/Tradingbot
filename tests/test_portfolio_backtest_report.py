"""Backtest report — runs the full build_report()+render_html() path against the"""
from __future__ import annotations

from datetime import datetime, timezone

from xauusd_system.research import portfolio as P
from xauusd_system.research import portfolio_backtest_report as R
from xauusd_system.research.portfolio import PortfolioTrade
from xauusd_system.research.portfolio_config import PortfolioConfig


def _fake_trades(*_a, **_k):
    t0 = datetime(2024, 2, 1, tzinfo=timezone.utc)
    t1 = datetime(2024, 3, 1, tzinfo=timezone.utc)
    return [
        PortfolioTrade(symbol="GOLD", direction="BUY", exit_time=t1, r_multiple=1.5,
                       timeframe="D1", entry_time=t0),
        PortfolioTrade(symbol="BTCUSD", direction="BUY", exit_time=t1, r_multiple=-1.0,
                       timeframe="H4", entry_time=t0),
    ]


def test_build_report_and_render_run_end_to_end(monkeypatch):
    monkeypatch.setattr(P, "instrument_trades", _fake_trades)
    monkeypatch.setattr("xauusd_system.research.portfolio_costs.load_swap_table", lambda: {})
    monkeypatch.setattr("xauusd_system.research.portfolio_config.load_config",
                        lambda *a, **k: PortfolioConfig(per_trade_risk_pct=0.012, base_capital=100_000.0))
    d = R.build_report()
    assert isinstance(d, dict)
    assert d["per_trade_pct"] == 1.2
    assert d["base"] == 100_000.0
    assert d["n_symbols"] >= 1
    html = R.render_html(d)
    assert "<table" in html and "1.2%" in html
