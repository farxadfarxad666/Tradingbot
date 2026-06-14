"""Portfolio dashboard — build + render (no DB needed)."""
from __future__ import annotations
from xauusd_system.research.portfolio import PortfolioResult
from xauusd_system.research.portfolio_dashboard import build_portfolio_dashboard, render_html


def _res():
    r = PortfolioResult(net_profit=69272.0, max_drawdown_pct=7.7, final_balance=119272.0,
                        monthly={"2026-01": 5000.0, "2026-06": 8900.0}, per_symbol={"GOLD": {"pnl": 6300.0, "trades": 50}})
    r.per_timeframe = {"D1": 8479.0, "H4": 16353.0, "H2": 22174.0, "H1": 22266.0}
    r.max_daily_loss_pct = 1.1
    return r


def test_build_dashboard_summary() -> None:
    d = build_portfolio_dashboard(result=_res())
    assert d["summary"]["within_limits"] is True  # DD 7.7 < 10, daily 1.1 < 5
    assert d["summary"]["net_profit"] == 69272.0
    assert "D1" in d["per_timeframe"]


def test_build_dashboard_flags_limit_breach() -> None:
    r = _res(); r.max_drawdown_pct = 12.0
    d = build_portfolio_dashboard(result=r)
    assert d["summary"]["within_limits"] is False


def test_render_html_is_self_contained() -> None:
    html = render_html(build_portfolio_dashboard(result=_res()))
    assert html.startswith("<!doctype html>") and "Trend Portfolio" in html
    assert "http://" not in html and "https://" not in html  # no external deps
