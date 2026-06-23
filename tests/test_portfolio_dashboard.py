"""Live portfolio dashboard — rendering + state parsing (no DB/MT5)."""
from __future__ import annotations

import json

from xauusd_system.research import portfolio_dashboard as pd

SAMPLE = {
    "balance": 49500.0, "equity": 49490.0, "peak": 49500.0, "dd_pct": 0.0,
    "day_pnl": -1.2, "day_pnl_pct": -0.0024, "halted": False,
    "open_risk": 491.0, "open_risk_pct": 0.99,
    "positions": [{"symbol": "JP225", "tf": "D1", "direction": "BUY", "lot": 3.5,
                   "entry": 69142.0, "stop": 64678.0, "risk": 98.0, "floating": -0.2}],
    "waiting": [{"symbol": "GOLD", "brick": "h2_swing", "direction": "BUY", "dist_pct": 0.16,
                 "dist_atr": 0.20, "adx": 43.0, "adx_min": 25.0, "adx_ok": True}],
    "ready": [], "closed": [], "updated_at": "2026-06-15T10:00:00+00:00", "mt5_ok": True,
}


def test_render_html_self_contained() -> None:
    html = pd.render_html(SAMPLE)
    assert "<table" in html and "JP225" in html and "GOLD" in html
    assert "https://" not in html and "src=" not in html  # no external assets


def test_render_html_shows_halted() -> None:
    html = pd.render_html({**SAMPLE, "halted": True})
    assert "ОСТАНОВЛЕНА" in html


def test_settings_form_renders() -> None:
    from xauusd_system.research.portfolio_config import PortfolioConfig
    h = pd._settings_html(PortfolioConfig(prop_mode=True), saved=True)
    assert "<form" in h and 'name="per_trade_pct"' in h and 'name="prop_mode"' in h
    assert 'name="base_capital"' in h and 'name="symbols"' in h
    assert "Сохранено" in h          # saved banner shown
    assert "https://" not in h        # self-contained, no external assets


def test_build_live_dashboard_parses_state(tmp_path, monkeypatch) -> None:
    state = {"balance": 49500.0, "peak": 50000.0, "positions": {
        "JP225": {"daily_swing": {"direction": "BUY", "entry_price": 69142.0, "stop_loss": 64678.0,
                                  "lot": 3.5, "risk": 98.0, "ticket": 1}},
        "NATGAS": {"h4_swing": {"direction": "SELL", "entry_price": 2.96, "stop_loss": 3.19,
                                "lot": 0.44, "risk": 97.0, "ticket": 2}}}, "closed": []}
    status = {"balance": 49500.0, "day_pnl": -1.2, "halted": False, "updated_at": "2026-06-15T10:00:00+00:00"}
    sp = tmp_path / "state.json"
    st = tmp_path / "status.json"
    sp.write_text(json.dumps(state))
    st.write_text(json.dumps(status))
    monkeypatch.setattr(pd, "STATE_PATH", str(sp))
    monkeypatch.setattr(pd, "STATUS_PATH", str(st))
    monkeypatch.setattr(pd, "proximity_report", lambda *a, **k: [])  # no DB
    monkeypatch.setattr(pd, "_mt5_snapshot", lambda: {})  # no MT5
    d = pd.build_live_dashboard()
    assert len(d["positions"]) == 2
    assert abs(d["open_risk"] - 195.0) < 1e-6
    assert d["dd_pct"] > 0  # peak 50k vs balance 49.5k
