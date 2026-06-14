"""User-friendly dashboard for the multi-instrument trend portfolio.

Renders a single self-contained HTML page (no external deps) summarising the
current system: equity, drawdown vs the prop limits, per-instrument and
per-timeframe contribution, monthly bars, and the live config. Generate with:

    python -m xauusd_system.research.portfolio_dashboard
    # -> data/runtime/portfolio_dashboard.html  (open in a browser)
"""
from __future__ import annotations

from pathlib import Path

from xauusd_system.research.portfolio import (
    DEFAULT_RISK_PCT,
    DEFAULT_SYMBOLS,
    PortfolioResult,
    run_portfolio,
)

DAILY_LIMIT_PCT = 5.0
TOTAL_LIMIT_PCT = 10.0


def build_portfolio_dashboard(*, risk_pct: float = DEFAULT_RISK_PCT, balance: float = 50_000.0,
                              result: PortfolioResult | None = None) -> dict:
    res = result if result is not None else run_portfolio(risk_pct=risk_pct, balance=balance)
    months = sorted(res.monthly)
    recent = months[-6:]
    return {
        "config": {
            "instruments": DEFAULT_SYMBOLS,
            "timeframes": ["D1", "H4", "H2", "H1"],
            "risk_pct": risk_pct * 100,
            "balance": balance,
            "daily_limit": DAILY_LIMIT_PCT,
            "total_limit": TOTAL_LIMIT_PCT,
        },
        "summary": {
            "net_profit": res.net_profit,
            "final_balance": res.final_balance,
            "return_pct": (res.final_balance / balance - 1) * 100 if balance else 0,
            "max_drawdown_pct": res.max_drawdown_pct,
            "max_daily_loss_pct": res.max_daily_loss_pct,
            "within_limits": res.max_drawdown_pct <= TOTAL_LIMIT_PCT and res.max_daily_loss_pct <= DAILY_LIMIT_PCT,
        },
        "per_symbol": {k: round(v["pnl"], 0) for k, v in sorted(res.per_symbol.items(), key=lambda kv: -kv[1]["pnl"])},
        "per_timeframe": dict(sorted(res.per_timeframe.items())),
        "monthly_recent": {m: round(res.monthly[m], 0) for m in recent},
    }


def _bar(value: float, vmax: float, color: str) -> str:
    w = int(min(100, abs(value) / vmax * 100)) if vmax else 0
    return f'<div style="background:{color};width:{w}%;height:14px;border-radius:3px"></div>'


def render_html(d: dict) -> str:
    s, c = d["summary"], d["config"]
    ok = s["within_limits"]
    badge = ("#16a34a", "✓ В пределах лимитов") if ok else ("#dc2626", "✗ Превышен лимит")
    dd_color = "#16a34a" if s["max_drawdown_pct"] <= c["total_limit"] else "#dc2626"
    day_color = "#16a34a" if s["max_daily_loss_pct"] <= c["daily_limit"] else "#dc2626"
    sym_max = max((abs(v) for v in d["per_symbol"].values()), default=1)
    tf_max = max((abs(v) for v in d["per_timeframe"].values()), default=1)
    mon_max = max((abs(v) for v in d["monthly_recent"].values()), default=1)

    def rows(data, vmax):
        out = ""
        for k, v in data.items():
            col = "#16a34a" if v >= 0 else "#dc2626"
            out += (f'<tr><td>{k}</td><td style="text-align:right;color:{col}">${v:+,.0f}</td>'
                    f'<td style="width:40%">{_bar(v, vmax, col)}</td></tr>')
        return out

    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Trend Portfolio — Dashboard</title><style>
*{{box-sizing:border-box;font-family:-apple-system,Segoe UI,Roboto,sans-serif}}
body{{margin:0;background:#0f172a;color:#e2e8f0;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:#94a3b8;font-size:13px;margin-bottom:20px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;margin-bottom:20px}}
.card{{background:#1e293b;border-radius:12px;padding:18px}}
.card .label{{color:#94a3b8;font-size:12px;text-transform:uppercase;letter-spacing:.5px}}
.card .val{{font-size:26px;font-weight:700;margin-top:6px}}
.panel{{background:#1e293b;border-radius:12px;padding:18px;margin-bottom:16px}}
.panel h2{{font-size:14px;margin:0 0 14px;color:#cbd5e1}}
table{{width:100%;border-collapse:collapse;font-size:13px}} td{{padding:6px 8px;border-bottom:1px solid #334155}}
.badge{{display:inline-block;padding:5px 12px;border-radius:20px;font-size:13px;font-weight:600;color:#fff}}
.chip{{display:inline-block;background:#334155;border-radius:6px;padding:3px 9px;margin:2px;font-size:12px}}
.green{{color:#16a34a}} .red{{color:#dc2626}}
nav{{display:flex;gap:8px;margin-bottom:18px}}
nav a{{padding:7px 14px;border-radius:8px;font-size:13px;text-decoration:none;color:#cbd5e1;background:#1e293b}}
nav a.active{{background:#0f766e;color:#fff;font-weight:600}}
</style></head><body>
<nav><a class="active" href="/ui/portfolio">📈 Портфель (текущая)</a><a href="/ui">🔧 Gold Agents (legacy)</a></nav>
<h1>📈 Trend Portfolio — текущая система</h1>
<div class="sub">{len(c['instruments'])} инструмента · D1/H4/H2/H1 (иерархия) · риск {c['risk_pct']:.2f}%/сделку · баланс ${c['balance']:,.0f}</div>

<div class="grid">
  <div class="card"><div class="label">Прибыль (3.5г)</div><div class="val green">${s['net_profit']:+,.0f}</div></div>
  <div class="card"><div class="label">Баланс</div><div class="val">${s['final_balance']:,.0f}</div><div style="color:#94a3b8;font-size:13px">+{s['return_pct']:.0f}%</div></div>
  <div class="card"><div class="label">Макс просадка</div><div class="val" style="color:{dd_color}">{s['max_drawdown_pct']:.1f}%</div><div style="color:#94a3b8;font-size:12px">лимит {c['total_limit']:.0f}%</div></div>
  <div class="card"><div class="label">Макс дневной убыток</div><div class="val" style="color:{day_color}">{s['max_daily_loss_pct']:.1f}%</div><div style="color:#94a3b8;font-size:12px">лимит {c['daily_limit']:.0f}%</div></div>
</div>
<div style="margin-bottom:20px"><span class="badge" style="background:{badge[0]}">{badge[1]}</span></div>

<div class="panel"><h2>По инструментам</h2><table>{rows(d['per_symbol'], sym_max)}</table></div>
<div class="panel"><h2>По таймфреймам (D1 главный → H1 подтверждает)</h2><table>{rows(d['per_timeframe'], tf_max)}</table></div>
<div class="panel"><h2>Последние 6 месяцев</h2><table>{rows(d['monthly_recent'], mon_max)}</table></div>

<div class="panel"><h2>Конфигурация</h2>
  <div>Инструменты: {''.join(f'<span class="chip">{x}</span>' for x in c['instruments'])}</div>
  <div style="margin-top:10px">Таймфреймы: {''.join(f'<span class="chip">{x}</span>' for x in c['timeframes'])}</div>
  <div style="margin-top:10px;color:#94a3b8;font-size:13px">Risk control: дневной стоп {c['daily_limit']:.0f}% · общий стоп {c['total_limit']:.0f}% · иерархия H1-confirm</div>
</div>
</body></html>"""


def generate(path: str | Path = "data/runtime/portfolio_dashboard.html", **kwargs) -> Path:
    d = build_portfolio_dashboard(**kwargs)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(d), encoding="utf-8")
    return out


if __name__ == "__main__":  # pragma: no cover
    p = generate()
    print(f"dashboard -> {p}")
