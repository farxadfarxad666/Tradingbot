"""Monthly P&L + drawdown report for the live logic (served at /backtest).

Runs the portfolio backtest with REAL swap at the live per-trade size (0.2% of a
fixed $50k base, non-compounded) and renders a self-contained HTML page: monthly
profit bars + the running drawdown. Represents the "open as many as it wants at
0.2%" config (the per-symbol cap rarely binds, so the uncapped backtest is a fair
proxy). Swap is the only modeled financing cost; slippage/commission are not, so
treat the numbers as an optimistic-ish estimate.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

PER_TRADE = 0.002   # 0.2% of base per trade (matches live)
BASE = 50_000.0


def build_report() -> dict:
    from xauusd_system.research.portfolio import DEFAULT_SYMBOLS, instrument_trades
    from xauusd_system.research.portfolio_costs import load_swap_table

    tbl = load_swap_table()
    trades = []
    for s in DEFAULT_SYMBOLS:
        trades += instrument_trades(s, swap_table=tbl)
    trades = [t for t in trades if t.exit_time]
    trades.sort(key=lambda t: t.exit_time)

    r_per_dollar = PER_TRADE * BASE  # $ per 1R, fixed base (non-compounded)
    equity = BASE
    peak = BASE
    max_dd = 0.0
    monthly_pnl: dict[str, float] = defaultdict(float)
    monthly_dd: dict[str, float] = {}
    for t in trades:
        equity += t.r_multiple * r_per_dollar
        peak = max(peak, equity)
        dd = (peak - equity) / peak * 100.0
        max_dd = max(max_dd, dd)
        m = f"{t.exit_time.year}-{t.exit_time.month:02d}"
        monthly_pnl[m] += t.r_multiple * r_per_dollar
        monthly_dd[m] = dd  # dd at month's last trade
    months = sorted(monthly_pnl)
    net = equity - BASE
    yrs = len(months) / 12 if months else 1
    per_symbol = defaultdict(float)
    for t in trades:
        per_symbol[t.symbol] += t.r_multiple * r_per_dollar
    return {
        "months": months,
        "monthly_pnl": {m: round(monthly_pnl[m]) for m in months},
        "monthly_dd": {m: round(monthly_dd[m], 1) for m in months},
        "net": round(net), "return_pct": round(net / BASE * 100, 1),
        "cagr": round(((equity / BASE) ** (1 / yrs) - 1) * 100, 1) if yrs else 0,
        "max_dd": round(max_dd, 1),
        "win_months": sum(1 for m in months if monthly_pnl[m] > 0), "n_months": len(months),
        "trades": len(trades), "base": BASE,
        "per_symbol": {k: round(v) for k, v in sorted(per_symbol.items(), key=lambda kv: -kv[1])},
    }


def render_html(d: dict) -> str:
    pmax = max((abs(v) for v in d["monthly_pnl"].values()), default=1)
    ddmax = max((d["monthly_dd"].values()), default=1) or 1
    rows = ""
    for m in d["months"]:
        p = d["monthly_pnl"][m]
        dd = d["monthly_dd"][m]
        col = "#16a34a" if p >= 0 else "#dc2626"
        pw = int(min(100, abs(p) / pmax * 100))
        ddw = int(min(100, dd / ddmax * 100))
        rows += (f'<tr><td>{m}</td>'
                 f'<td style="text-align:right;color:{col};white-space:nowrap">${p:+,}</td>'
                 f'<td style="width:42%"><div style="background:{col};width:{pw}%;height:13px;border-radius:3px"></div></td>'
                 f'<td style="text-align:right;color:#f59e0b">−{dd}%</td>'
                 f'<td style="width:20%"><div style="background:#f59e0b;width:{ddw}%;height:13px;border-radius:3px"></div></td></tr>')
    syms = "".join(f'<tr><td>{k}</td><td style="text-align:right;color:{"#16a34a" if v>=0 else "#dc2626"}">${v:+,}</td></tr>'
                   for k, v in d["per_symbol"].items())
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="120">
<title>Backtest — месяцы и просадка</title><style>
*{{box-sizing:border-box;font-family:-apple-system,Segoe UI,Roboto,sans-serif}}
body{{margin:0;background:#0f172a;color:#e2e8f0;padding:22px;max-width:920px;margin:auto}}
h1{{font-size:19px;margin:0 0 2px}} .sub{{color:#94a3b8;font-size:12px;margin-bottom:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-bottom:16px}}
.card{{background:#1e293b;border-radius:12px;padding:14px}}
.card .label{{color:#94a3b8;font-size:11px;text-transform:uppercase}} .card .val{{font-size:22px;font-weight:700;margin-top:4px}}
.panel{{background:#1e293b;border-radius:12px;padding:16px;margin-bottom:14px}}
.panel h2{{font-size:13px;margin:0 0 12px;color:#cbd5e1;text-transform:uppercase}}
table{{width:100%;border-collapse:collapse;font-size:13px}} td,th{{padding:5px 8px;border-bottom:1px solid #334155;text-align:left}}
th{{color:#94a3b8;font-size:11px;text-transform:uppercase}} a{{color:#38bdf8}}
nav{{display:flex;gap:8px;margin-bottom:14px}}
nav a{{padding:7px 14px;border-radius:8px;font-size:13px;text-decoration:none;color:#cbd5e1;background:#1e293b}}
nav a.active{{background:#0f766e;color:#fff;font-weight:600}}
</style></head><body>
<nav><a href="/">📈 Живая система</a><a class="active" href="/backtest">📊 Бэктест по месяцам</a></nav>
<h1>📊 Бэктест по месяцам + просадка</h1>
<div class="sub">логика: 6 инструментов · 0.2%/сделку · без лимита количества (макс 3/инстр) · со swap · база ${d['base']:,.0f} (без компаунда) · автообновление 120с</div>
<div class="grid">
  <div class="card"><div class="label">Прибыль</div><div class="val" style="color:#16a34a">${d['net']:+,}</div><div style="color:#94a3b8;font-size:12px">+{d['return_pct']}% / ~{d['cagr']}%/год</div></div>
  <div class="card"><div class="label">Макс просадка</div><div class="val" style="color:#f59e0b">−{d['max_dd']}%</div><div style="color:#94a3b8;font-size:12px">лимит kill-switch 10%</div></div>
  <div class="card"><div class="label">Плюсовых месяцев</div><div class="val">{d['win_months']}/{d['n_months']}</div><div style="color:#94a3b8;font-size:12px">{round(100*d['win_months']/d['n_months']) if d['n_months'] else 0}%</div></div>
  <div class="card"><div class="label">Сделок</div><div class="val">{d['trades']:,}</div></div>
</div>
<div class="panel"><h2>По месяцам: прибыль (зелёный/красный) + просадка (жёлтый)</h2>
<table><tr><th>Месяц</th><th style="text-align:right">P&L</th><th>прибыль</th><th style="text-align:right">DD</th><th>просадка</th></tr>
{rows}</table></div>
<div class="panel"><h2>По инструментам</h2><table>{syms}</table></div>
</body></html>"""


def generate(path: str | Path = "data/runtime/portfolio_backtest_report.html") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(build_report()), encoding="utf-8")
    return out


if __name__ == "__main__":  # pragma: no cover
    print(f"backtest report -> {generate()}")
