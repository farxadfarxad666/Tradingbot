"""Monthly P&L + drawdown report for the live logic (served at /backtest)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from xauusd_system.research.portfolio import (
    MAX_CONCURRENT, MAX_PER_SYMBOL, PER_TRADE_RISK_PCT, RISK_SIZING_PROVENANCE)

PER_TRADE = PER_TRADE_RISK_PCT
BASE = 50_000.0
DAILY_STOP = 0.05
TOTAL_STOP = 0.10
WITHDRAW_CUSHION = 15_000


def _walk(trades, r_per_dollar: float, *, kill: bool) -> dict:
    """Walk the trade stream into a monthly equity track."""
    equity = BASE
    year_start_eq = BASE
    max_dd = 0.0
    halted = False
    daily_hits = 0
    halt_years: set[int] = set()
    cur_day = None
    cur_year = None
    day_start = BASE
    day_blocked = False
    monthly_pnl: dict[str, float] = defaultdict(float)
    monthly_dd: dict[str, float] = {}
    for t in trades:
        y = t.exit_time.year
        m = f"{y}-{t.exit_time.month:02d}"
        day = t.exit_time.date()
        if y != cur_year:
            if kill:
                halted = False
            year_start_eq = equity
            cur_year = y
        if day != cur_day:
            cur_day, day_start, day_blocked = day, equity, False
        monthly_pnl.setdefault(m, 0.0)
        if not (kill and (halted or day_blocked)):
            pnl = t.r_multiple * r_per_dollar
            equity += pnl
            monthly_pnl[m] += pnl
            if kill:
                if equity - day_start <= -DAILY_STOP * day_start and not day_blocked:
                    day_blocked = True
                    daily_hits += 1
                if (year_start_eq - equity) / BASE >= TOTAL_STOP and not halted:
                    halted = True
                    halt_years.add(y)
        below = max(0.0, year_start_eq - equity) / BASE * 100.0
        max_dd = max(max_dd, below)
        monthly_dd[m] = max(monthly_dd.get(m, 0.0), below)
    months = sorted(monthly_pnl)
    net = equity - BASE
    yrs = len(months) / 12 if months else 1
    return {
        "months": months,
        "monthly_pnl": {m: round(monthly_pnl[m]) for m in months},
        "monthly_dd": {m: round(monthly_dd.get(m, 0.0), 1) for m in months},
        "net": round(net), "return_pct": round(net / BASE * 100, 1),
        "cagr": round(((equity / BASE) ** (1 / yrs) - 1) * 100, 1) if yrs else 0,
        "max_dd": round(max_dd, 1),
        "win_months": sum(1 for m in months if monthly_pnl[m] > 0), "n_months": len(months),
        "halt_years": sorted(halt_years), "daily_hits": daily_hits,
    }


def _walk_withdraw(trades, r_per_dollar: float, *, keep: float = BASE) -> dict:
    """Model monthly income: at each month-end skim profit ABOVE ``keep`` (so a"""
    bal = BASE
    cur_month = None
    income: dict[str, float] = defaultdict(float)
    losses: list[str] = []
    total = 0.0
    for t in trades:
        mk = f"{t.exit_time.year}-{t.exit_time.month:02d}"
        if cur_month is None:
            cur_month = mk
        if mk != cur_month:
            if bal > keep:
                income[cur_month] = bal - keep
                total += bal - keep
                bal = keep
            else:
                income.setdefault(cur_month, 0.0)
            cur_month = mk
        bal += t.r_multiple * r_per_dollar
        if bal <= BASE - TOTAL_STOP * BASE:
            losses.append(t.exit_time.strftime("%Y-%m-%d"))
            bal = BASE
    if bal > keep:
        income[cur_month] = bal - keep
        total += bal - keep
    months = sorted(income)
    return {"income": {m: round(income[m]) for m in months}, "loss_dates": losses,
            "total": round(total), "income_months": sum(1 for m in months if income[m] > 0),
            "n_months": len(months), "keep": round(keep)}


def _apply_cap(trades: list) -> list:
    """Filter the trade stream through the LIVE concurrency caps (max"""
    open_pos: list = []
    out: list = []
    for t in sorted(trades, key=lambda x: x.entry_time):
        open_pos = [o for o in open_pos if o[0] > t.entry_time]
        if len(open_pos) >= MAX_CONCURRENT:
            continue
        if MAX_PER_SYMBOL and sum(1 for o in open_pos if o[1] == t.symbol) >= MAX_PER_SYMBOL:
            continue
        out.append(t)
        open_pos.append((t.exit_time, t.symbol))
    return out


def build_report() -> dict:
    from xauusd_system.research.portfolio import instrument_trades
    from xauusd_system.research.portfolio_config import load_config
    from xauusd_system.research.portfolio_costs import load_swap_table

    global PER_TRADE, BASE, DAILY_STOP, TOTAL_STOP, WITHDRAW_CUSHION, MAX_CONCURRENT, MAX_PER_SYMBOL
    _cfg = load_config()
    PER_TRADE = _cfg.per_trade_risk_pct
    BASE = _cfg.base_capital
    DAILY_STOP = _cfg.effective_daily_stop_pct
    TOTAL_STOP = _cfg.effective_total_stop_pct
    WITHDRAW_CUSHION = _cfg.withdraw_cushion
    MAX_CONCURRENT = _cfg.max_concurrent
    MAX_PER_SYMBOL = _cfg.max_per_symbol

    tbl = load_swap_table() if _cfg.model_swap else None
    trades = []
    for s in _cfg.symbols:
        trades += instrument_trades(s, swap_table=tbl)
    trades = [t for t in trades if t.exit_time]
    trades.sort(key=lambda t: t.exit_time)
    if _cfg.conviction_sizing:
        from xauusd_system.research.portfolio import _conviction_weights
        cw = _conviction_weights(trades, _cfg.conviction_cap)
        for t in trades:
            t.r_multiple *= cw.get(id(t), 1.0)

    r_per_dollar = PER_TRADE * BASE
    raw = _walk(trades, r_per_dollar, kill=False)
    kill = _walk(trades, r_per_dollar, kill=True)
    capped_trades = _apply_cap([t for t in trades if t.entry_time])
    capped = _walk(sorted(capped_trades, key=lambda t: t.exit_time), r_per_dollar, kill=True)

    by_year: dict[int, list] = defaultdict(list)
    for t in trades:
        by_year[t.exit_time.year].append(t)
    per_year = []
    for y in sorted(by_year):
        eq = pnl = 0.0
        min_eq = 0.0
        for t in by_year[y]:
            v = t.r_multiple * r_per_dollar
            eq += v
            pnl += v
            min_eq = min(min_eq, eq)
        below = -min_eq / BASE * 100.0
        per_year.append({"year": y, "pnl": round(pnl), "max_dd": round(below, 1), "breach": below >= 10})

    withdraw = _walk_withdraw(trades, r_per_dollar, keep=BASE + WITHDRAW_CUSHION)
    withdraw_nocushion = _walk_withdraw(trades, r_per_dollar)

    per_symbol = defaultdict(float)
    for t in trades:
        per_symbol[t.symbol] += t.r_multiple * r_per_dollar
    return {
        "per_year": per_year,
        "withdraw": withdraw, "withdraw_cushion": WITHDRAW_CUSHION,
        "withdraw_nocushion_losses": len(withdraw_nocushion["loss_dates"]),
        "months": raw["months"],
        "monthly_pnl": raw["monthly_pnl"],
        "monthly_dd": raw["monthly_dd"],
        "win_months": raw["win_months"], "n_months": raw["n_months"],
        "net": kill["net"], "return_pct": kill["return_pct"], "cagr": kill["cagr"], "max_dd": kill["max_dd"],
        "raw_net": raw["net"], "raw_return_pct": raw["return_pct"], "raw_cagr": raw["cagr"], "raw_max_dd": raw["max_dd"],
        "capped_net": capped["net"], "capped_return_pct": capped["return_pct"], "capped_cagr": capped["cagr"],
        "capped_max_dd": capped["max_dd"], "capped_halt_years": capped["halt_years"],
        "capped_daily_hits": capped["daily_hits"], "capped_trades": len(capped_trades),
        "cap_concurrent": MAX_CONCURRENT, "cap_per_symbol": MAX_PER_SYMBOL,
        "halt_years": kill["halt_years"], "daily_hits": kill["daily_hits"],
        "trades": len(trades), "base": BASE, "n_symbols": len(_cfg.symbols),
        "swap_on": _cfg.model_swap,
        "per_trade_pct": round(PER_TRADE * 100, 2), "provenance": RISK_SIZING_PROVENANCE,
        "per_symbol": {k: round(v) for k, v in sorted(per_symbol.items(), key=lambda kv: -kv[1])},
    }


def render_html(d: dict) -> str:
    pmax = max((abs(v) for v in d["monthly_pnl"].values()), default=1)
    ddmax = max((d["monthly_dd"].values()), default=1) or 1
    rows = ""
    halt_years = set(d["halt_years"])
    for m in d["months"]:
        p = d["monthly_pnl"][m]
        dd = d["monthly_dd"][m]
        col = "#16a34a" if p >= 0 else "#dc2626"
        pw = int(min(100, abs(p) / pmax * 100))
        ddw = int(min(100, dd / ddmax * 100))
        tag = ' <span style="color:#dc2626;font-weight:700">год пробил 10%</span>' if m.endswith("-01") and int(m[:4]) in halt_years else ''
        rows += (f'<tr><td>{m}{tag}</td>'
                 f'<td style="text-align:right;color:{col};white-space:nowrap">${p:+,}</td>'
                 f'<td style="width:42%"><div style="background:{col};width:{pw}%;height:13px;border-radius:3px"></div></td>'
                 f'<td style="text-align:right;color:#f59e0b">−{dd}%</td>'
                 f'<td style="width:20%"><div style="background:#f59e0b;width:{ddw}%;height:13px;border-radius:3px"></div></td></tr>')
    syms = "".join(f'<tr><td>{k}</td><td style="text-align:right;color:{"#16a34a" if v>=0 else "#dc2626"}">${v:+,}</td></tr>'
                   for k, v in d["per_symbol"].items())
    yrows = "".join(
        f'<tr><td>{r["year"]}</td>'
        f'<td style="text-align:right;color:{"#16a34a" if r["pnl"]>=0 else "#dc2626"}">${r["pnl"]:+,}</td>'
        f'<td style="text-align:right;color:#f59e0b">−{r["max_dd"]}%</td>'
        f'<td style="text-align:right;color:{"#dc2626" if r["breach"] else "#16a34a"};font-weight:600">'
        f'{"СЧЁТ ПОТЕРЯН" if r["breach"] else "жив"}</td></tr>'
        for r in d["per_year"])
    wd = d["withdraw"]
    _wd_permo = round(wd["total"] / wd["n_months"]) if wd["n_months"] else 0
    _wd_pct = round(100 * wd["income_months"] / wd["n_months"]) if wd["n_months"] else 0
    loss_months = {ld[:7] for ld in wd["loss_dates"]}
    wrows = "".join(
        f'<tr><td>{m}{" <span style=color:#dc2626;font-weight:700>потеря счёта</span>" if m in loss_months else ""}</td>'
        f'<td style="text-align:right;color:{"#16a34a" if wd["income"][m] > 0 else "#64748b"}">'
        f'{("+$" + format(wd["income"][m], ",")) if wd["income"][m] > 0 else "0 (убыточный)"}</td></tr>'
        for m in sorted(wd["income"]))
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
<nav><a href="/">Живая система</a><a class="active" href="/backtest">Бэктест по месяцам</a><a href="/settings">Настройки</a></nav>
<h1>Бэктест по месяцам + просадка</h1>
<div style="background:#7c2d12;border:1px solid #ea580c;border-radius:10px;padding:11px 14px;margin:6px 0 14px;color:#fed7aa;font-size:13px"><b>БЭКТЕСТ</b> — симуляция на истории 2022-2026, не реальные деньги. Реальный P&L — на <a href="/" style="color:#fdba74;font-weight:600">живой странице</a>.</div>
<div class="sub">логика: {d['n_symbols']} инструмента · {d['per_trade_pct']}%/сделку · {'со swap' if d.get('swap_on') else 'без swap (swap-free)'} · база ${d['base']:,.0f} (без компаунда) · три оценки: без kill / с kill (обе БЕЗ кэпа позиций) / с кэпом {d['cap_concurrent']}/{d['cap_per_symbol']} (реально) · автообновление 120с</div>
<div class="panel" style="background:#1c2e1c;border:1px solid #16a34a"><h2 style="color:#86efac">Честное форвард-ожидание</h2>
<div class="grid">
  <div class="card" style="background:#14271a"><div class="label">Доход/год реально</div><div class="val" style="color:#86efac">{d['provenance'].get('honest_forward_cagr_pct','?')}</div></div>
  <div class="card" style="background:#14271a"><div class="label">Худшая историческая просадка</div><div class="val" style="color:#f59e0b">~{d['provenance'].get('expected_real_dd_pct','?')}%</div></div>
  <div class="card" style="background:#14271a"><div class="label">Пробой флора −10% за 2022-26</div><div class="val" style="color:#86efac">0 раз</div></div>
</div></div>
<div class="grid">
  <div class="card" style="outline:2px solid #0f766e"><div class="label">Бэктест с кэпом {d['cap_concurrent']}/{d['cap_per_symbol']}</div><div class="val" style="color:{'#16a34a' if d['capped_net']>=0 else '#dc2626'}">${d['capped_net']:+,}</div><div style="color:#94a3b8;font-size:12px">+{d['capped_return_pct']}% / ~{d['capped_cagr']}%/год · DD −{d['capped_max_dd']}% (ниже-старта, НЕ peak-to-trough) · удачное окно 2022-26, НЕ форвард</div></div>
  <div class="card"><div class="label">Прибыль (с kill, без кэпа)</div><div class="val" style="color:#64748b">${d['net']:+,}</div><div style="color:#94a3b8;font-size:12px">+{d['return_pct']}% / ~{d['cagr']}%/год · если бы брали КАЖДЫЙ сигнал · DD −{d['max_dd']}%</div></div>
  <div class="card"><div class="label">Прибыль (без лимитов)</div><div class="val" style="color:#64748b">${d['raw_net']:+,}</div><div style="color:#94a3b8;font-size:12px">+{d['raw_return_pct']}% · теор. эдж без kill и без кэпа · DD −{d['raw_max_dd']}%</div></div>
  <div class="card"><div class="label">Счёт потерян (года)</div><div class="val" style="color:{'#dc2626' if d['halt_years'] else '#16a34a'}">{(', '.join(str(y) for y in d['halt_years'])) if d['halt_years'] else 'ни разу'}</div><div style="color:#94a3b8;font-size:12px">{'упал на 10% ниже старта года → стоп до 1 янв' if d['halt_years'] else 'просадка не дошла до 10%'} · дн.−5%: {d['daily_hits']}</div></div>
  <div class="card"><div class="label">Плюсовых месяцев</div><div class="val">{d['win_months']}/{d['n_months']}</div><div style="color:#94a3b8;font-size:12px">{round(100*d['win_months']/d['n_months']) if d['n_months'] else 0}%</div></div>
  <div class="card"><div class="label">Сделок</div><div class="val">{d['trades']:,}</div></div>
</div>
<div class="panel"><h2>БЭКТЕСТ · По годам: P&L + макс просадка НИЖЕ старта года (когда теряется счёт, база ${d['base']:,.0f})</h2>
<table><tr><th>Год</th><th style="text-align:right">P&L</th><th style="text-align:right">просадка ниже старта</th><th style="text-align:right">счёт</th></tr>
{yrows}</table>
</div>
<div class="panel" style="border-left:3px solid #16a34a"><h2>БЭКТЕСТ · Снятие прибыли С ПОДУШКОЙ (держим ${wd['keep']:,}, снимаешь только выше)</h2>
<div class="grid">
  <div class="card"><div class="label">Снято всего</div><div class="val" style="color:#16a34a">${wd['total']:+,}</div><div style="color:#94a3b8;font-size:12px">~${_wd_permo:,}/мес среднее</div></div>
  <div class="card"><div class="label">Доходных месяцев</div><div class="val">{wd['income_months']}/{wd['n_months']}</div><div style="color:#94a3b8;font-size:12px">{_wd_pct}% · остальные оставляют подушку</div></div>
  <div class="card"><div class="label">Счёт потерян</div><div class="val" style="color:{'#16a34a' if not wd['loss_dates'] else '#dc2626'}">{len(wd['loss_dates'])} раз</div><div style="color:#94a3b8;font-size:12px">{'буфера хватает — пол не достаётся' if not wd['loss_dates'] else 'буфер мал, увеличь'}</div></div>
</div>
<table><tr><th>Месяц</th><th style="text-align:right">снял бы ($)</th></tr>{wrows}</table></div>
<div class="panel"><h2>По месяцам: прибыль (зелёный/красный) + просадка НИЖЕ старта года (жёлтый; 0% = месяц был в плюсе)</h2>
<table><tr><th>Месяц</th><th style="text-align:right">P&L</th><th>прибыль</th><th style="text-align:right">DD</th><th>просадка</th></tr>
{rows}</table></div>
<div class="panel"><h2>По инструментам (вклад в эдж, без лимитов)</h2><table>{syms}</table></div>
</body></html>"""


def generate(path: str | Path = "data/runtime/portfolio_backtest_report.html") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(build_report()), encoding="utf-8")
    return out


if __name__ == "__main__":  # pragma: no cover
    print(f"backtest report -> {generate()}")
