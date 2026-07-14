"""Single live page for the running trend portfolio.

One self-contained HTML page that answers, at a glance: how the real account is
doing, what is open right now, what the system is WAITING on (breakout
proximity, incl. gold), what it recently closed, and whether the plumbing is
healthy. Reads the live trader's state/status JSON + the breakout monitor's
proximity computation + a best-effort MT5 snapshot for floating P&L. Generate:

    python -m xauusd_system.research.portfolio_dashboard
    # -> data/runtime/portfolio_dashboard.html  (also served at /ui/portfolio)
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.research.portfolio import (
    DEFAULT_SYMBOLS,
    MAX_PER_SYMBOL as _MAX_PER_SYMBOL,
    PER_TRADE_RISK_PCT,
    RISK_SIZING_PROVENANCE,
    TOTAL_RISK_BUDGET,
)
from xauusd_system.research.portfolio_breakout_monitor import proximity_report

# live config — sourced from portfolio.py (single source of truth) so the dashboard
# can never show a budget/size that differs from what the live trader actually runs.
RISK_BUDGET_PCT = round(TOTAL_RISK_BUDGET * 100, 2)   # 10.8% (derived; see portfolio.py)
PER_TRADE_PCT = round(PER_TRADE_RISK_PCT * 100, 2)    # 0.6% (derived; see portfolio.py)
MAX_PER_SYMBOL = _MAX_PER_SYMBOL
DAILY_LIMIT_PCT = 5.0
TOTAL_LIMIT_PCT = 10.0
STATUS_PATH = "data/runtime/portfolio_trader_status_live.json"
STATE_PATH = "data/runtime/portfolio_trader_state_live.json"

_TF = {"daily_swing": "D1", "h4_swing": "H4", "h2_swing": "H2", "h1_swing": "H1"}


ALERT_PATH = "data/runtime/supervisor_alert.json"


def _load(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _read_alert() -> dict:
    """Read the supervisor's crash-loop give-up sentinel (written when a child is
    abandoned). Surfaced as a red banner so a downed trader is visible on the live
    page, not just in a console nobody watches. {} when there's no active alert."""
    return _load(ALERT_PATH)


def _mt5_snapshot() -> dict:
    """Best-effort: real equity + floating P&L per ticket + the bot's realized
    P&L per month. Empty on any failure."""
    try:
        import MetaTrader5 as mt5
        if not mt5.initialize():
            return {}
        ai = mt5.account_info()
        floats = {p.ticket: p.profit for p in (mt5.positions_get() or []) if p.magic == 770_001}
        # realized P&L of THIS bot's trades only (magic 770001 — excludes the legacy
        # gold orphan), from the broker's deal history: net = profit + swap +
        # commission. Authoritative "what the bot actually made", per month AND per
        # year (with the max intra-year drawdown of the cumulative realized curve).
        deals = mt5.history_deals_get(datetime(2026, 1, 1, tzinfo=timezone.utc),
                                      datetime.now(timezone.utc) + timedelta(days=1))
        magic_deals = sorted(
            ((dl.time, float(dl.profit) + float(getattr(dl, "swap", 0.0)) + float(getattr(dl, "commission", 0.0)))
             for dl in (deals or []) if getattr(dl, "magic", 0) == 770_001),
            key=lambda x: x[0])
        by_month: dict[str, float] = defaultdict(float)
        by_year: dict[str, dict] = {}
        cum: dict[str, float] = defaultdict(float)
        peak: dict[str, float] = defaultdict(float)
        for ts, net in magic_deals:
            t = datetime.fromtimestamp(ts, tz=timezone.utc)
            by_month[t.strftime("%Y-%m")] += net
            y = t.strftime("%Y")
            cum[y] += net
            peak[y] = max(peak[y], cum[y])
            yr = by_year.setdefault(y, {"pnl": 0.0, "dd": 0.0})
            yr["dd"] = max(yr["dd"], peak[y] - cum[y])  # max drop from the intra-year peak ($)
        for y in by_year:
            by_year[y]["pnl"] = cum[y]
        snap = {"equity": float(ai.equity) if ai else None,
                "balance": float(ai.balance) if ai else None, "floats": floats,
                "realized_by_month": dict(by_month), "realized_by_year": by_year}
        mt5.shutdown()
        return snap
    except Exception:
        return {}


def build_live_dashboard() -> dict:
    # rebind the displayed risk values from the operator config (single source of
    # truth; single-threaded regen so the global rebind is safe)
    global PER_TRADE_PCT, RISK_BUDGET_PCT, MAX_PER_SYMBOL
    from xauusd_system.research.portfolio_config import load_config
    _cfg = load_config()
    PER_TRADE_PCT = round(_cfg.per_trade_risk_pct * 100, 2)
    RISK_BUDGET_PCT = round(_cfg.total_risk_budget * 100, 2)
    MAX_PER_SYMBOL = _cfg.max_per_symbol
    status = _load(STATUS_PATH)
    state = _load(STATE_PATH)
    mt5 = _mt5_snapshot()
    # BOT's own balance (bot-scoped notional, magic 770001) — NOT the shared account
    # balance, so analytics/drawdown reflect only the bot's operations, not manual trades.
    balance = status.get("balance") or state.get("balance") or 0.0
    peak = state.get("peak") or balance
    equity = mt5.get("equity")

    positions = []
    open_risk = 0.0
    for sym, bricks in (state.get("positions") or {}).items():
        for name, p in bricks.items():
            risk = float(p.get("risk") or 0.0)
            open_risk += risk
            positions.append({
                "symbol": sym, "tf": _TF.get(name, name), "direction": p.get("direction"),
                "lot": p.get("lot"), "entry": p.get("entry_price"), "stop": p.get("stop_loss"),
                "risk": risk, "floating": (mt5.get("floats") or {}).get(p.get("ticket")),
            })
    positions.sort(key=lambda r: (r["symbol"], r["tf"]))

    # don't list a (symbol, brick) as "waiting"/"ready" if it's ALREADY open — after
    # entry, price often sits back near the breakout level, which would otherwise
    # show the held position as still waiting to enter (confusing).
    open_pairs = {(sym, name) for sym, bricks in (state.get("positions") or {}).items() for name in bricks}
    prox = [r for r in proximity_report() if r["regime_ok"] and (r["symbol"], r["brick"]) not in open_pairs]
    waiting = [r for r in prox if r["dist_atr"] > 0][:10]
    ready = [r for r in prox if r["dist_atr"] <= 0]

    closed = list(reversed(state.get("closed") or []))[:10]
    dd_pct = (peak - balance) / peak * 100.0 if peak else 0.0
    realized_day_pnl = float(status.get("day_pnl") or 0.0)
    # The live daily-5% kill-switch is measured on EQUITY (incl floating), so the
    # dashboard's daily figure must be the floating one too — otherwise it shows
    # $0 while an open book bleeds toward the stop. Fall back to realized P&L when
    # the floating figure is absent (paper mode / pre-guard status files).
    fday = status.get("day_equity_pnl")
    day_pnl = float(fday) if fday is not None else realized_day_pnl

    realized_by_month = mt5.get("realized_by_month") or {}
    realized_by_year = mt5.get("realized_by_year") or {}
    if not realized_by_month:  # MT5 history unavailable -> fall back to the trader's own closed log
        agg: dict[str, float] = defaultdict(float)
        cl = sorted(((c.get("exit_time") or "", float(c.get("pnl") or 0.0)) for c in (state.get("closed") or [])),
                    key=lambda x: x[0])
        cumy: dict[str, float] = defaultdict(float)
        peaky: dict[str, float] = defaultdict(float)
        yr_agg: dict[str, dict] = {}
        for xt, pnl in cl:
            if len(xt) >= 7:
                agg[xt[:7]] += pnl
            if len(xt) >= 4:
                y = xt[:4]
                cumy[y] += pnl
                peaky[y] = max(peaky[y], cumy[y])
                yr_agg.setdefault(y, {"pnl": 0.0, "dd": 0.0})["dd"] = max(yr_agg[y]["dd"], peaky[y] - cumy[y])
        for y in yr_agg:
            yr_agg[y]["pnl"] = cumy[y]
        realized_by_month = dict(agg)
        realized_by_year = yr_agg

    return {
        "balance": balance, "equity": equity, "peak": peak,
        "dd_pct": dd_pct, "day_pnl": day_pnl, "realized_day_pnl": realized_day_pnl,
        "day_pnl_floating": fday is not None, "realized_by_month": realized_by_month,
        "realized_by_year": realized_by_year,
        "day_pnl_pct": day_pnl / balance * 100.0 if balance else 0.0,
        "halted": bool(status.get("halted")),
        "open_risk": open_risk, "open_risk_pct": open_risk / balance * 100.0 if balance else 0.0,
        "positions": positions, "waiting": waiting, "ready": ready, "closed": closed,
        "updated_at": status.get("updated_at"), "mt5_ok": bool(mt5),
        "alert": _read_alert(),
    }


def _fmt(v, d=2):
    return f"{v:,.{d}f}" if isinstance(v, (int, float)) else "—"


def render_html(d: dict) -> str:
    halted = d["halted"]
    dd_color = "#16a34a" if d["dd_pct"] <= TOTAL_LIMIT_PCT else "#dc2626"
    day_color = "#16a34a" if d["day_pnl_pct"] >= -DAILY_LIMIT_PCT else "#dc2626"
    risk_color = "#16a34a" if d["open_risk_pct"] <= RISK_BUDGET_PCT + 0.01 else "#f59e0b"
    state_badge = ("#dc2626", "⛔ ОСТАНОВЛЕНА (kill-switch)") if halted else ("#16a34a", "● РАБОТАЕТ")
    eq = d["equity"]
    eq_html = f'<div style="color:#94a3b8;font-size:13px">эквити ${_fmt(eq,0)}</div>' if eq else ""

    def pos_rows():
        if not d["positions"]:
            return '<tr><td colspan="7" style="color:#94a3b8">нет открытых позиций</td></tr>'
        out = ""
        for p in d["positions"]:
            dcol = "#16a34a" if p["direction"] == "BUY" else "#dc2626"
            fl = p["floating"]
            flcol = "#16a34a" if (fl or 0) >= 0 else "#dc2626"
            fl_html = f'<span style="color:{flcol}">${fl:+,.2f}</span>' if fl is not None else "—"
            # flag positions on a symbol that's no longer traded (winding down to its stop)
            ret = '' if p["symbol"] in DEFAULT_SYMBOLS else ' <span style="color:#f59e0b;font-size:9px">выводится</span>'
            out += (f'<tr><td><b>{p["symbol"]}</b>{ret}</td><td>{p["tf"]}</td>'
                    f'<td style="color:{dcol}">{p["direction"]}</td><td>{_fmt(p["lot"])}</td>'
                    f'<td>{_fmt(p["entry"])}</td><td>{_fmt(p["stop"])}</td>'
                    f'<td style="text-align:right">${_fmt(p["risk"],0)}</td>'
                    f'<td style="text-align:right">{fl_html}</td></tr>')
        return out

    def wait_rows():
        if not d["waiting"]:
            return '<tr><td colspan="6" style="color:#94a3b8">никто не близко к пробою</td></tr>'
        out = ""
        for r in d["waiting"]:
            dcol = "#16a34a" if r["direction"] == "BUY" else "#dc2626"
            near = "#f59e0b" if r["dist_atr"] <= 0.3 else "#cbd5e1"
            adxcol = "#16a34a" if r["adx_ok"] else "#dc2626"
            flame = " 🔥" if r["dist_atr"] <= 0.25 and r["adx_ok"] else ""
            out += (f'<tr><td><b>{r["symbol"]}</b>{flame}</td><td>{r["brick"].replace("_swing","").upper()}</td>'
                    f'<td style="color:{dcol}">{r["direction"]}</td>'
                    f'<td style="text-align:right;color:{near}">{r["dist_pct"]:+.2f}%</td>'
                    f'<td style="text-align:right;color:{near}">{r["dist_atr"]:+.2f} ATR</td>'
                    f'<td style="text-align:right;color:{adxcol}">{r["adx"]:.0f}/{r["adx_min"]:.0f}</td></tr>')
        return out

    def closed_rows():
        if not d["closed"]:
            return '<tr><td colspan="5" style="color:#94a3b8">сделок ещё не закрывалось</td></tr>'
        out = ""
        for c in d["closed"]:
            pcol = "#16a34a" if (c.get("pnl") or 0) >= 0 else "#dc2626"
            out += (f'<tr><td><b>{c.get("symbol")}</b></td><td>{_TF.get(c.get("brick"),c.get("brick"))}</td>'
                    f'<td>{c.get("direction")}</td><td style="text-align:right">{c.get("r"):+.2f}R</td>'
                    f'<td style="text-align:right;color:{pcol}">${c.get("pnl"):+,.0f}</td></tr>')
        return out

    ready_note = ""
    if d["ready"]:
        names = ", ".join(f'{r["symbol"]} {r["brick"].replace("_swing","").upper()}' for r in d["ready"][:5])
        ready_note = f'<div class="panel" style="border-left:3px solid #16a34a"><b>🔥 Готовы войти прямо сейчас:</b> {names}</div>'

    rm = d.get("realized_by_month") or {}
    pnl_total = sum(rm.values())
    pnl_total_col = "#16a34a" if pnl_total >= 0 else "#dc2626"
    if rm:
        pnl_rows = "".join(
            f'<tr><td>{mk}</td><td style="text-align:right;color:{"#16a34a" if rm[mk] >= 0 else "#dc2626"}">${rm[mk]:+,.2f}</td></tr>'
            for mk in sorted(rm))
    else:
        pnl_rows = '<tr><td colspan="2" style="color:#94a3b8">бот ещё не закрывал сделок</td></tr>'

    ry = d.get("realized_by_year") or {}
    if ry:
        year_rows = "".join(
            f'<tr><td>{y}</td>'
            f'<td style="text-align:right;color:{"#16a34a" if ry[y]["pnl"] >= 0 else "#dc2626"}">${ry[y]["pnl"]:+,.2f}</td>'
            f'<td style="text-align:right;color:#f59e0b">−${ry[y]["dd"]:,.0f} ({ry[y]["dd"] / 50000 * 100:.1f}%)</td></tr>'
            for y in sorted(ry))
    else:
        year_rows = '<tr><td colspan="3" style="color:#94a3b8">бот ещё не закрывал сделок</td></tr>'

    upd = (d["updated_at"] or "")[11:19]
    mt5_badge = "MT5 live" if d["mt5_ok"] else "MT5 нет (данные из state)"
    al = d.get("alert") or {}
    alert_banner = ""
    if al.get("message"):
        bg = "#7f1d1d" if al.get("severity") == "critical" else "#7c2d12"
        alert_banner = (f'<div style="background:{bg};border:1px solid #ef4444;border-radius:10px;'
                        f'padding:12px 15px;margin-bottom:14px;color:#fecaca;font-size:13px;font-weight:700">'
                        f'🚨 СУПЕРВИЗОР: {al["message"]} '
                        f'<span style="font-weight:400;color:#fca5a5">({(al.get("at") or "")[:19]} UTC)</span></div>')
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="60">
<title>Trend Portfolio — Live</title><style>
*{{box-sizing:border-box;font-family:-apple-system,Segoe UI,Roboto,sans-serif}}
body{{margin:0;background:#0f172a;color:#e2e8f0;padding:22px;max-width:1100px;margin:auto}}
h1{{font-size:20px;margin:0 0 2px}} .sub{{color:#94a3b8;font-size:12px;margin-bottom:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:16px}}
.card{{background:#1e293b;border-radius:12px;padding:14px}}
.card .label{{color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:.4px}}
.card .val{{font-size:23px;font-weight:700;margin-top:4px}}
.panel{{background:#1e293b;border-radius:12px;padding:16px;margin-bottom:14px}}
.panel h2{{font-size:13px;margin:0 0 12px;color:#cbd5e1;text-transform:uppercase;letter-spacing:.4px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
td,th{{padding:6px 8px;border-bottom:1px solid #334155;text-align:left}}
th{{color:#94a3b8;font-weight:600;font-size:11px;text-transform:uppercase}}
.badge{{display:inline-block;padding:5px 12px;border-radius:20px;font-size:13px;font-weight:600;color:#fff}}
.chip{{display:inline-block;background:#334155;border-radius:6px;padding:3px 9px;margin:2px;font-size:12px}}
nav{{display:flex;gap:8px;margin-bottom:14px}}
nav a{{padding:7px 14px;border-radius:8px;font-size:13px;text-decoration:none;color:#cbd5e1;background:#1e293b}}
nav a.active{{background:#0f766e;color:#fff;font-weight:600}}
</style></head><body>
<nav><a class="active" href="/">📈 Живая система</a><a href="/backtest">📊 Бэктест по месяцам</a><a href="/settings">⚙️ Настройки</a></nav>
{alert_banner}
<h1>📈 Trend Portfolio — живая система</h1>
<div class="sub">обновлено {upd} UTC · автообновление 60с · {mt5_badge} · {len(DEFAULT_SYMBOLS)} инструмента · D1/H4/H2/H1</div>

<div style="margin-bottom:14px"><span class="badge" style="background:{state_badge[0]}">{state_badge[1]}</span></div>

<div class="grid">
  <div class="card"><div class="label">Баланс</div><div class="val">${_fmt(d['balance'],0)}</div>{eq_html}</div>
  <div class="card"><div class="label">Просадка</div><div class="val" style="color:{dd_color}">{d['dd_pct']:.2f}%</div><div style="color:#94a3b8;font-size:12px">лимит {TOTAL_LIMIT_PCT:.0f}%</div></div>
  <div class="card"><div class="label">Дневной P&L{' (плавающий)' if d.get('day_pnl_floating') else ''}</div><div class="val" style="color:{day_color}">${d['day_pnl']:+,.0f}</div><div style="color:#94a3b8;font-size:12px">стоп −{DAILY_LIMIT_PCT:.0f}% по equity{f" · реализ. ${d.get('realized_day_pnl', 0):+,.0f}" if d.get('day_pnl_floating') else ''}</div></div>
  <div class="card"><div class="label">Риск в рынке</div><div class="val" style="color:{risk_color}">{d['open_risk_pct']:.2f}%</div><div style="color:#94a3b8;font-size:12px">бюджет {RISK_BUDGET_PCT:.0f}% · ${_fmt(d['open_risk'],0)}</div></div>
  <div class="card"><div class="label">Открыто</div><div class="val">{len(d['positions'])}</div><div style="color:#94a3b8;font-size:12px">макс {MAX_PER_SYMBOL} ТФ/инстр</div></div>
  <div class="card"><div class="label">P&L бота (всего)</div><div class="val" style="color:{pnl_total_col}">${pnl_total:+,.0f}</div><div style="color:#94a3b8;font-size:12px">magic 770001 · реализ.</div></div>
</div>

{ready_note}

<div class="panel"><h2>📌 Открытые позиции</h2><table>
<tr><th>Инстр</th><th>ТФ</th><th>Напр</th><th>Лот</th><th>Вход</th><th>Стоп</th><th style="text-align:right">Риск</th><th style="text-align:right">Float</th></tr>
{pos_rows()}</table></div>

<div class="panel"><h2>⏳ Что ждёт — близость к пробою</h2><table>
<tr><th>Инстр</th><th>ТФ</th><th>Напр</th><th style="text-align:right">До пробоя</th><th style="text-align:right">ATR</th><th style="text-align:right">ADX</th></tr>
{wait_rows()}</table>
<div style="color:#94a3b8;font-size:11px;margin-top:8px">🔥 = почти пробой + сильный ADX · красный ADX = тренд слаб, вход не сработает</div></div>

<div class="panel"><h2>✅ Последние закрытия</h2><table>
<tr><th>Инстр</th><th>ТФ</th><th>Напр</th><th style="text-align:right">R</th><th style="text-align:right">P&L</th></tr>
{closed_rows()}</table></div>

<div class="panel" style="border-left:3px solid #16a34a"><h2>💰 Реальный P&L бота по месяцам</h2><table>
<tr><th>Месяц</th><th style="text-align:right">P&L (реализованный)</th></tr>
{pnl_rows}
<tr style="border-top:2px solid #475569"><td style="font-weight:700">ИТОГО</td><td style="text-align:right;font-weight:700;color:{pnl_total_col}">${pnl_total:+,.2f}</td></tr></table>
<div style="color:#64748b;font-size:11px;margin-top:6px">Только сделки этого бота (magic 770001), из истории ТЕКУЩЕГО MT5-счёта: profit + swap + комиссия. Легаси gold (magic 260427) не входит.</div></div>

<div class="panel" style="border-left:3px solid #16a34a"><h2>📅 Реальные результаты бота по годам</h2><table>
<tr><th>Год</th><th style="text-align:right">P&L (реализ.)</th><th style="text-align:right">макс просадка</th></tr>
{year_rows}</table>
<div style="color:#64748b;font-size:11px;margin-top:6px">Реальные сделки бота (magic 770001) на текущем счёте. Просадка = макс падение кумулятивной прибыли внутри года (% от notional бота).</div></div>

<div class="panel"><h2>⚙️ Конфигурация</h2>
<div>{''.join(f'<span class="chip">{x}</span>' for x in DEFAULT_SYMBOLS)}</div>
<div style="margin-top:10px;color:#94a3b8;font-size:12px"><b>{PER_TRADE_PCT}%/сделку</b> · риск-бюджет {RISK_BUDGET_PCT:.1f}% total · макс {MAX_PER_SYMBOL} ТФ/инструмент · kill-switch день −{DAILY_LIMIT_PCT:.0f}% по equity/плавающему / всего −{TOTAL_LIMIT_PCT:.0f}% (в prop-режиме static — без годового сброса) · стопы на брокере · трейлинг 5×ATR</div>
<div style="margin-top:8px;color:#64748b;font-size:11px">Размер {PER_TRADE_PCT}%/сделку — из <code>portfolio_config.json</code> (правится в /settings); обоснование выбора ({RISK_SIZING_PROVENANCE['chosen_date']}) — на /backtest.</div>
<div style="margin-top:6px;color:#fdba74;font-size:11px;line-height:1.5">🎯 <b>Честное ожидание (не цифры бэктеста):</b> ~{RISK_SIZING_PROVENANCE.get('honest_forward_cagr_pct','?')}%/год · худшая историческая просадка ~{RISK_SIZING_PROVENANCE.get('expected_real_dd_pct','?')}% (static-флор, derisk не учтён — запас больше). Бэктест ~{RISK_SIZING_PROVENANCE.get('return_cagr_pct','?')}% — удачное окно 2022-26. Детали — на <a href="/backtest" style="color:#38bdf8">/backtest</a>.</div>
</div>
</body></html>"""


def generate(path: str | Path = "data/runtime/portfolio_dashboard.html") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(build_live_dashboard()), encoding="utf-8")
    return out


def _settings_html(cfg, saved: bool = False) -> str:
    """Operator control panel: edit risk / capital / kill-switch / prop and save.
    Posts to /settings; the live trader reloads the config next cycle."""
    chk = "checked" if cfg.prop_mode else ""
    conv_chk = "checked" if cfg.conviction_sizing else ""
    swap_chk = "checked" if cfg.model_swap else ""
    derisk_chk = "checked" if cfg.derisk_enabled else ""
    tr_sel = "selected" if cfg.prop_dd_type == "trailing" else ""
    st_sel = "selected" if cfg.prop_dd_type == "static" else ""
    syms = ", ".join(cfg.symbols)
    banner = ('<div style="background:#14532d;border:1px solid #16a34a;border-radius:8px;'
              'padding:10px 14px;margin-bottom:14px;color:#86efac">✓ Сохранено — применится к '
              'боту в течение цикла (≤30с по kill-switch, ≤10мин по новым входам)</div>') if saved else ""
    eff_d = cfg.effective_daily_stop_pct * 100
    eff_t = cfg.effective_total_stop_pct * 100
    prop_note = (f'<div style="color:#fdba74;font-size:12px;margin-top:6px">PROP включён: kill-switch '
                 f'enforce'f'ит {eff_d:.0f}% дневной / {eff_t:.0f}% общий (от пика, trailing — строже, '
                 f'безопасно для любой фирмы)</div>') if cfg.prop_mode else ''
    def row(label, name, value, suffix="", step="any", typ="number", hint=""):
        h = f'<div style="color:#64748b;font-size:11px">{hint}</div>' if hint else ''
        return (f'<label style="display:block;margin-bottom:12px"><span style="color:#cbd5e1;font-size:13px">{label}</span>'
                f'<div style="display:flex;align-items:center;gap:6px;margin-top:3px">'
                f'<input name="{name}" type="{typ}" step="{step}" value="{value}" '
                f'style="flex:1;background:#0f172a;border:1px solid #334155;border-radius:6px;padding:8px;color:#e2e8f0">'
                f'<span style="color:#94a3b8;font-size:12px;width:24px">{suffix}</span></div>{h}</label>')
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Настройки — Trend Portfolio</title><style>
*{{box-sizing:border-box;font-family:-apple-system,Segoe UI,Roboto,sans-serif}}
body{{margin:0;background:#0f172a;color:#e2e8f0;padding:22px;max-width:760px;margin:auto}}
h1{{font-size:19px;margin:0 0 4px}} h2{{font-size:13px;color:#cbd5e1;text-transform:uppercase;letter-spacing:.4px;margin:18px 0 10px}}
.panel{{background:#1e293b;border-radius:12px;padding:16px;margin-bottom:14px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:0 16px}}
nav{{display:flex;gap:8px;margin-bottom:14px}} nav a{{padding:7px 14px;border-radius:8px;font-size:13px;text-decoration:none;color:#cbd5e1;background:#1e293b}}
nav a.active{{background:#0f766e;color:#fff;font-weight:600}}
button{{background:#0f766e;color:#fff;border:0;border-radius:8px;padding:12px 22px;font-size:14px;font-weight:600;cursor:pointer}}
</style></head><body>
<nav><a href="/">📈 Живая система</a><a href="/backtest">📊 Бэктест</a><a class="active" href="/settings">⚙️ Настройки</a></nav>
<h1>⚙️ Управление рисками и капиталом</h1>
<div class="sub" style="color:#94a3b8;font-size:12px;margin-bottom:14px">Единый конфиг — применяется и к боту, и к дашборду, и к бэктесту. Значения зажаты в безопасные пределы.</div>
{banner}
<div class="panel" style="border:1px solid #0f766e"><h2>Режим (пресеты)</h2>
<form method="POST" action="/settings" style="display:flex;gap:10px;flex-wrap:wrap;align-items:center">
<button type="submit" name="preset" value="challenge" style="background:{'#0f766e' if abs(cfg.per_trade_risk_pct-0.005)<1e-9 else '#334155'}">🎯 Challenge — 0.5%/сделку</button>
<button type="submit" name="preset" value="income" style="background:{'#0f766e' if abs(cfg.per_trade_risk_pct-0.0012)<1e-9 else '#334155'}">🛡 Income — 0.12%/сделку</button>
<span style="color:#64748b;font-size:11px">одна кнопка ставит весь риск-блок (риск, cap 4, derisk, static-стопы); символы и капитал не трогает</span>
</form></div>
<form method="POST" action="/settings">
<div class="panel"><h2>Риск / размер</h2><div class="grid">
{row("Риск на сделку", "per_trade_pct", round(cfg.per_trade_risk_pct*100,3), "%", "0.05", hint="0.05–2.0%")}
{row("Макс. одновременно позиций", "max_concurrent", cfg.max_concurrent, "", "1", hint="1–50")}
{row("Макс. таймфреймов / инструмент", "max_per_symbol", cfg.max_per_symbol, "", "1", hint="1–20")}
{row("Бюджет риска (расчётный)", "_budget_ro", round(cfg.total_risk_budget*100,2), "%", "any", "text")}
</div><div style="color:#64748b;font-size:11px">Бюджет = риск × макс.позиций (только показ).</div></div>
<div class="panel"><h2>Kill-switch (свои лимиты)</h2><div class="grid">
{row("Дневной стоп", "daily_stop_pct", round(cfg.daily_stop_pct*100,2), "%", "0.5", hint="0.5–50%")}
{row("Общий стоп (просадка)", "total_stop_pct", round(cfg.total_stop_pct*100,2), "%", "0.5", hint="1–90%")}
</div></div>
<div class="panel"><h2>Капитал / снятие</h2><div class="grid">
{row("Капитал бота (ЖИВОЙ нотионал)", "bot_start_capital", round(cfg.bot_start_capital), "$", "100", hint="живой риск от него; ручные/чужие сделки игнорируются")}
{row("База капитала (только бэктест)", "base_capital", round(cfg.base_capital), "$", "100", hint="стартовый капитал в симуляции, на live не влияет")}
{row("Подушка снятия", "withdraw_cushion", round(cfg.withdraw_cushion), "$", "500")}
</div></div>
<div class="panel"><h2>Инструменты</h2>
{row("Список (через запятую)", "symbols", syms, "", "any", "text", "GOLD, BTCUSD, NATGAS, JP225")}
</div>
<div class="panel"><h2>Conviction-сайзинг</h2>
<label style="display:flex;align-items:center;gap:8px;margin-bottom:8px;color:#cbd5e1;font-size:14px">
<input type="checkbox" name="conviction_sizing" {conv_chk}> Размер по выравниванию таймфреймов (риск-нейтрально)</label>
{row("Потолок выравнивания (cap)", "conviction_cap", cfg.conviction_cap, "", "1", hint="2–4; больше = сильнее перевес на согласованные сигналы (рекоменд. 3)")}
<div style="color:#64748b;font-size:11px;margin-top:4px">Ставит БОЛЬШЕ когда D1+H4+H2+H1 в одну сторону, МЕНЬШЕ на одиночных сигналах. Средний риск тот же; hard-cap держит. OOS ≈ +15–20% доход/просадку.</div>
<label style="display:flex;align-items:center;gap:8px;margin-top:12px;color:#cbd5e1;font-size:14px">
<input type="checkbox" name="model_swap" {swap_chk}> Учитывать overnight swap в бэктесте</label>
<div style="color:#64748b;font-size:11px;margin-top:4px">Выключи на своп-фри счёте — цифры дашборда станут твоими реальными (swap съедает ~28% эджа на многодневных трендах). На живую торговлю не влияет.</div></div>
<div class="panel"><h2>De-risk у пола (prop-защита)</h2>
<label style="display:flex;align-items:center;gap:8px;margin-bottom:8px;color:#cbd5e1;font-size:14px">
<input type="checkbox" name="derisk_enabled" {derisk_chk}> Резать размер при просадке от старта</label>
<div class="grid">
{row("Порог просадки от старта", "derisk_floor_pct", round(cfg.derisk_floor_pct*100,1), "%", "0.5", hint="2–9%; при этой просадке размер режется")}
{row("Множитель размера", "derisk_mult", round(cfg.derisk_mult,2), "x", "0.05", hint="0.1–1.0; напр. 0.4 = 40% размера")}
</div>
<div style="color:#64748b;font-size:11px;margin-top:4px">Когда счёт близко к 10%-полу, режет размер → меньше шанс слить челлендж. Валидировано: 0.8%+de-risk = 55% pass / 11% fail (лучше фикс 0.6%).</div></div>
<div class="panel"><h2>Prop-фирма</h2>
<label style="display:flex;align-items:center;gap:8px;margin-bottom:12px;color:#cbd5e1;font-size:14px">
<input type="checkbox" name="prop_mode" {chk}> Режим prop-фирмы (kill-switch использует лимиты фирмы)</label>
<div class="grid">
{row("Размер счёта фирмы", "prop_account_size", round(cfg.prop_account_size), "$", "1000")}
<label style="display:block;margin-bottom:12px"><span style="color:#cbd5e1;font-size:13px">Тип просадки</span>
<select name="prop_dd_type" style="width:100%;margin-top:3px;background:#0f172a;border:1px solid #334155;border-radius:6px;padding:8px;color:#e2e8f0">
<option value="trailing" {tr_sel}>trailing (от пика)</option><option value="static" {st_sel}>static (от старта)</option></select></label>
{row("Макс. просадка фирмы", "prop_max_dd_pct", round(cfg.prop_max_dd_pct,2), "%", "0.5")}
{row("Дневной лимит фирмы", "prop_daily_dd_pct", round(cfg.prop_daily_dd_pct,2), "%", "0.5")}
</div>{prop_note}
<div style="color:#64748b;font-size:11px;margin-top:6px">Движок enforce-ит общий стоп как trailing-от-пика (строже static — безопасно для любой фирмы).</div></div>
<button type="submit">💾 Сохранить и применить</button>
</form></body></html>"""


def serve(port: int, interval: int, path: str | Path = "data/runtime/portfolio_dashboard.html") -> None:  # pragma: no cover
    """Self-contained dashboard server: a background thread regenerates the HTML
    (the only place that touches MT5/DB) while the HTTP handler only ever reads
    the cached file — so a page request can never fail on MT5 contention."""
    import http.server
    import threading
    import time

    html_path = Path(path)
    bt_path = Path("data/runtime/portfolio_backtest_report.html")

    def _regen_loop() -> None:
        from xauusd_system.research import portfolio_backtest_report as _bt
        i = 0
        while True:
            try:
                generate(html_path)
                if i % 15 == 0:  # backtest report is heavy — refresh ~every 30 min
                    _bt.generate(bt_path)
            except Exception as exc:
                print(f"dashboard regen error={type(exc).__name__}: {exc}", flush=True)
            i += 1
            time.sleep(interval)

    threading.Thread(target=_regen_loop, daemon=True).start()

    import urllib.parse
    from xauusd_system.research.portfolio_config import PRESETS, apply_preset, apply_updates, load_config

    def _send(handler, body: bytes, code: int = 200) -> None:
        handler.send_response(code)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.startswith("/settings"):
                _send(self, _settings_html(load_config(), saved="saved=1" in self.path).encode("utf-8"))
                return
            target = bt_path if self.path.startswith("/backtest") else html_path
            try:
                body = target.read_text(encoding="utf-8").encode("utf-8")
            except OSError:
                body = b"<!doctype html><meta http-equiv=refresh content=3><h1>warming up...</h1>"
            _send(self, body)

        def do_POST(self):  # noqa: N802 - settings form
            if not self.path.startswith("/settings"):
                _send(self, b"not found", 404)
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                form = urllib.parse.parse_qs(self.rfile.read(n).decode("utf-8"))
                g = lambda k, d=None: (form.get(k) or [d])[0]  # noqa: E731
                if g("preset") in PRESETS:  # one-click mode switch — risk block only
                    apply_preset(g("preset"))
                    try:
                        generate(html_path)
                    except Exception:
                        pass
                    self.send_response(303)
                    self.send_header("Location", "/settings?saved=1")
                    self.end_headers()
                    return
                apply_updates({
                    "per_trade_risk_pct": float(g("per_trade_pct", 0.6)) / 100.0,
                    "max_concurrent": int(float(g("max_concurrent", 18))),
                    "max_per_symbol": int(float(g("max_per_symbol", 4))),
                    "daily_stop_pct": float(g("daily_stop_pct", 5)) / 100.0,
                    "total_stop_pct": float(g("total_stop_pct", 10)) / 100.0,
                    "base_capital": float(g("base_capital", 50000)),
                    "bot_start_capital": float(g("bot_start_capital", 50000)),
                    "withdraw_cushion": float(g("withdraw_cushion", 15000)),
                    "symbols": [s.strip() for s in (g("symbols", "") or "").split(",") if s.strip()],
                    "conviction_sizing": g("conviction_sizing") is not None,  # checkbox absent = off
                    "conviction_cap": int(float(g("conviction_cap", 3))),
                    "model_swap": g("model_swap") is not None,  # checkbox absent = swap-free
                    "derisk_enabled": g("derisk_enabled") is not None,  # checkbox absent = off
                    "derisk_floor_pct": float(g("derisk_floor_pct", 6)) / 100.0,
                    "derisk_mult": float(g("derisk_mult", 0.4)),
                    "prop_mode": g("prop_mode") is not None,  # checkbox absent = off
                    "prop_account_size": float(g("prop_account_size", 100000)),
                    "prop_dd_type": g("prop_dd_type", "trailing"),
                    "prop_max_dd_pct": float(g("prop_max_dd_pct", 10)),
                    "prop_daily_dd_pct": float(g("prop_daily_dd_pct", 5)),
                })
                try:
                    generate(html_path)  # refresh the live page immediately with new values
                    # the backtest report is heavy (~15s) — regenerate it off-thread so the
                    # form returns at once but /backtest reflects the new config shortly
                    def _bt_regen() -> None:
                        try:
                            from xauusd_system.research import portfolio_backtest_report as _bt
                            _bt.generate(bt_path)
                        except Exception:
                            pass
                    threading.Thread(target=_bt_regen, daemon=True).start()
                except Exception:
                    pass
                self.send_response(303)
                self.send_header("Location", "/settings?saved=1")
                self.end_headers()
            except Exception as exc:
                _send(self, f"<h1>ошибка сохранения</h1><pre>{exc}</pre><a href='/settings'>назад</a>".encode("utf-8"), 400)

        def log_message(self, *args):  # silence per-request logging
            return

    print(f"dashboard serving on http://localhost:{port}/  (regen every {interval}s)", flush=True)
    http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI
    import argparse
    import time

    p = argparse.ArgumentParser(description="Generate / serve the live portfolio dashboard")
    p.add_argument("--loop", type=int, default=0, help="seconds between regenerations (0 = once)")
    p.add_argument("--serve", type=int, default=0, help="serve the dashboard on this port (with --loop interval)")
    args = p.parse_args(argv)
    if args.serve > 0:
        serve(args.serve, args.loop or 120)
        return
    if args.loop <= 0:
        print(f"dashboard -> {generate()}")
        return
    while True:
        try:
            generate()
        except Exception as exc:
            print(f"dashboard error={type(exc).__name__}: {exc}", flush=True)
        time.sleep(args.loop)


if __name__ == "__main__":  # pragma: no cover
    main()
