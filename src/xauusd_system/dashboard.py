from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from xauusd_system.config import AppConfig, HORIZON_PROFILES, load_runtime_app_config
from xauusd_system.core.risk import dynamic_spread_limit_points
from xauusd_system.data.economic_calendar import EconomicCalendar
from xauusd_system.data.live_source import LiveDataSource
from xauusd_system.env import load_env_file
from xauusd_system.journal import TradeJournal
from xauusd_system.models import AccountState
from xauusd_system.mt5_account import MT5AccountReader, _open_risk_amount
from xauusd_system.position_manager import PositionManager


def build_dashboard(symbol: str = "GOLD", *, include_heavy: bool = False) -> dict[str, Any]:
    config = load_runtime_app_config()
    snapshot = LiveDataSource().snapshot(symbol=symbol)
    with PositionManager(symbol) as manager:
        positions = manager.positions()
    events = EconomicCalendar().upcoming(hours=24, currency="USD", min_impact="HIGH") if include_heavy else []
    journal = TradeJournal()
    decision_explanations = journal.latest_explanations(limit=5)
    latest_decisions = journal.latest(limit=5)
    daily_report = journal.daily_report()
    account, account_error = _read_account_state(symbol, config)
    risk_dashboard = _risk_dashboard(
        snapshot=snapshot,
        positions=positions,
        decision_explanations=decision_explanations,
        config=config,
        account=account,
        account_error=account_error,
    )
    return {
        "symbol": snapshot.symbol,
        "price": {
            "bid": snapshot.tick.bid,
            "ask": snapshot.tick.ask,
            "spread": snapshot.tick.spread,
        },
        "macro": {
            "dxy_trend": snapshot.macro.dxy_trend,
            "us10y_trend": snapshot.macro.us10y_trend,
            "real_yield_trend": snapshot.macro.real_yield_trend,
            "jobs_surprise": snapshot.macro.jobs_surprise,
            "high_impact_event_now": snapshot.macro.high_impact_event_now,
            "high_impact_event_soon": snapshot.macro.high_impact_event_soon,
        },
        "political": {
            "regime": snapshot.political.regime.value,
            "safe_haven_pressure": snapshot.political.safe_haven_pressure,
            "note": snapshot.political.manual_note,
        },
        "positions": [_position_payload(position, config) for position in positions],
        "upcoming_events": [
            {
                "time": event.time.isoformat(),
                "impact": event.impact,
                "event": event.event,
                "forecast": event.forecast,
                "previous": event.previous,
                "source": event.source,
            }
            for event in events[:20]
        ],
        "latest_decisions": latest_decisions,
        "decision_explanations": decision_explanations,
        "risk_dashboard": risk_dashboard,
        "live_summary": _live_summary(
            account=account,
            positions=positions,
            risk_dashboard=risk_dashboard,
            latest_decision=latest_decisions[0] if latest_decisions else None,
            config=config,
        ),
        "daily_report": daily_report,
        "execution_analytics": journal.execution_analytics(limit=25) if include_heavy else {},
        "latest_outcomes": journal.latest_outcomes(limit=10) if include_heavy else [],
        "forward_stats": journal.forward_stats() if include_heavy else [],
        "strategy_status": {
            "approved_horizons": ["LONG", "SHORT"],
            "research_only_horizons": ["DAY"],
            "execution_note": "DAY is not approved for autonomous trading; supervisor runs LONG and SHORT only.",
            "runtime": _runtime_status(),
        },
        "backtest_summary": _backtest_summary(),
    }


def _position_payload(position: Any, config: AppConfig) -> dict[str, Any]:
    sl_distance, cash_risk = _position_sl_metrics(position, config.symbol.contract_size)
    return {
        "ticket": position.ticket,
        "side": position.side,
        "volume": position.volume,
        "open": position.price_open,
        "current": position.price_current,
        "sl": position.sl,
        "tp": position.tp,
        "profit": position.profit,
        "protected": position.protected,
        "sl_distance": sl_distance,
        "cash_risk": cash_risk,
    }


def _position_sl_metrics(position: Any, contract_size: float) -> tuple[float | None, float | None]:
    if position.type == 0 and 0 < position.sl < position.price_current:
        sl_distance = position.price_current - position.sl
        risk_distance = max(position.price_open - position.sl, 0.0)
    elif position.type == 1 and position.sl > position.price_current:
        sl_distance = position.sl - position.price_current
        risk_distance = max(position.sl - position.price_open, 0.0)
    else:
        return None, None
    return round(sl_distance, 2), round(risk_distance * float(position.volume) * contract_size, 2)


def _live_summary(
    *,
    account: AccountState | None,
    positions: list[Any],
    risk_dashboard: dict[str, Any],
    latest_decision: dict[str, Any] | None,
    config: AppConfig,
) -> dict[str, Any]:
    floating_pnl = (
        account.floating_pnl
        if account is not None
        else round(sum(float(position.profit) for position in positions), 2)
    )
    daily_realized = account.daily_realized_pnl if account is not None else None
    live_pnl = round(float(floating_pnl or 0.0) + float(daily_realized or 0.0), 2)
    sl_distances = [
        item[0]
        for item in (_position_sl_metrics(position, config.symbol.contract_size) for position in positions)
        if item[0] is not None
    ]
    block_reason = str(risk_dashboard.get("block_reason") or "")
    available_positions = int(risk_dashboard.get("available_positions") or 0)
    available_risk = risk_dashboard.get("available_risk")
    if latest_decision and latest_decision.get("action") in {"BUY", "SELL"} and latest_decision.get("risk_allowed"):
        next_action = f"trade candidate: {latest_decision.get('action')}"
    elif available_positions <= 0:
        next_action = "manage open positions"
    elif available_risk is not None and float(available_risk or 0.0) <= 0.0:
        next_action = "wait: risk budget full"
    elif block_reason:
        next_action = f"wait: {block_reason}"
    else:
        next_action = "scan for next technical setup"
    return {
        "live_pnl": live_pnl,
        "floating_pnl": floating_pnl,
        "daily_realized_pnl": daily_realized,
        "open_risk": risk_dashboard.get("open_risk"),
        "risk_budget": risk_dashboard.get("risk_budget"),
        "available_risk": available_risk,
        "min_sl_distance": round(min(sl_distances), 2) if sl_distances else None,
        "avg_sl_distance": round(sum(sl_distances) / len(sl_distances), 2) if sl_distances else None,
        "next_action": next_action[:240],
    }


def _read_account_state(symbol: str, config: AppConfig) -> tuple[AccountState | None, str | None]:
    try:
        with MT5AccountReader(symbol=symbol, contract_size=config.symbol.contract_size) as reader:
            return reader.account_state(), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _risk_dashboard(
    *,
    snapshot: Any,
    positions: list[Any],
    decision_explanations: list[dict[str, Any]],
    config: AppConfig,
    account: AccountState | None,
    account_error: str | None = None,
) -> dict[str, Any]:
    open_positions = account.open_positions if account is not None else len(positions)
    open_lot_size = (
        account.open_lot_size
        if account is not None
        else round(sum(float(getattr(position, "volume", 0.0) or 0.0) for position in positions), 2)
    )
    floating_pnl = account.floating_pnl if account is not None else round(sum(float(p.profit) for p in positions), 2)
    open_risk = (
        account.open_risk_amount
        if account is not None
        else round(_open_risk_amount(positions, config.symbol.contract_size), 2)
    )
    balance = account.balance if account is not None else None
    equity = account.equity if account is not None else None
    risk_budget = (
        round(equity * (config.risk.max_total_open_risk_pct / 100.0), 2)
        if equity is not None
        else None
    )
    available_risk = round(max(risk_budget - open_risk, 0.0), 2) if risk_budget is not None else None
    max_positions = config.risk.max_open_positions
    next_slot_index = min(open_positions, max_positions - 1) if max_positions > 0 else 0
    slot_budgets = list(config.risk.position_risk_budget_pcts)
    next_position_risk_budget_pct = (
        slot_budgets[next_slot_index]
        if next_slot_index < len(slot_budgets)
        else slot_budgets[-1]
        if slot_budgets
        else config.risk.risk_per_trade_pct
    )
    spread_points = round(snapshot.tick.spread / config.symbol.point, 1)
    latest = decision_explanations[0] if decision_explanations else {}
    latest_score = float(latest.get("score") or 0.0)
    spread_by_horizon = [
        {
            "horizon": horizon,
            "spread_points": spread_points,
            "profile_max_spread_points": HORIZON_PROFILES[horizon].max_spread_points,
            "max_spread_points": dynamic_spread_limit_points(
                tick_time=snapshot.tick.time,
                profile_limit=HORIZON_PROFILES[horizon].max_spread_points,
                signal_score=latest_score,
            ).limit,
            "session": dynamic_spread_limit_points(
                tick_time=snapshot.tick.time,
                profile_limit=HORIZON_PROFILES[horizon].max_spread_points,
                signal_score=latest_score,
            ).session,
            "policy": dynamic_spread_limit_points(
                tick_time=snapshot.tick.time,
                profile_limit=HORIZON_PROFILES[horizon].max_spread_points,
                signal_score=latest_score,
            ).reason,
        }
        for horizon in ("SHORT", "LONG")
    ]
    for item in spread_by_horizon:
        item["ok"] = True
        item["would_have_blocked"] = spread_points > item["max_spread_points"]
        item["enforced"] = False
    spread_status = "observed_only"

    latest_reason = str(latest.get("risk_reason") or "")
    block_reason = _current_block_reason(
        latest_reason=latest_reason,
        latest_risk_allowed=latest.get("risk_allowed"),
        available_risk=available_risk,
        open_risk=open_risk,
        risk_budget=risk_budget,
        open_positions=open_positions,
        max_positions=max_positions,
    )

    return {
        "balance": balance,
        "equity": equity,
        "floating_pnl": floating_pnl,
        "open_risk": round(open_risk, 2),
        "risk_budget": risk_budget,
        "risk_budget_pct": config.risk.max_total_open_risk_pct,
        "available_risk": available_risk,
        "risk_per_trade_pct": config.risk.risk_per_trade_pct,
        "min_signal_score": config.risk.min_signal_score,
        "position_risk_budget_pcts": slot_budgets,
        "next_position_risk_budget_pct": min(config.risk.risk_per_trade_pct, next_position_risk_budget_pct),
        "max_daily_loss_pct": config.risk.max_daily_loss_pct,
        "max_floating_loss_pct": config.risk.max_floating_loss_pct,
        "atr_stop_multiplier": config.risk.atr_stop_multiplier,
        "take_profit_r_multiple": config.risk.take_profit_r_multiple,
        "micro_balance_mode": config.risk.micro_balance_mode,
        "micro_balance_stop_distance": config.risk.micro_balance_stop_distance,
        "reduce_lot_on_high_political_risk": config.risk.reduce_lot_on_high_political_risk,
        "block_high_impact_news": config.risk.block_high_impact_news,
        "block_high_political_risk": config.risk.block_high_political_risk,
        "require_protected_positions": config.risk.require_protected_positions,
        "require_demo_account": config.risk.require_demo_account,
        "max_lot_size": config.risk.max_lot_size,
        "open_positions": open_positions,
        "max_positions": max_positions,
        "max_trades_per_day": config.risk.max_trades_per_day,
        "max_trades_per_month": config.risk.max_trades_per_month,
        "available_positions": max(max_positions - open_positions, 0),
        "open_lot_size": round(open_lot_size, 2),
        "max_total_open_lot_size": config.risk.max_total_open_lot_size,
        "available_lot_size": round(max(config.risk.max_total_open_lot_size - open_lot_size, 0.0), 2),
        "positions_without_sl_tp": account.positions_without_sl_tp if account is not None else sum(1 for p in positions if not p.protected),
        "trades_today": account.trades_today if account is not None else None,
        "trades_this_month": account.trades_this_month if account is not None else None,
        "is_demo": account.is_demo if account is not None else None,
        "account_source": "mt5" if account is not None else "positions_fallback",
        "account_error": account_error,
        "spread": snapshot.tick.spread,
        "spread_points": spread_points,
        "spread_status": spread_status,
        "spread_by_horizon": spread_by_horizon,
        "latest_decision_id": latest.get("id"),
        "latest_action": latest.get("action"),
        "latest_risk_allowed": latest.get("risk_allowed"),
        "block_reason": block_reason,
    }


def _current_block_reason(
    *,
    latest_reason: str,
    latest_risk_allowed: Any,
    available_risk: float | None,
    open_risk: float,
    risk_budget: float | None,
    open_positions: int,
    max_positions: int,
) -> str:
    if latest_reason and latest_risk_allowed is False:
        return latest_reason
    if available_risk is not None and available_risk <= 0:
        return f"portfolio risk budget reached: open_risk={open_risk:.2f} limit={risk_budget:.2f}"
    if open_positions >= max_positions:
        return f"max open positions reached: {open_positions}/{max_positions}"
    if latest_reason:
        return latest_reason
    return "no current block in latest decision"


def _backtest_summary() -> dict[str, Any]:
    paths = {
        "combined": Path("artifacts/backtest_report_combined.json"),
        "approved_long": Path("artifacts/backtest_report_approved_long.json"),
        "approved_long_short": Path("artifacts/backtest_report_approved_long_short.json"),
        "short": Path("artifacts/backtest_report_short.json"),
        "day": Path("artifacts/backtest_report_day.json"),
        "long": Path("artifacts/backtest_report_long.json"),
        "walk_forward": Path("artifacts/walk_forward_report.json"),
        "walk_forward_approved_long": Path("artifacts/walk_forward_approved_long.json"),
        "walk_forward_approved_long_short": Path("artifacts/walk_forward_approved_long_short.json"),
    }
    summary: dict[str, Any] = {}
    for name, path in paths.items():
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload["artifact_path"] = str(path)
            payload["artifact_updated_at"] = _file_updated_at(path)
        summary[name] = payload
    summary["data_coverage"] = _price_data_coverage(Path("data/raw/xauusd_prices.csv"))
    return summary


def _file_updated_at(path: Path) -> str | None:
    try:
        return datetime_from_timestamp(path.stat().st_mtime)
    except OSError:
        return None


def datetime_from_timestamp(timestamp: float) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _price_data_coverage(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "source": str(path),
            "price_rows": 0,
            "price_start": None,
            "price_end": None,
            "timeframe": "M15",
        }
    first_time: str | None = None
    last_time: str | None = None
    rows = 0
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                value = row.get("time")
                if not value:
                    continue
                if first_time is None:
                    first_time = value
                last_time = value
                rows += 1
    except OSError:
        rows = 0
        first_time = None
        last_time = None
    return {
        "source": str(path),
        "price_rows": rows,
        "price_start": first_time,
        "price_end": last_time,
        "timeframe": "M15",
    }


def _runtime_status(path: str | Path = "data/runtime/supervisor_status.json") -> dict[str, Any]:
    status_path = Path(path)
    if not status_path.exists():
        return {
            "supervisor_running": False,
            "demo_live": False,
            "effective_live_order_enabled": False,
            "trader_services": {},
        }
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {
            "supervisor_running": False,
            "demo_live": False,
            "effective_live_order_enabled": False,
            "trader_services": {},
        }
    services = payload.get("services", {})
    trader_services = {name: service for name, service in services.items() if name.startswith("trader_")}
    demo_live = bool(payload.get("config", {}).get("demo_live", False))
    real_account_allowed = not load_runtime_app_config().risk.require_demo_account
    supervisor_running = bool(services) and all(service.get("running") for service in services.values())
    traders_running = bool(trader_services) and all(service.get("running") for service in trader_services.values())
    effective_live_order_enabled = demo_live and supervisor_running and traders_running
    supervisor_mode = "real_live" if demo_live and real_account_allowed else "demo_live" if demo_live else "supervised_paper"
    effective_order_mode = (
        "real_mt5"
        if effective_live_order_enabled and real_account_allowed
        else "demo_mt5"
        if effective_live_order_enabled
        else "paper"
    )
    return {
        "api_mode": "paper",
        "supervisor_mode": supervisor_mode,
        "effective_order_mode": effective_order_mode,
        "supervisor_running": supervisor_running,
        "demo_live": demo_live,
        "real_account_allowed": real_account_allowed,
        "effective_live_order_enabled": effective_live_order_enabled,
        "trader_services": trader_services,
    }


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Print live dashboard status for the GOLD trading system.")
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    dashboard = build_dashboard(args.symbol)
    if args.json:
        print(json.dumps(dashboard, indent=2, default=str))
        return
    print(f"symbol={dashboard['symbol']} bid={dashboard['price']['bid']} ask={dashboard['price']['ask']} spread={dashboard['price']['spread']:.2f}")
    print(
        "political="
        f"{dashboard['political']['regime']} pressure={dashboard['political']['safe_haven_pressure']} "
        f"note={dashboard['political']['note']}"
    )
    print(
        "macro="
        f"real_yield={dashboard['macro']['real_yield_trend']} jobs={dashboard['macro']['jobs_surprise']} "
        f"event_now={dashboard['macro']['high_impact_event_now']} event_soon={dashboard['macro']['high_impact_event_soon']}"
    )
    print(f"positions={len(dashboard['positions'])}")
    for position in dashboard["positions"]:
        print(
            f"- ticket={position['ticket']} {position['side']} {position['volume']} "
            f"profit={position['profit']} sl={position['sl']} tp={position['tp']} protected={position['protected']}"
        )
    print(f"upcoming_events={len(dashboard['upcoming_events'])}")
    for event in dashboard["upcoming_events"][:5]:
        print(f"- {event['time']} {event['impact']} {event['event']} forecast={event['forecast']} previous={event['previous']}")
    print(f"latest_outcomes={len(dashboard['latest_outcomes'])}")
    for outcome in dashboard["latest_outcomes"][:5]:
        print(
            f"- decision={outcome['decision_id']} horizon={outcome['horizon_minutes']}m "
            f"action={outcome['action']} move={outcome['move_points']} correct={outcome['direction_correct']}"
        )
    combined = dashboard["backtest_summary"].get("combined")
    if combined:
        print(
            "combined_backtest="
            f"trades={combined['trade_count']} return={combined['return_pct']}% "
            f"dd={combined['max_drawdown_pct']}% expectancy={combined['expectancy_r']} "
            f"horizons={combined['horizon_trade_counts']}"
        )
    approved = dashboard["backtest_summary"].get("approved_long")
    if approved:
        print(
            "approved_long_backtest="
            f"trades={approved['trade_count']} return={approved['return_pct']}% "
            f"dd={approved['max_drawdown_pct']}% expectancy={approved['expectancy_r']}"
        )
    approved_ls = dashboard["backtest_summary"].get("approved_long_short")
    if approved_ls:
        print(
            "approved_long_short_backtest="
            f"trades={approved_ls['trade_count']} return={approved_ls['return_pct']}% "
            f"dd={approved_ls['max_drawdown_pct']}% expectancy={approved_ls['expectancy_r']} "
            f"horizons={approved_ls['horizon_trade_counts']}"
        )


if __name__ == "__main__":
    main()
