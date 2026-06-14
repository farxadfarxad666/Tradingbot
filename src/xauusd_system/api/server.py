from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware

from xauusd_system.api.schemas import (
    AnalyzeRequest,
    BalanceRiskPolicyRequest,
    CalendarImportRequest,
    DataRefreshRequest,
    GoldStrategyLabRequest,
    PoliticalOverrideRequest,
    RiskConfigPatchRequest,
    RiskModeRequest,
)
from xauusd_system.agents.business import business_agent_manifest
from xauusd_system.agents.business.backlog import build_supervisor_backlog
from xauusd_system.agents.business.corrections import build_business_corrections
from xauusd_system.agents.business.dev_prompts import build_business_dev_prompts
from xauusd_system.ai.context import build_ai_memory_context
from xauusd_system.config import (
    AppConfig,
    apply_balance_risk_policy,
    apply_risk_mode,
    balance_risk_policy_catalog,
    load_runtime_app_config,
    load_runtime_risk_mode,
    risk_mode_catalog,
    save_runtime_app_config,
)
from xauusd_system.core.engine import TradingEngine
from xauusd_system.data.fundamental_collector import FundamentalDataCollector
from xauusd_system.data.collector import MT5DataCollector
from xauusd_system.data.economic_calendar import EconomicCalendar, EconomicEvent
from xauusd_system.data.fred_release_calendar import FredReleaseCalendarCollector
from xauusd_system.data.mock_market import MockMarketData
from xauusd_system.data.live_source import LiveDataSource
from xauusd_system.data.political_collector import PoliticalDataCollector
from xauusd_system.dashboard import build_dashboard
from xauusd_system.env import load_env_file
from xauusd_system.journal import TradeJournal
from xauusd_system.models import AccountState, MacroState, PoliticalRegime, PoliticalState, TradingHorizon
from xauusd_system.mt5_deals import sync_mt5_deals
from xauusd_system.research.gold_strategy_lab import build_gold_strategy_blueprint
from xauusd_system.research.indicator_discovery import build_indicator_discovery_report
from xauusd_system.research.mixed_regime_report import build_mixed_regime_report
from xauusd_system.research.agent_cluster_correlation import build_agent_cluster_correlation_report
from xauusd_system.research.auto_optimizer import optimize_live_profile, save_report as save_auto_optimizer_report
from xauusd_system.research.combo_veto_simulator import build_combo_veto_simulator_report
from xauusd_system.research.forward_m1_lab import build_forward_m1_lab_report
from xauusd_system.research.mean_reversion_replay import build_mean_reversion_replay_report
from xauusd_system.research.profit_lab import build_profit_lab_report
from xauusd_system.research.promotion_gate import build_promotion_gate_report
from xauusd_system.research.shadow_tracker import build_shadow_tracker_report
from xauusd_system.research.strategy_lab_v2 import build_strategy_lab_v2_report
from xauusd_system.research.strategy_miner import build_strategy_miner_report
from xauusd_system.runtime_alerts import append_runtime_alert
from xauusd_system.validation_report import build_live_vs_backtest_report

load_env_file()

app = FastAPI(
    title="XAUUSD Trading Agent API",
    version="0.1.0",
    description="API layer for technical, fundamental, and political XAUUSD agents.",
)


# Endpoints that bypass auth even when API_TOKEN is set. These are read-only
# probes used by the supervisor / health checks / scheduled tasks. /health is
# the standard liveness probe; /supervisor/status drives the bootstrap restart
# heartbeat check from supervisor_restart.py.
_AUTH_BYPASS_PATHS = frozenset({"/health"})
_LOCALHOST_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Bearer-token gate for the trading API.

    Behaviour:
      - When ``API_TOKEN`` env is unset the middleware is a no-op. This
        preserves the existing localhost-only dev/single-VM deployment
        where the firewall is the only barrier — turning auth on
        accidentally would lock the operator out of /ui.
      - When ``API_TOKEN`` is set, every request not on the bypass list
        must carry ``Authorization: Bearer <token>``. Requests originating
        from 127.0.0.1 / ::1 / localhost are also let through so the
        local dashboard keeps working without an explicit token. Anyone
        binding the server to 0.0.0.0 or proxying it externally then
        gets the auth wall they expect.
    """

    def __init__(self, app, token: str | None) -> None:
        super().__init__(app)
        self.token = (token or "").strip()

    async def dispatch(self, request: Request, call_next):
        if not self.token:
            return await call_next(request)
        if request.url.path in _AUTH_BYPASS_PATHS:
            return await call_next(request)
        client_host = request.client.host if request.client else ""
        if client_host in _LOCALHOST_HOSTS:
            return await call_next(request)
        auth_header = request.headers.get("authorization", "")
        prefix = "bearer "
        if auth_header.lower().startswith(prefix):
            supplied = auth_header[len(prefix):].strip()
            if supplied == self.token:
                return await call_next(request)
        return JSONResponse(
            {"detail": "unauthorized: bearer token required"},
            status_code=401,
        )


_api_token = os.getenv("API_TOKEN", "").strip()
app.add_middleware(BearerAuthMiddleware, token=_api_token)

_config = load_runtime_app_config()
_political_state: PoliticalState | None = None
_journal = TradeJournal()
MONITOR_STATUS_PATH = Path("data/runtime/data_monitor_status.json")
SUPERVISOR_STATUS_PATH = Path("data/runtime/supervisor_status.json")
POSITION_GUARD_STATUS_PATH = Path("data/runtime/position_guard_status.json")
SUPERVISOR_STALE_SECONDS = 120
MONITOR_STALE_SECONDS = 180
POSITION_GUARD_STALE_SECONDS = 120
POSITION_GUARD_RECENT_CLOSE_SECONDS = 300


def _to_json(value: Any) -> Any:
    return jsonable_encoder(value, custom_encoder={Enum: lambda item: item.value})


def _macro_with_override(base: MacroState, request: AnalyzeRequest) -> MacroState:
    if request.macro is None:
        return base
    patch = request.macro.model_dump(exclude_none=True)
    return replace(base, **patch)


def _snapshot_from_request(request: AnalyzeRequest):
    symbol = request.symbol or _config.symbol.symbol_candidates[0]
    snapshot = (
        LiveDataSource(_config).snapshot(symbol=symbol)
        if request.use_live_data
        else MockMarketData().snapshot(symbol=symbol)
    )
    return replace(
        snapshot,
        macro=_macro_with_override(snapshot.macro, request),
        political=_political_state or snapshot.political,
    )


def _read_supervisor_status() -> dict[str, Any] | None:
    if not SUPERVISOR_STATUS_PATH.exists():
        return None
    try:
        return json.loads(SUPERVISOR_STATUS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _parse_status_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _status_age_seconds(payload: dict[str, Any]) -> float | None:
    updated_at = _parse_status_time(payload.get("updated_at"))
    if updated_at is None:
        return None
    return max((datetime.now(timezone.utc) - updated_at).total_seconds(), 0.0)


def _status_is_fresh(payload: dict[str, Any], max_age_seconds: int) -> bool:
    age = _status_age_seconds(payload)
    return age is not None and age <= max_age_seconds


def _pid_is_running(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    try:
        import ctypes

        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        try:
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False


def _service_running(service: dict[str, Any], *, require_pid: bool = True) -> bool:
    declared_running = bool(service.get("running"))
    if not declared_running:
        return False
    if not require_pid:
        return True
    return _pid_is_running(service.get("pid"))


def _services_with_runtime_state(services: dict[str, Any], *, require_pid: bool = True) -> dict[str, Any]:
    enriched: dict[str, Any] = {}
    for name, service in services.items():
        service_payload = dict(service) if isinstance(service, dict) else {"running": False}
        service_payload["pid_running"] = _pid_is_running(service_payload.get("pid"))
        service_payload["running"] = _service_running(service_payload, require_pid=require_pid)
        enriched[name] = service_payload
    return enriched


def _evaluate(request: AnalyzeRequest):
    snapshot = _snapshot_from_request(request)
    account = AccountState(
        balance=request.balance,
        equity=request.equity,
        daily_realized_pnl=request.daily_realized_pnl,
        floating_pnl=request.floating_pnl,
        open_risk_amount=request.open_risk_amount,
        open_lot_size=request.open_lot_size,
        open_positions=request.open_positions,
        positions_without_sl_tp=request.positions_without_sl_tp,
        trades_today=request.trades_today,
        trades_this_month=request.trades_this_month,
        is_demo=request.is_demo,
    )
    ai_context = request.ai_context
    if request.enable_ai or request.enable_ai_technical or request.enable_ai_fundamental or request.enable_ai_macro_political:
        memory_context = build_ai_memory_context(
            snapshot=snapshot,
            account=account,
            horizon=TradingHorizon(request.trading_horizon),
            journal=_journal,
        )
        ai_context = f"{ai_context}\n\n{memory_context}".strip() if ai_context else memory_context
    result = TradingEngine(_config).evaluate_once(
        snapshot,
        account,
        enable_ai=request.enable_ai,
        enable_ai_technical=request.enable_ai_technical,
        enable_ai_fundamental=request.enable_ai_fundamental,
        enable_ai_macro_political=request.enable_ai_macro_political,
        ai_context=ai_context,
        ai_technical_context=request.ai_technical_context,
        ai_fundamental_context=request.ai_fundamental_context,
        ai_macro_political_context=request.ai_macro_political_context,
        trading_horizon=TradingHorizon(request.trading_horizon),
    )
    return snapshot, result


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/agents/business")
def business_agents() -> dict[str, Any]:
    return _to_json(business_agent_manifest())


@app.get("/agents/keys")
def business_agent_keys() -> dict[str, Any]:
    manifest = business_agent_manifest()
    return {"status": manifest["status"], "keys": manifest["keys"]}


@app.get("/agents/business/corrections")
def business_agent_corrections(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_business_corrections(config=_config, journal=_journal))


@app.get("/agents/business/dev-prompts")
def business_agent_dev_prompts(response: Response, symbol: str = "GOLD") -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(
        build_business_dev_prompts(
            config=_config,
            journal=_journal,
            current_market=_current_market_context(symbol),
        )
    )


@app.get("/agents/business/backlog")
def business_agent_backlog(response: Response, symbol: str = "GOLD") -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(
        build_supervisor_backlog(
            config=_config,
            journal=_journal,
            current_market=_current_market_context(symbol),
        )
    )


@app.get("/status")
def status() -> dict[str, Any]:
    supervisor = _read_supervisor_status()
    supervisor_config = supervisor.get("config", {}) if supervisor else {}
    supervisor_live_execution = bool(supervisor_config.get("demo_live", False))
    supervisor_fresh = _status_is_fresh(supervisor, SUPERVISOR_STALE_SECONDS) if supervisor else False
    services = _services_with_runtime_state(supervisor.get("services", {}) if supervisor else {})
    trader_services = {
        name: service
        for name, service in services.items()
        if name.startswith("trader_")
    }
    traders_running = bool(trader_services) and all(service.get("running") for service in trader_services.values())
    effective_live_order_enabled = supervisor_live_execution and supervisor_fresh and traders_running
    real_account_allowed = True
    api_mode = "paper"
    supervisor_mode = "real_live" if supervisor_live_execution else "supervised_paper"
    effective_order_mode = "real_mt5" if effective_live_order_enabled else "paper"
    return {
        "api_mode": api_mode,
        "supervisor_mode": supervisor_mode,
        "effective_order_mode": effective_order_mode,
        "mode": effective_order_mode,
        "live_trading_enabled": _config.risk.live_trading_enabled,
        "api_live_trading_enabled": _config.risk.live_trading_enabled,
        "supervisor_demo_live": supervisor_live_execution,
        "supervisor_live_execution": supervisor_live_execution,
        "supervisor_status_fresh": supervisor_fresh,
        "effective_live_order_enabled": effective_live_order_enabled,
        "live_orders_enabled": effective_live_order_enabled,
        "real_account_allowed": real_account_allowed,
        "trader_services": _to_json(trader_services),
        "symbol_candidates": list(_config.symbol.symbol_candidates),
        "risk_mode": load_runtime_risk_mode(_config),
        "risk_modes": risk_mode_catalog(),
        "balance_risk_policies": balance_risk_policy_catalog(),
        "risk": _to_json(asdict(_config.risk)),
        "political_override": _to_json(asdict(_political_state)) if _political_state is not None else None,
        "journal_path": str(_journal.path),
    }


@app.get("/status/verdict")
def status_verdict() -> dict[str, Any]:
    """Single merged "can the bot open new live orders RIGHT NOW?" verdict.

    Codex audit P1 + Claude audit: /status today exposes ~10 booleans the
    operator has to mentally AND together. This endpoint produces one
    yes/no and a list of human reasons, sourced from supervisor +
    monitor + profit lab + open risk state.
    """
    supervisor = _read_supervisor_status()
    supervisor_config = supervisor.get("config", {}) if supervisor else {}
    supervisor_live_execution = bool(supervisor_config.get("demo_live", False))
    supervisor_fresh = _status_is_fresh(supervisor, SUPERVISOR_STALE_SECONDS) if supervisor else False
    services = _services_with_runtime_state(supervisor.get("services", {}) if supervisor else {})
    trader_services = {n: s for n, s in services.items() if n.startswith("trader_")}
    traders_running = bool(trader_services) and all(s.get("running") for s in trader_services.values())
    monitor_running = bool(services.get("data_monitor", {}).get("running"))
    api_running = bool(services.get("api", {}).get("running"))

    monitor_payload: dict[str, Any] = {}
    if MONITOR_STATUS_PATH.exists():
        try:
            monitor_payload = json.loads(MONITOR_STATUS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            monitor_payload = {}
    monitor_fresh = _status_is_fresh(monitor_payload, MONITOR_STALE_SECONDS) if monitor_payload else False

    position_guard_payload: dict[str, Any] = {}
    if POSITION_GUARD_STATUS_PATH.exists():
        try:
            position_guard_payload = json.loads(POSITION_GUARD_STATUS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            position_guard_payload = {}
    position_guard_fresh = (
        _status_is_fresh(position_guard_payload, POSITION_GUARD_STALE_SECONDS)
        if position_guard_payload
        else False
    )
    pg_state = (position_guard_payload.get("state") or {}) if isinstance(position_guard_payload, dict) else {}
    pg_recent_close_seconds: float | None = None
    pg_last_close = pg_state.get("last_close") if isinstance(pg_state, dict) else None
    if isinstance(pg_last_close, dict):
        try:
            ts = datetime.fromisoformat(str(pg_last_close.get("at") or "").replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            pg_recent_close_seconds = max((datetime.now(timezone.utc) - ts).total_seconds(), 0.0)
        except (ValueError, TypeError):
            pg_recent_close_seconds = None
    pg_closes_today = int(pg_state.get("closes_today") or 0) if isinstance(pg_state, dict) else 0
    pg_threshold_usd = float(pg_state.get("last_threshold_usd") or 0.0) if isinstance(pg_state, dict) else 0.0
    pg_last_error = pg_state.get("last_error") if isinstance(pg_state, dict) else None

    profit_lab_state = {"present": False, "promote_count": 0, "stale": True, "age_hours": None}
    pl_path = Path("artifacts/profit_lab.json")
    if pl_path.exists():
        try:
            pl_payload = json.loads(pl_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pl_payload = {}
        profit_lab_state["present"] = True
        profit_lab_state["promote_count"] = int(pl_payload.get("promote_count") or 0)
        generated_at = pl_payload.get("generated_at")
        if isinstance(generated_at, str):
            try:
                ts = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                age_h = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
                profit_lab_state["age_hours"] = round(age_h, 1)
                max_age = float(_config.risk.profit_lab_max_age_hours or 0)
                profit_lab_state["stale"] = bool(max_age > 0 and age_h > max_age)
            except ValueError:
                pass

    effective_live_order_enabled = supervisor_live_execution and supervisor_fresh and traders_running

    blockers: list[str] = []
    warnings: list[str] = []
    degraded: list[str] = []

    if not supervisor:
        blockers.append("supervisor status file missing")
    elif not supervisor_fresh:
        blockers.append("supervisor heartbeat stale (>2 min)")
    if not supervisor_live_execution:
        blockers.append("supervisor not started with --live-execution (paper mode)")
    if not traders_running:
        blockers.append("one or more trader processes not running")
    if not api_running:
        warnings.append("api process not flagged running in supervisor status")
    if not monitor_running or not monitor_fresh:
        blockers.append("data_monitor heartbeat stale or service down")

    # Position guard health (C4): emergency-close watchdog. Degraded if the
    # heartbeat is stale, or if it has fired recently — both are signals the
    # operator should investigate even though they do not block new orders.
    pg_service = services.get("position_guard")
    pg_service_running = bool(pg_service.get("running")) if isinstance(pg_service, dict) else False
    if pg_service is None:
        degraded.append("position_guard service not registered in supervisor (legacy build)")
    elif not pg_service_running:
        degraded.append("position_guard process not running")
    elif not position_guard_fresh:
        degraded.append("position_guard heartbeat stale (>2 min)")
    if pg_last_error:
        degraded.append(f"position_guard last error: {pg_last_error}")
    if pg_recent_close_seconds is not None and pg_recent_close_seconds <= POSITION_GUARD_RECENT_CLOSE_SECONDS:
        degraded.append(
            f"position_guard fired emergency close {int(pg_recent_close_seconds)}s ago "
            f"(threshold={pg_threshold_usd:.0f} USD, ticket={pg_last_close.get('ticket') if isinstance(pg_last_close, dict) else '?'})"
        )
    if pg_closes_today > 0 and pg_recent_close_seconds is not None and pg_recent_close_seconds > POSITION_GUARD_RECENT_CLOSE_SECONDS:
        degraded.append(f"position_guard closed {pg_closes_today} position(s) earlier today")

    if bool(_config.risk.require_profit_lab_promotion):
        if not profit_lab_state["present"]:
            blockers.append("require_profit_lab_promotion=true but artifact missing")
        elif profit_lab_state["stale"]:
            blockers.append(
                f"profit lab report stale (age={profit_lab_state['age_hours']}h > "
                f"max={_config.risk.profit_lab_max_age_hours}h)"
            )
        elif profit_lab_state["promote_count"] <= 0:
            blockers.append("require_profit_lab_promotion=true but promote_count=0")

    # Setup identity state — quick sample of last 200 decisions to surface
    # whether the supervisor is running Codex's setup_identity-aware
    # aggregator + promotion_gate summary.
    setup_state = {
        "decisions_with_setup_identity": 0,
        "distinct_setups": 0,
        "sample_size": 0,
        "supervisor_picked_up_setup_identity": False,
        "promoted_count": 0,
        "shadow_count": 0,
        "candidate_count": 0,
        "rejected_count": 0,
        "quarantined_count": 0,
        "live_allowed_count": 0,
    }
    try:
        import sqlite3 as _sqlite3
        with _journal._connect() as conn:
            if _journal.backend == "sqlite":
                conn.row_factory = _sqlite3.Row
            sample_rows = conn.execute(
                "SELECT payload_json FROM decisions WHERE instance_id = ? "
                "ORDER BY id DESC LIMIT 200",
                (_journal.instance_id,),
            ).fetchall()
        setups_seen: set[str] = set()
        tagged = 0
        for raw in sample_rows:
            row = dict(raw)
            pj = row.get("payload_json")
            try:
                payload = json.loads(pj) if pj else {}
            except (json.JSONDecodeError, TypeError):
                continue
            forecast = (payload.get("signal", {}) or {}).get("forecast") or {}
            identity = forecast.get("setup_identity")
            if isinstance(identity, dict):
                sid = identity.get("setup_id")
                if sid:
                    tagged += 1
                    setups_seen.add(sid)
        setup_state.update({
            "decisions_with_setup_identity": tagged,
            "distinct_setups": len(setups_seen),
            "sample_size": len(sample_rows),
            "supervisor_picked_up_setup_identity": tagged > 0,
        })
    except Exception:
        pass
    try:
        gate_path = Path("artifacts/promotion_gate.json")
        if gate_path.exists():
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
        else:
            gate = build_promotion_gate_report()
        summary = gate.get("summary") or {}
        for key in ("promoted_count", "shadow_count", "candidate_count",
                    "rejected_count", "quarantined_count", "live_allowed_count"):
            value = summary.get(key)
            if value is not None:
                setup_state[key] = int(value)
    except Exception:
        pass

    can_open = effective_live_order_enabled and not blockers

    posture = "trading_with_caps" if not _config.risk.require_profit_lab_promotion else "fail_closed_until_proof"

    return {
        "can_open_live_orders_now": can_open,
        "posture": posture,
        "blockers": blockers,
        "warnings": warnings,
        "degraded": degraded,
        "instance_id": getattr(_journal, "instance_id", "local"),
        "summary": (
            "READY: bot can open new live orders" if can_open
            else "BLOCKED: " + (blockers[0] if blockers else "unknown")
        ),
        "components": {
            "supervisor_running_fresh": supervisor_fresh,
            "supervisor_live_execution": supervisor_live_execution,
            "traders_running": traders_running,
            "data_monitor_fresh": monitor_fresh,
            "position_guard": {
                "fresh": position_guard_fresh,
                "running": pg_service_running,
                "closes_today": pg_closes_today,
                "threshold_usd": pg_threshold_usd,
                "last_close_seconds_ago": (
                    None if pg_recent_close_seconds is None else int(pg_recent_close_seconds)
                ),
                "last_error": pg_last_error,
            },
            "profit_lab": profit_lab_state,
            "require_profit_lab_promotion": bool(_config.risk.require_profit_lab_promotion),
            "setup_identity": setup_state,
        },
        "active_caps": {
            "min_signal_score": _config.risk.min_signal_score,
            "live_min_signal_score": getattr(_config.risk, "live_min_signal_score", None),
            "max_single_loss_usd": getattr(_config.risk, "max_single_loss_usd", 0.0),
            "max_losing_positions_per_day": getattr(_config.risk, "max_losing_positions_per_day", 0),
            "min_direction_agreement": getattr(_config.risk, "min_direction_agreement", 0),
            "max_lot_size": _config.risk.max_lot_size,
            "max_total_open_lot_size": _config.risk.max_total_open_lot_size,
        },
    }


@app.get("/research/setups")
def research_setups(limit: int = 2000) -> dict[str, Any]:
    """Aggregate setup_identity occurrences + merge promotion_gate statuses.

    Codex 17:04 P0 #1 (setup_id) + Claude P4 #8 ownership: read every
    decision's `payload.signal.forecast.setup_identity`, group by
    setup_id, compute occurrence count + last_seen + outcomes. For each
    setup_id, look up Codex's promotion_gate verdict (status, risk_tier,
    rationale) and merge it in. When the gate has not seen the setup,
    status defaults to 'candidate'. Read-only.
    """
    # Pull the latest promotion_gate report once for the join.
    gate_by_setup: dict[str, dict[str, Any]] = {}
    try:
        gate_report = build_promotion_gate_report()
        for row in gate_report.get("setups", []) or []:
            sid = row.get("setup_id")
            if sid:
                gate_by_setup[sid] = row
    except Exception:
        pass
    import sqlite3 as _sqlite3
    try:
        with _journal._connect() as conn:
            if _journal.backend == "sqlite":
                conn.row_factory = _sqlite3.Row
            decision_rows = conn.execute(
                "SELECT id, created_at, action, score, payload_json "
                "FROM decisions ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            outcome_rows = conn.execute(
                "SELECT decision_id, net_pnl, outcome FROM trade_outcomes"
            ).fetchall()
        outcomes_by_decision: dict[int, list[tuple[float, str]]] = {}
        for raw in outcome_rows:
            r = dict(raw)
            did = r.get("decision_id")
            if did is None: continue
            outcomes_by_decision.setdefault(int(did), []).append(
                (float(r.get("net_pnl") or 0.0), str(r.get("outcome") or ""))
            )
    except Exception as exc:  # noqa: BLE001
        return {"error": f"query_failed:{type(exc).__name__}", "detail": str(exc)}

    by_setup: dict[str, dict[str, Any]] = {}
    decisions_with_setup = 0
    for raw in decision_rows:
        r = dict(raw)
        did = r["id"]
        created_at = r["created_at"]
        action = r["action"]
        score = r["score"]
        payload_json = r.get("payload_json")
        try:
            p = json.loads(payload_json) if payload_json else {}
        except (json.JSONDecodeError, TypeError):
            continue
        forecast = (p.get("signal", {}) or {}).get("forecast") or {}
        identity = forecast.get("setup_identity")
        if not isinstance(identity, dict):
            continue
        sid = identity.get("setup_id")
        if not sid:
            continue
        decisions_with_setup += 1
        slot = by_setup.setdefault(sid, {
            "setup_id": sid,
            "first_seen": created_at,
            "last_seen": created_at,
            "decisions": 0,
            "accepted": 0,
            "outcomes": 0,
            "wins": 0,
            "losses": 0,
            "pnl_sum": 0.0,
            "score_sum": 0.0,
            "setup_key": identity.get("setup_key") or {},
        })
        slot["decisions"] += 1
        slot["score_sum"] += abs(float(score or 0))
        if created_at > slot["last_seen"]:
            slot["last_seen"] = created_at
        if created_at < slot["first_seen"]:
            slot["first_seen"] = created_at
        outs = outcomes_by_decision.get(int(did)) or []
        for pnl, _outcome in outs:
            slot["outcomes"] += 1
            slot["pnl_sum"] += pnl
            if pnl > 0: slot["wins"] += 1
            elif pnl < 0: slot["losses"] += 1

    def _summarize(slot):
        n = slot["decisions"]
        decided = slot["wins"] + slot["losses"]
        sid = slot["setup_id"]
        gate_row = gate_by_setup.get(sid) or {}
        return {
            "setup_id": sid,
            "setup_key": slot["setup_key"],
            "first_seen": slot["first_seen"],
            "last_seen": slot["last_seen"],
            "decisions": n,
            "outcomes": slot["outcomes"],
            "wins": slot["wins"],
            "losses": slot["losses"],
            "winrate_pct": round(100.0 * slot["wins"] / decided, 2) if decided else None,
            "avg_score": round(slot["score_sum"] / n, 2) if n else None,
            "net_pnl": round(slot["pnl_sum"], 2),
            "status": gate_row.get("status", "candidate"),
            "risk_tier": gate_row.get("risk_tier"),
            "rationale": gate_row.get("rationale"),
        }

    setups = sorted(
        [_summarize(s) for s in by_setup.values()],
        key=lambda x: (x["outcomes"], x["decisions"]),
        reverse=True,
    )
    status_counts: dict[str, int] = {}
    for s in setups:
        status_counts[s["status"]] = status_counts.get(s["status"], 0) + 1
    return {
        "decisions_scanned": len(decision_rows),
        "decisions_with_setup_identity": decisions_with_setup,
        "distinct_setups": len(setups),
        "status_counts": status_counts,
        "promotion_gate_setup_count": len(gate_by_setup),
        "setups": setups,
        "note": (
            "Aggregates setup_identity payloads from decisions and merges Codex's "
            "promotion_gate verdict per setup_id. status defaults to 'candidate' when "
            "the gate has not yet seen the setup. Restart supervisor if "
            "decisions_with_setup_identity=0 to pick up the setup_identity-aware aggregator."
        ),
    }


@app.get("/research/cost-benchmark")
def research_cost_benchmark(limit: int = 1000) -> dict[str, Any]:
    """Per-trade realized cost report — XM-vs-ECN comparison preparation.

    Codex 17:04 P4 #9: "не принимать внешние broker claims как доказательство".
    Computes realized spread + commission + swap per trade from our own
    journal (decisions.spread_at_send + trade_outcomes.commission/swap/pnl)
    so a parallel ECN demo can be compared like-for-like. Read-only.
    """
    import sqlite3 as _sqlite3
    contract_size = float(_config.symbol.contract_size or 100.0)
    try:
        with _journal._connect() as conn:
            if _journal.backend == "sqlite":
                conn.row_factory = _sqlite3.Row
            rows = conn.execute(
                """SELECT t.action, t.net_pnl, t.pnl, t.commission, t.swap, t.volume,
                           t.entry_time, t.outcome,
                           d.score, d.spread_at_send, d.spread, d.payload_json
                    FROM trade_outcomes t
                    LEFT JOIN decisions d ON d.id = t.decision_id
                    ORDER BY t.recorded_at DESC
                    LIMIT ?""",
                (int(limit),),
            ).fetchall()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"query_failed:{type(exc).__name__}", "detail": str(exc)}

    def _session_bucket(entry_time):
        try:
            ts = datetime.fromisoformat(str(entry_time).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return "unknown"
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        h = ts.hour
        if 0 <= h < 7: return "asia"
        if 7 <= h < 12: return "london"
        if 12 <= h < 17: return "ny_overlap"
        if 17 <= h < 21: return "ny_late"
        return "off_hours"

    def _score_bucket(score):
        try:
            s = abs(float(score))
        except (TypeError, ValueError):
            return "unknown"
        if s < 70: return "<70"
        if s < 80: return "70-79"
        if s < 90: return "80-89"
        return ">=90"

    def _regime(payload_json):
        if not payload_json:
            return "unknown"
        try:
            p = json.loads(payload_json)
        except (json.JSONDecodeError, TypeError):
            return "unknown"
        sig = p.get("signal", {}) if isinstance(p, dict) else {}
        for d in sig.get("agent_decisions", []) or []:
            if isinstance(d, dict) and d.get("agent") == "gold_regime":
                meta = d.get("metadata") or {}
                if isinstance(meta.get("regime"), str):
                    return meta["regime"]
        return "unknown"

    def _empty_slot() -> dict[str, Any]:
        return {
            "trades": 0,
            "spread_cost_sum": 0.0,
            "commission_sum": 0.0,
            "swap_sum": 0.0,
            "gross_pnl_sum": 0.0,
            "net_pnl_sum": 0.0,
            "spread_at_send_sum": 0.0,
            "volume_sum": 0.0,
        }

    def _summarize(slot: dict[str, Any]) -> dict[str, Any]:
        n = slot["trades"]
        total_cost = slot["spread_cost_sum"] + abs(slot["commission_sum"]) + abs(slot["swap_sum"])
        return {
            "trades": n,
            "spread_cost": round(slot["spread_cost_sum"], 2),
            "commission": round(slot["commission_sum"], 2),
            "swap": round(slot["swap_sum"], 2),
            "total_cost": round(total_cost, 2),
            "avg_cost_per_trade": round(total_cost / n, 3) if n else None,
            "avg_spread_at_send": round(slot["spread_at_send_sum"] / n, 5) if n else None,
            "avg_volume": round(slot["volume_sum"] / n, 3) if n else None,
            "net_pnl": round(slot["net_pnl_sum"], 2),
            "gross_pnl": round(slot["gross_pnl_sum"], 2),
            "cost_drag_pct_of_gross": (
                round(100.0 * (slot["spread_cost_sum"] + abs(slot["commission_sum"])) /
                      abs(slot["gross_pnl_sum"]), 2)
                if abs(slot["gross_pnl_sum"]) > 0 else None
            ),
        }

    buckets = {
        "all": _empty_slot(),
        "by_session": {},
        "by_direction": {},
        "by_regime": {},
        "by_score_bucket": {},
    }
    for raw_row in rows:
        r = dict(raw_row)
        action = r.get("action")
        net_pnl = r.get("net_pnl")
        gross_pnl = r.get("pnl")
        comm = r.get("commission")
        swap = r.get("swap")
        volume = r.get("volume")
        entry_time = r.get("entry_time")
        score = r.get("score")
        spread_send = r.get("spread_at_send")
        spread_dec = r.get("spread")
        payload = r.get("payload_json")
        spread = float(spread_send if spread_send is not None else spread_dec or 0.0)
        vol = float(volume or 0)
        spread_cost = spread * vol * contract_size
        c = float(comm or 0.0)
        sw = float(swap or 0.0)
        net = float(net_pnl or 0.0)
        gross = float(gross_pnl or 0.0)

        def _add(slot):
            slot["trades"] += 1
            slot["spread_cost_sum"] += spread_cost
            slot["commission_sum"] += c
            slot["swap_sum"] += sw
            slot["gross_pnl_sum"] += gross
            slot["net_pnl_sum"] += net
            slot["spread_at_send_sum"] += spread
            slot["volume_sum"] += vol

        _add(buckets["all"])
        for slice_name, key in (
            ("by_session", _session_bucket(entry_time)),
            ("by_direction", str(action or "UNK")),
            ("by_regime", _regime(payload)),
            ("by_score_bucket", _score_bucket(score)),
        ):
            slot = buckets[slice_name].setdefault(key, _empty_slot())
            _add(slot)

    def _sorted(d):
        return sorted(
            [{"key": k, **_summarize(v)} for k, v in d.items()],
            key=lambda x: x["trades"], reverse=True,
        )

    return {
        "sample_trades": len(rows),
        "contract_size_oz": contract_size,
        "all": _summarize(buckets["all"]),
        "by_session": _sorted(buckets["by_session"]),
        "by_direction": _sorted(buckets["by_direction"]),
        "by_regime": _sorted(buckets["by_regime"]),
        "by_score_bucket": _sorted(buckets["by_score_bucket"]),
        "note": (
            "Local realized-cost benchmark per trade. spread_cost = spread × volume × contract_size. "
            "Use against the same fields from a parallel ECN demo to validate broker-switch "
            "claim without taking vendor benchmarks as proof (Codex 17:04 P4 #9)."
        ),
    }


@app.get("/research/performance-breakdown")
def research_performance_breakdown(limit: int = 1000) -> dict[str, Any]:
    """Decompose closed trade performance by condition.

    Round-3 audit #1 / diagnostic: we know overall WR = ~40%, but we don't
    know WHERE the losses concentrate (mixed regime? Asia session? BUY vs
    SELL? high-score signals failing?). This endpoint pivots `trade_outcomes`
    against `decisions.payload_json` (for gold_regime) and computes WR + avg
    net_pnl per condition slice. Read-only.
    """
    import sqlite3 as _sqlite3

    breakdown: dict[str, list[dict[str, Any]]] = {
        "by_direction": [],
        "by_session": [],
        "by_regime": [],
        "by_score_bucket": [],
        "by_exit_reason": [],
    }
    try:
        with _journal._connect() as conn:
            if _journal.backend == "sqlite":
                conn.row_factory = _sqlite3.Row
            rows = conn.execute(
                """SELECT t.action, t.net_pnl, t.outcome, t.exit_reason, t.entry_time,
                           d.score, d.payload_json
                    FROM trade_outcomes t
                    LEFT JOIN decisions d ON d.id = t.decision_id
                    ORDER BY t.recorded_at DESC
                    LIMIT ?""",
                (int(limit),),
            ).fetchall()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"query_failed:{type(exc).__name__}", "detail": str(exc)}

    def _bucket() -> dict[str, Any]:
        return {"trades": 0, "wins": 0, "losses": 0, "pnl_sum": 0.0}

    def _summarize(name: str, b: dict[str, Any]) -> dict[str, Any]:
        n = b["trades"]
        decided = b["wins"] + b["losses"]
        return {
            "key": name,
            "trades": n,
            "wins": b["wins"],
            "losses": b["losses"],
            "winrate_pct": round(100.0 * b["wins"] / decided, 2) if decided else None,
            "net_pnl": round(b["pnl_sum"], 2),
            "avg_pnl": round(b["pnl_sum"] / n, 3) if n else None,
        }

    def _session_bucket(entry_time: str) -> str:
        try:
            ts = datetime.fromisoformat(str(entry_time).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return "unknown"
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        hour = ts.hour
        if 0 <= hour < 7:
            return "asia"
        if 7 <= hour < 12:
            return "london"
        if 12 <= hour < 17:
            return "ny_overlap"
        if 17 <= hour < 21:
            return "ny_late"
        return "off_hours"

    def _score_bucket(score: Any) -> str:
        try:
            s = abs(float(score))
        except (TypeError, ValueError):
            return "unknown"
        if s < 70:
            return "<70"
        if s < 80:
            return "70-79"
        if s < 90:
            return "80-89"
        return ">=90"

    def _regime(payload_json: Any) -> str:
        if not payload_json:
            return "unknown"
        try:
            p = json.loads(payload_json)
        except (json.JSONDecodeError, TypeError):
            return "unknown"
        sig = p.get("signal", {}) if isinstance(p, dict) else {}
        for d in sig.get("agent_decisions", []) or []:
            if isinstance(d, dict) and d.get("agent") == "gold_regime":
                meta = d.get("metadata") or {}
                regime = meta.get("regime")
                if isinstance(regime, str):
                    return regime
        return "unknown"

    buckets: dict[str, dict[str, dict[str, Any]]] = {
        "by_direction": {},
        "by_session": {},
        "by_regime": {},
        "by_score_bucket": {},
        "by_exit_reason": {},
    }

    for raw_row in rows:
        r = dict(raw_row)
        action = r.get("action")
        net_pnl = r.get("net_pnl")
        outcome = r.get("outcome")
        exit_reason = r.get("exit_reason")
        entry_time = r.get("entry_time")
        score = r.get("score")
        payload_json = r.get("payload_json")
        pnl = float(net_pnl or 0.0)
        win = pnl > 0
        loss = pnl < 0
        keys = {
            "by_direction": str(action or "UNK"),
            "by_session": _session_bucket(entry_time),
            "by_regime": _regime(payload_json),
            "by_score_bucket": _score_bucket(score),
            "by_exit_reason": str(exit_reason or "unknown"),
        }
        for slice_name, key in keys.items():
            slot = buckets[slice_name].setdefault(key, _bucket())
            slot["trades"] += 1
            slot["pnl_sum"] += pnl
            if win:
                slot["wins"] += 1
            elif loss:
                slot["losses"] += 1

    for slice_name in breakdown:
        items = [_summarize(k, b) for k, b in buckets[slice_name].items()]
        items.sort(key=lambda x: x["trades"], reverse=True)
        breakdown[slice_name] = items

    return {
        "sample": len(rows),
        "limit": limit,
        "breakdown": breakdown,
        "note": (
            "Pivot of trade_outcomes (closed bot trades) against decisions.payload_json "
            "for gold_regime tagging. Slices: direction, session bucket (Asia/London/NY/overlap), "
            "gold_regime, score bucket, exit_reason. Use to identify which conditions concentrate "
            "losses so subsequent gates can target them."
        ),
    }


@app.get("/research/ai-ab")
def research_ai_ab(limit: int = 2000) -> dict[str, Any]:
    """A/B compare decisions where AI agents had weight vs where they didn't.

    Buckets the last `limit` journal decisions into AI-weighted (≥1 ai_* agent
    contributed score, i.e. provider=openai AND not disabled) vs AI-silent
    (all ai_* agents zero-weight). For each bucket reports: accepted-trade
    count, accepted-rate, average score magnitude, and — when outcomes exist
    — closed-position winrate and avg PnL. Lets the operator answer "is the
    LLM input actually helping or just adding noise + $$?"
    """
    decisions = []
    try:
        import sqlite3 as _sqlite3
        with _journal._connect() as conn:
            if _journal.backend == "sqlite":
                conn.row_factory = _sqlite3.Row
            rows = conn.execute(
                "SELECT id, score, execution_accepted, payload_json FROM decisions "
                "ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        for row in rows:
            row_dict = dict(row)
            try:
                payload = json.loads(row_dict["payload_json"]) if row_dict.get("payload_json") else {}
            except (json.JSONDecodeError, TypeError):
                payload = {}
            decisions.append({
                "id": row_dict["id"],
                "score": row_dict["score"],
                "execution_accepted": row_dict["execution_accepted"],
                "payload": payload,
            })
    except Exception:
        decisions = []

    outcomes_by_decision: dict[int, dict[str, Any]] = {}
    try:
        # Some journals expose outcomes; bind defensively.
        raw_outcomes = _journal.latest_outcomes(limit=limit) if hasattr(_journal, "latest_outcomes") else []
        for row in raw_outcomes or []:
            did = row.get("decision_id") if isinstance(row, dict) else None
            if did is not None:
                outcomes_by_decision[int(did)] = row
    except Exception:
        outcomes_by_decision = {}

    def _bucket_init() -> dict[str, Any]:
        return {
            "decisions": 0,
            "accepted": 0,
            "score_sum": 0.0,
            "outcomes": 0,
            "wins": 0,
            "losses": 0,
            "pnl_sum": 0.0,
        }

    buckets = {"ai_weighted": _bucket_init(), "ai_silent": _bucket_init()}

    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        payload = decision.get("payload") or {}
        signal = payload.get("signal", {}) if isinstance(payload, dict) else {}
        agent_decisions = signal.get("agent_decisions", []) if isinstance(signal, dict) else []
        ai_active = False
        for ad in agent_decisions:
            if not isinstance(ad, dict):
                continue
            agent_name = str(ad.get("agent", ""))
            if not agent_name.startswith("ai_"):
                continue
            meta = ad.get("metadata") or {}
            if isinstance(meta, dict) and meta.get("provider") == "openai":
                ai_active = True
                break
        bucket = buckets["ai_weighted"] if ai_active else buckets["ai_silent"]
        bucket["decisions"] += 1
        bucket["score_sum"] += abs(float(decision.get("score") or 0.0))
        if decision.get("execution_accepted"):
            bucket["accepted"] += 1
        did = decision.get("id")
        if did is not None:
            outcome = outcomes_by_decision.get(int(did))
            if isinstance(outcome, dict):
                pnl = outcome.get("pnl_points") or outcome.get("pnl")
                if pnl is not None:
                    bucket["outcomes"] += 1
                    bucket["pnl_sum"] += float(pnl)
                    if float(pnl) > 0:
                        bucket["wins"] += 1
                    else:
                        bucket["losses"] += 1

    def _summarize(b: dict[str, Any]) -> dict[str, Any]:
        decisions_n = b["decisions"]
        outcomes_n = b["outcomes"]
        return {
            "decisions": decisions_n,
            "accepted": b["accepted"],
            "accepted_rate_pct": round(100.0 * b["accepted"] / decisions_n, 2) if decisions_n else 0.0,
            "avg_abs_score": round(b["score_sum"] / decisions_n, 2) if decisions_n else 0.0,
            "outcomes": outcomes_n,
            "wins": b["wins"],
            "losses": b["losses"],
            "winrate_pct": round(100.0 * b["wins"] / outcomes_n, 2) if outcomes_n else None,
            "avg_pnl_points": round(b["pnl_sum"] / outcomes_n, 3) if outcomes_n else None,
        }

    summary = {name: _summarize(b) for name, b in buckets.items()}
    verdict = "insufficient_data"
    wr_ai = summary["ai_weighted"]["winrate_pct"]
    wr_no = summary["ai_silent"]["winrate_pct"]
    if wr_ai is not None and wr_no is not None and min(summary["ai_weighted"]["outcomes"], summary["ai_silent"]["outcomes"]) >= 20:
        if wr_ai - wr_no >= 3.0:
            verdict = "ai_adds_value"
        elif wr_no - wr_ai >= 3.0:
            verdict = "ai_hurts"
        else:
            verdict = "ai_neutral"

    return {
        "limit": limit,
        "sampled_decisions": sum(b["decisions"] for b in buckets.values()),
        "buckets": summary,
        "verdict": verdict,
        "note": (
            "Compares decisions where any ai_* agent provider was 'openai' (active LLM input) "
            "against decisions where all ai_* agents were silent/disabled. "
            "Need ≥20 outcomes per bucket for a directional verdict."
        ),
    }


def _current_market_context(symbol: str) -> dict[str, Any]:
    try:
        snapshot = LiveDataSource(_config).snapshot(symbol=symbol)
    except Exception as exc:
        return {"symbol": symbol, "error": type(exc).__name__, "message": str(exc)}
    return {
        "symbol": snapshot.symbol,
        "price": round(snapshot.tick.mid, 2),
        "spread": round(snapshot.tick.spread, 5),
        "spread_policy": "observability_only_not_trade_gate",
        "macro_event_now": snapshot.macro.high_impact_event_now,
        "macro_event_soon": snapshot.macro.high_impact_event_soon,
        "political_regime": snapshot.political.regime.value,
        "safe_haven_pressure": snapshot.political.safe_haven_pressure,
    }


@app.get("/data-monitor/status")
def data_monitor_status() -> dict[str, Any]:
    if not MONITOR_STATUS_PATH.exists():
        return {"running": False, "status_path": str(MONITOR_STATUS_PATH), "message": "status file not found"}
    try:
        payload = json.loads(MONITOR_STATUS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"invalid monitor status JSON: {exc}") from exc
    fresh = _status_is_fresh(payload, MONITOR_STALE_SECONDS)
    supervisor = _read_supervisor_status()
    services = _services_with_runtime_state(supervisor.get("services", {}) if supervisor else {})
    monitor_service = services.get("data_monitor", {})
    running = fresh and (bool(monitor_service.get("running")) if supervisor else True)
    return {
        "running": running,
        "fresh": fresh,
        "age_seconds": _status_age_seconds(payload),
        "process": _to_json(monitor_service) if monitor_service else None,
        "status_path": str(MONITOR_STATUS_PATH),
        **payload,
    }


@app.get("/supervisor/status")
def supervisor_status() -> dict[str, Any]:
    payload = _read_supervisor_status()
    if payload is None:
        return {"running": False, "status_path": str(SUPERVISOR_STATUS_PATH), "message": "status file not found"}
    fresh = _status_is_fresh(payload, SUPERVISOR_STALE_SECONDS)
    services = _services_with_runtime_state(payload.get("services", {}))
    all_running = fresh and bool(services) and all(service.get("running") for service in services.values())
    enriched = dict(payload)
    enriched["services"] = services
    return {
        "running": all_running,
        "fresh": fresh,
        "age_seconds": _status_age_seconds(payload),
        "status_path": str(SUPERVISOR_STATUS_PATH),
        **enriched,
    }


@app.post("/supervisor/restart", status_code=202)
def supervisor_restart() -> dict[str, Any]:
    """Spawn the out-of-process restart bootstrap.

    Returns 202 immediately. The bootstrap kills the current supervisor +
    children, then respawns the supervisor using the CLI args captured in
    `data/runtime/supervisor_status.json`. The dashboard reconnects on its
    own once the new API process is up.
    """
    import subprocess
    import sys as _sys

    detached = 0
    if os.name == "nt":
        detached = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED + NEW_GROUP + NO_WINDOW
    log_dir = Path("data/runtime/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout = (log_dir / "supervisor_restart.out.log").open("a", encoding="utf-8")
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    src = str(Path("src").resolve())
    env["PYTHONPATH"] = src if not env.get("PYTHONPATH") else os.pathsep.join([src, env["PYTHONPATH"]])
    # Pin to the project venv interpreter so a restart served by a system-Python
    # API process cannot spawn a second supervisor under a different interpreter.
    _venv = Path.cwd() / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    _py = str(_venv) if _venv.exists() else _sys.executable
    try:
        process = subprocess.Popen(
            [_py, "-m", "xauusd_system.supervisor_restart", "--delay-seconds", "2"],
            cwd=str(Path.cwd()),
            env=env,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            creationflags=detached,
            close_fds=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"failed to spawn restart bootstrap: {exc}")
    append_runtime_alert(
        "supervisor_restart_requested",
        "Bot restart triggered from dashboard",
        severity="warn",
        bootstrap_pid=process.pid,
    )
    return {
        "status": "restart_scheduled",
        "bootstrap_pid": process.pid,
        "message": "Supervisor + services will be killed and respawned in ~2 seconds.",
    }


@app.get("/dashboard")
def dashboard(response: Response, symbol: str = "GOLD", full: bool = False) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    if full:
        return _to_json(build_dashboard(symbol, include_heavy=True))
    return _to_json(build_dashboard(symbol))


@app.get("/forecast")
def forecast_direction(
    response: Response,
    symbol: str = "GOLD",
    horizons: str = "15,60,240,1440",
    lookback_days: int = 30,
    min_samples: int = 30,
) -> dict[str, Any]:
    """Multi-horizon P(direction) for the current composite signal.

    Aggregates each agent's current bias weighted by the agent's historical
    hit rate at the requested horizon (from journal outcomes). Pure
    interpretability — does not change live action."""
    response.headers["Cache-Control"] = "no-store"
    from xauusd_system.core.engine import TradingEngine
    from xauusd_system.data.live_source import LiveDataSource
    from xauusd_system.models import AccountState
    from xauusd_system.research.forecast import forecast_direction_probabilities

    horizons_tuple = tuple(int(h.strip()) for h in horizons.split(",") if h.strip())
    snap = LiveDataSource(_config).snapshot(symbol=symbol)
    account = AccountState(
        balance=getattr(_config, "default_account_balance", 200.0),
        equity=getattr(_config, "default_account_balance", 200.0),
        is_demo=False,
    )
    result = TradingEngine(_config).evaluate_once(snap, account)
    report = forecast_direction_probabilities(
        signal=result.signal,
        journal=_journal,
        horizons_minutes=horizons_tuple,
        lookback_days=lookback_days,
        min_samples=min_samples,
    )
    return _to_json(report)


@app.get("/forecast/fan")
def forecast_fan(
    response: Response,
    symbol: str = "GOLD",
    hours: int = 24,
    n_paths: int = 500,
    seed: int | None = 42,
) -> dict[str, Any]:
    """24-hour Monte Carlo fan chart from realised M15 returns.

    GBM percentile bands (5/25/50/75/95) at hourly checkpoints. Useful for
    max-likely-move sizing checks and visual range expectations. Does not
    bias direction — combine with /forecast for that."""
    response.headers["Cache-Control"] = "no-store"
    from xauusd_system.data.live_source import LiveDataSource
    from xauusd_system.research.forecast import forecast_fan_chart

    snap = LiveDataSource(_config).snapshot(symbol=symbol)
    report = forecast_fan_chart(
        snapshot=snap,
        hours=hours,
        n_paths=n_paths,
        seed=seed,
    )
    return _to_json(report)


@app.get("/entry-conditions")
def entry_conditions(response: Response, symbol: str = "GOLD") -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_dashboard(symbol).get("entry_conditions", {}))


@app.get("/ui/portfolio", response_class=HTMLResponse)
def portfolio_dashboard_ui(refresh: bool = False) -> str:
    """Main view: the multi-instrument trend portfolio (current system).

    Serves the cached dashboard (fast); ?refresh=1 re-runs the backtest. The
    legacy gold-agent panels live at /ui."""
    from pathlib import Path as _Path

    from xauusd_system.research import portfolio_dashboard as _pd

    cache = _Path("data/runtime/portfolio_dashboard.html")
    try:
        if refresh or not cache.exists():
            _pd.generate(cache)
        return cache.read_text(encoding="utf-8")
    except Exception as exc:  # pragma: no cover - DB/runtime dependent
        return (f"<h1>Portfolio dashboard</h1><p>generation failed: {exc}</p>"
                f"<p><a href='/ui'>→ Gold Agents (legacy)</a></p>")


@app.get("/ui", response_class=HTMLResponse)
def dashboard_ui() -> str:
    return """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Панель торговли GOLD</title>
  <style>
    :root { color-scheme: light; font-family: Arial, sans-serif; --bg:#f3f5f7; --panel:#ffffff; --line:#d9e0e8; --text:#18212f; --muted:#667085; --good:#067647; --bad:#b42318; --warn:#9a5b00; --brand:#0f766e; }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); }
    header { padding: 14px 18px; background: #172033; color: white; display: flex; justify-content: space-between; align-items: center; gap: 14px; position: sticky; top: 0; z-index: 10; }
    header a { color: white; margin-right: 10px; text-decoration: none; font-size: 13px; opacity: .92; }
    button { border: 0; background: var(--brand); color: white; padding: 8px 10px; border-radius: 6px; cursor: pointer; }
    main { padding: 16px; display: grid; gap: 12px; grid-template-columns: repeat(12, 1fr); }
    section { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; box-shadow: 0 1px 2px rgba(20, 30, 45, .05); min-width: 0; }
    h1 { margin: 0; font-size: 18px; line-height: 1.2; }
    h2 { margin: 0 0 10px; font-size: 15px; }
    .span-3 { grid-column: span 3; }
    .span-4 { grid-column: span 4; }
    .span-5 { grid-column: span 5; }
    .span-6 { grid-column: span 6; }
    .span-7 { grid-column: span 7; }
    .span-12 { grid-column: span 12; }
    .value { font-size: 25px; font-weight: 700; line-height: 1.15; overflow-wrap: anywhere; }
    .muted { color: var(--muted); font-size: 12px; }
    .good { color: var(--good); font-weight: 700; }
    .bad { color: var(--bad); font-weight: 700; }
    .warn { color: var(--warn); font-weight: 700; }
    .pill { display: inline-block; padding: 3px 8px; border-radius: 999px; background: #eef2f6; margin: 2px 4px 2px 0; font-size: 12px; }
    .pill.good { background: #dcfae6; color: var(--good); }
    .pill.bad { background: #fee4e2; color: var(--bad); }
    .pill.warn { background: #fff4e5; color: var(--warn); }
    .grid { display: grid; grid-template-columns: repeat(4, minmax(130px, 1fr)); gap: 10px; }
    .cell { border: 1px solid #e6ebf1; border-radius: 6px; padding: 10px; background: #fbfcfe; min-width: 0; }
    .label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .03em; }
    .number { margin-top: 4px; font-size: 18px; font-weight: 700; overflow-wrap: anywhere; }
    .reason { padding: 12px; border-left: 4px solid var(--warn); background: #fffaf2; border-radius: 6px; line-height: 1.45; }
    .forecast { display: grid; grid-template-columns: repeat(4, minmax(110px, 1fr)); gap: 8px; margin-top: 8px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 7px; border-bottom: 1px solid #e8edf3; vertical-align: top; }
    th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .03em; }
    .table-wrap { overflow-x: auto; }
    .agent-list { display: grid; gap: 8px; }
    .agent { border: 1px solid #e6ebf1; border-radius: 6px; padding: 9px; background: #fbfcfe; }
    .agent-head { display: flex; gap: 8px; align-items: center; justify-content: space-between; }
    .agent-name { font-weight: 700; }
    .control-grid { display: grid; grid-template-columns: repeat(2, minmax(120px, 1fr)); gap: 9px; }
    .control-grid label { display: grid; gap: 4px; color: var(--muted); font-size: 12px; }
    .control-grid input { width: 100%; border: 1px solid var(--line); border-radius: 6px; padding: 8px; font-size: 14px; color: var(--text); background: white; }
    .control-actions { display: flex; align-items: center; gap: 10px; margin-top: 10px; }
    .control-status { font-size: 12px; color: var(--muted); }
    @media (max-width: 1050px) { .span-3, .span-4, .span-5, .span-6, .span-7 { grid-column: span 12; } .grid, .forecast { grid-template-columns: repeat(2, minmax(0, 1fr)); } header { align-items: flex-start; flex-direction: column; } }
    @media (max-width: 620px) { main { padding: 10px; } .grid, .forecast { grid-template-columns: 1fr; } header nav { display: flex; flex-wrap: wrap; gap: 6px; } header a { margin-right: 0; } }
  </style>
</head>
<body>
  <header>
    <div><h1>Панель торговли GOLD <span style="font-size:12px;opacity:.7">(legacy — агентский совет)</span></h1><div id="last-refresh" class="muted">загрузка...</div></div>
    <nav><a href="/ui/portfolio" style="background:#0f766e;padding:6px 12px;border-radius:6px;font-weight:600">📈 Портфель (текущая)</a><a href="/ui/entry-conditions">Entry Conditions</a><a href="/ui/agents">Агенты</a><a href="/ui/agents/dev-prompts">Промпты</a><a href="/ui/agents/backlog">Backlog</a><a href="/ui/research/gold-strategy-lab">Gold Lab</a><a href="/ui/research/indicator-discovery">Indicators</a><a href="/ui/research/strategy-miner">Strategy Miner</a><a href="/ui/research/profit-lab">Profit Lab</a><a href="/ui/validation">Validation</a><a href="/ui/journal-analytics">Журнал</a><a href="/ui/execution">Исполнение</a><button onclick="load()">Обновить</button></nav>
  </header>
  <main>
    <section class="span-3"><h2>Цена</h2><div id="price" class="value">...</div><div id="spread" class="muted"></div></section>
    <section class="span-3"><h2>Решение</h2><div id="latest-decision" class="value">...</div><div id="latest-decision-meta" class="muted"></div></section>
    <section class="span-3"><h2>Режим</h2><div id="system-mode" class="value">...</div><div id="system-mode-meta" class="muted"></div></section>
    <section class="span-3"><h2>Позиции</h2><div id="positions-count" class="value">...</div><div id="positions-meta" class="muted"></div></section>
    <section class="span-7"><h2>Live PnL / Risk / Next action</h2><div id="live-summary"></div></section>
    <section class="span-5"><h2>Daily report</h2><div id="daily-report"></div></section>
    <section class="span-12"><h2>Forecast (interpretability — does not change action)</h2><div id="forecast"></div></section>
    <section class="span-12"><h2>Entry Conditions</h2><div id="entry-conditions"></div></section>
    <section class="span-7"><h2>Почему сейчас не торгует / что мешает</h2><div id="why-no-trade"></div></section>
    <section class="span-5"><h2>Риск и лимиты</h2><div id="risk-dashboard"></div></section>
    <section class="span-5"><h2>Risk Control</h2><div id="risk-control"></div></section>
    <section class="span-7"><h2>Runtime Alerts</h2><div id="runtime-alerts"></div></section>
    <section class="span-6"><h2>Голоса агентов</h2><div id="agent-votes"></div></section>
    <section class="span-6"><h2>Макро и новости</h2><div id="market-context"></div></section>
    <section class="span-6"><h2>Agent Scorecard</h2><div id="agent-scorecard"></div></section>
    <section class="span-6"><h2>Mixed Regime Research</h2><div id="mixed-regime"></div></section>
    <section class="span-12"><h2>Indicator Discovery</h2><div id="indicator-discovery"></div></section>
    <section class="span-6"><h2>Открытые позиции</h2><div id="positions"></div></section>
    <section class="span-6"><h2>Ближайшие события USD</h2><div id="events"></div></section>
    <section class="span-6"><h2>Последние решения</h2><div id="decisions"></div></section>
    <section class="span-6"><h2>Результаты решений</h2><div id="outcomes"></div></section>
    <section class="span-12"><h2>Исследование / backtest</h2><div id="backtest"></div></section>
  </main>
  <script>
    function table(rows, cols) {
      if (!rows || !rows.length) return '<div class="muted">Данных пока нет</div>';
      return '<table><thead><tr>' + cols.map(c => `<th>${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + cols.map(c => `<td>${c[2] ? c[2](r[c[1]], r) : text(r[c[1]])}</td>`).join('') + '</tr>').join('') +
        '</tbody></table>';
    }
    function text(value) {
      return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    }
    function fmt(value, suffix = '') {
      if (value === null || value === undefined || Number.isNaN(value)) return 'n/a';
      return `${Number(value).toFixed(2)}${suffix}`;
    }
    function time(value) {
      if (!value) return '';
      const parsed = new Date(value);
      if (Number.isNaN(parsed.getTime())) return text(value);
      return parsed.toLocaleString('ru-RU', { hour12: false });
    }
    function statusPill(value) {
      const v = String(value || '');
      const cls = v === 'BUY' || v === 'SELL' || v === 'yes' || v === 'true' ? 'good' : v === 'NO_TRADE' || v === 'no' || v === 'false' ? 'warn' : '';
      return `<span class="pill ${cls}">${text(v)}</span>`;
    }
    function cell(label, value, cls = '') {
      return `<div class="cell"><div class="label">${text(label)}</div><div class="number ${cls}">${text(value)}</div></div>`;
    }
    function renderRiskDashboard(risk) {
      if (!risk) return '<div class="muted">Нет данных по риску</div>';
      const availableCls = risk.available_risk > 0 ? 'good' : 'bad';
      const posCls = risk.open_positions < risk.max_positions ? 'good' : 'bad';
      const lotCls = risk.open_lot_size < risk.max_total_open_lot_size ? 'good' : 'bad';
      const spreadText = risk.spread_status === 'observed_only' ? 'только учет' : 'нормальный';
      const account = risk.account_error ? `<div class="muted">MT5 account fallback: ${text(risk.account_error)}</div>` : '';
      const session = risk.session_gate || {};
      const sessionCounts = session.counts || {};
      const sessionText = `${text(sessionCounts['1d'] ?? 0)} / ${text(sessionCounts['7d'] ?? 0)} / ${text(sessionCounts['30d'] ?? 0)}`;
      return `<div class="grid">
        ${cell('Баланс', fmt(risk.balance))}
        ${cell('Equity', fmt(risk.equity))}
        ${cell('Открытый риск', fmt(risk.open_risk))}
        ${cell('Бюджет риска', `${fmt(risk.risk_budget)} (${text(risk.risk_budget_pct)}%)`)}
        ${cell('Свободный риск', fmt(risk.available_risk), availableCls)}
        ${cell('Риск след. сделки', `${text(risk.next_position_risk_budget_pct ?? 'n/a')}%`)}
        ${cell('Позиции', `${text(risk.open_positions)} / ${text(risk.max_positions)}`, posCls)}
        ${cell('Лот', `${text(risk.open_lot_size)} / ${text(risk.max_total_open_lot_size)}`, lotCls)}
        ${cell('Спред', `${fmt(risk.spread)} (${spreadText})`)}
      </div>
      <div class="muted">Источник счета: ${text(risk.account_source || 'unknown')} | floating P/L: ${fmt(risk.floating_pnl)} | сделки сегодня: ${text(risk.trades_today ?? 'n/a')}</div>${account}`;
    }
    function renderSessionGate(session) {
      if (!session) return '';
      const counts = session.counts || {};
      const latest = session.latest ? ` | latest: ${time(session.latest.created_at)} ${text(session.latest.action || '')}` : '';
      const reasons = Object.entries(session.blocked_by_reason || {}).map(([key, value]) => `${text(key)}=${text(value)}`).join(', ');
      const sellHours = Array.isArray(session.blocked_sell_hours_utc) ? session.blocked_sell_hours_utc.join(', ') : '';
      return `<div class="muted">Session gate: ${session.enabled ? 'enabled' : 'disabled'} | blocks 1/7/30d: ${text(counts['1d'] ?? 0)} / ${text(counts['7d'] ?? 0)} / ${text(counts['30d'] ?? 0)} | blocked SELL UTC: ${text(sellHours || 'none')} | reasons: ${text(reasons || 'none')}${latest}</div>`;
    }
    function renderRiskModeControl(riskMode) {
      const active = riskMode?.active || 'custom';
      const modes = riskMode?.modes || [];
      const buttons = modes.map(mode => {
        const selected = mode.name === active ? 'good' : '';
        return `<button type="button" class="${selected}" onclick="applyRiskMode('${text(mode.name)}')">${text(mode.label || mode.name)}</button>`;
      }).join(' ');
      const selected = modes.find(mode => mode.name === active);
      const description = selected ? selected.description : 'Manual custom risk config is active.';
      return `<div class="control-actions">${buttons}<span id="risk-mode-status" class="control-status">active: ${text(active)}</span></div>
        <div class="muted" style="margin:8px 0 10px">${text(description)}</div>`;
    }
    function renderBalanceRiskPolicies(policies) {
      if (!Array.isArray(policies) || !policies.length) return '';
      const rows = policies.map(group => {
        const balance = Number(group.balance || 0);
        const modes = Array.isArray(group.modes) ? group.modes : [];
        const buttons = modes.map(mode => {
          const risk = mode.risk || {};
          const title = `${text(mode.label || mode.name)} | risk ${text(risk.risk_per_trade_pct)}% | max lot ${text(risk.max_lot_size)} | total lot ${text(risk.max_total_open_lot_size)}`;
          return `<button type="button" title="${title}" onclick="applyBalanceRiskPolicy(${balance}, '${text(mode.name)}')">${text(mode.label || mode.name)}</button>`;
        }).join(' ');
        return `<div class="control-actions"><strong>$${balance.toLocaleString('en-US')}</strong>${buttons}</div>`;
      }).join('');
      return `<div style="margin:10px 0">
        <div class="muted" style="margin-bottom:6px">Balance presets apply full risk policy for the selected account size.</div>
        ${rows}
        <span id="balance-risk-status" class="control-status"></span>
      </div>`;
    }
    function renderRuntimeAlerts(alerts) {
      if (!alerts || !alerts.length) return '<div class="muted">No runtime alerts yet</div>';
      return `<div class="table-wrap">${table(alerts.slice(0, 10), [
        ['Time','created_at', time], ['Severity','severity'], ['Category','category'], ['Message','message']
      ])}</div>`;
    }
    async function applyRiskMode(mode) {
      const status = document.getElementById('risk-mode-status');
      if (status) status.textContent = 'saving mode...';
      const response = await fetch('/risk-mode', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({mode})
      });
      if (!response.ok) {
        if (status) status.textContent = 'mode save failed';
        return;
      }
      if (status) status.textContent = 'mode saved';
      await load();
    }
    async function applyBalanceRiskPolicy(balance, mode) {
      const status = document.getElementById('balance-risk-status');
      if (status) status.textContent = `saving $${balance} ${mode}...`;
      const response = await fetch('/risk-balance-policy', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({balance, mode})
      });
      if (!response.ok) {
        if (status) status.textContent = 'balance policy save failed';
        return;
      }
      if (status) status.textContent = 'balance policy saved';
      await load();
    }
    function renderRiskControl(risk, riskMode, balancePolicies) {
      const slot = Array.isArray(risk?.position_risk_budget_pcts) && risk.position_risk_budget_pcts.length ? risk.position_risk_budget_pcts[0] : risk?.risk_per_trade_pct;
      const activeMode = riskMode?.active || 'custom';
      const editable = activeMode === 'berserk' || activeMode === 'custom';
      const disabled = editable ? '' : 'disabled';
      const statusText = editable ? 'live trader uses saved values on next cycle' : 'switch to Berserk to edit risk values';
      return `${renderRiskModeControl(riskMode)}${renderBalanceRiskPolicies(balancePolicies)}<form onsubmit="applyRiskConfig(event)">
        <fieldset class="control-grid" style="border:0;padding:0;margin:0" ${disabled}>
          <label>Risk per trade %<input id="risk-per-trade" type="number" step="0.1" min="0.1" max="10" value="${text(risk?.risk_per_trade_pct ?? 2)}"></label>
          <label>Slot risk %<input id="slot-risk" type="number" step="0.1" min="0.1" max="10" value="${text(slot ?? 2)}"></label>
          <label>Total open risk %<input id="total-risk" type="number" step="0.5" min="1" max="50" value="${text(risk?.risk_budget_pct ?? 10)}"></label>
          <label>Max positions<input id="max-positions" type="number" step="1" min="1" max="10" value="${text(risk?.max_positions ?? 5)}"></label>
          <label>Max trades/day (0=off)<input id="max-trades-day" type="number" step="1" min="0" max="200" value="${text(risk?.max_trades_per_day ?? 0)}"></label>
          <label>Max trades/month (0=off)<input id="max-trades-month" type="number" step="1" min="0" max="5000" value="${text(risk?.max_trades_per_month ?? 0)}"></label>
          <label>Max total lot<input id="max-total-lot" type="number" step="0.01" min="0.01" max="5" value="${text(risk?.max_total_open_lot_size ?? 0.05)}"></label>
          <label>Max single lot<input id="max-lot-size" type="number" step="0.01" min="0.01" max="5" value="${text(risk?.max_lot_size ?? 0.02)}"></label>
          <label>Min signal score<input id="min-score" type="number" step="1" min="1" max="100" value="${text(risk?.min_signal_score ?? 90)}"></label>
          <label>Live min score<input id="live-min-score" type="number" step="1" min="1" max="100" value="${text(risk?.live_min_signal_score ?? 70)}"></label>
          <label>Max single loss $ (0=off)<input id="max-single-loss" type="number" step="50" min="0" max="100000" value="${text(risk?.max_single_loss_usd ?? 0)}"></label>
          <label>Max losing trades/day (0=off)<input id="max-losing-day" type="number" step="1" min="0" max="100" value="${text(risk?.max_losing_positions_per_day ?? 0)}"></label>
          <label>Daily loss %<input id="daily-loss" type="number" step="0.5" min="1" max="50" value="${text(risk?.max_daily_loss_pct ?? 8)}"></label>
          <label>Floating loss %<input id="floating-loss" type="number" step="0.5" min="1" max="50" value="${text(risk?.max_floating_loss_pct ?? 8)}"></label>
          <label>ATR SL x<input id="atr-stop-mult" type="number" step="0.1" min="0.1" max="10" value="${text(risk?.atr_stop_multiplier ?? 1.5)}"></label>
          <label>TP R multiple<input id="tp-r-multiple" type="number" step="0.1" min="0.1" max="10" value="${text(risk?.take_profit_r_multiple ?? 1.8)}"></label>
          <label>High risk lot x<input id="high-risk-lot-x" type="number" step="0.05" min="0" max="2" value="${text(risk?.reduce_lot_on_high_political_risk ?? 0.75)}"></label>
          <label>Micro balance<input id="micro-balance" type="checkbox" ${risk?.micro_balance_mode ? 'checked' : ''}></label>
          <label>Micro SL distance<input id="micro-stop" type="number" step="0.1" min="0.1" max="20" value="${text(risk?.micro_balance_stop_distance ?? 3)}"></label>
          <label>Block high news<input id="block-news" type="checkbox" ${risk?.block_high_impact_news === false ? '' : 'checked'}></label>
          <label>Block political risk<input id="block-political" type="checkbox" ${risk?.block_high_political_risk === false ? '' : 'checked'}></label>
          <label>Require SL/TP<input id="require-protected" type="checkbox" ${risk?.require_protected_positions === false ? '' : 'checked'}></label>
          <label>Require Profit Lab promo<input id="require-profit-lab" type="checkbox" ${risk?.require_profit_lab_promotion ? 'checked' : ''}></label>
          <label>Profit Lab max age (h)<input id="profit-lab-max-age" type="number" step="1" min="0" max="8760" value="${text(risk?.profit_lab_max_age_hours ?? 168)}"></label>
          <label>Min direction agreement (0=off)<input id="min-direction-agreement" type="number" step="1" min="0" max="4" value="${text(risk?.min_direction_agreement ?? 0)}"></label>
          <label>Technical BUY threshold<input id="tech-buy-threshold" type="number" step="1" min="10" max="100" value="${text(risk?.technical_buy_threshold ?? 45)}"></label>
          <label>Technical SELL threshold<input id="tech-sell-threshold" type="number" step="1" min="-100" max="-10" value="${text(risk?.technical_sell_threshold ?? -55)}"></label>
          <label>Mixed-regime TP factor<input id="tp-mixed-factor" type="number" step="0.05" min="0.2" max="2.0" value="${text(risk?.tp_multiplier_mixed_regime_factor ?? 0.8)}"></label>
          <label>Disable AI agents (A/B)<input id="disable-ai" type="checkbox" ${risk?.disable_ai_agents ? 'checked' : ''}></label>
          <label>News blackout min (0=off)<input id="news-blackout" type="number" step="5" min="0" max="180" value="${text(risk?.news_blackout_minutes ?? 30)}"></label>
          <label>Preferred hours UTC csv (empty=off)<input id="preferred-hours" type="text" value="${text((risk?.preferred_session_hours_utc || []).join(','))}" placeholder="e.g. 8,9,10,14,15,16"></label>
          <label>Outside-preferred score penalty<input id="outside-penalty" type="number" step="1" min="0" max="50" value="${text(risk?.outside_preferred_score_penalty ?? 10)}"></label>
          <label>Max consecutive losses/day (0=off)<input id="max-streak" type="number" step="1" min="0" max="20" value="${text(risk?.max_consecutive_losses_per_day ?? 0)}"></label>
          <label>Streak lot reducer<input id="streak-reducer" type="number" step="0.05" min="0.05" max="1.0" value="${text(risk?.consecutive_loss_lot_reduction ?? 0.25)}"></label>
          <label>Tick-vol breakout x (0=off)<input id="tick-vol-mult" type="number" step="0.1" min="0" max="10" value="${text(risk?.tick_volume_breakout_multiplier ?? 0)}"></label>
          <label>Tick-vol lookback bars<input id="tick-vol-lookback" type="number" step="1" min="2" max="200" value="${text(risk?.tick_volume_lookback_bars ?? 20)}"></label>
          <label>Spread shock × (0=off)<input id="shock-mult" type="number" step="0.1" min="0" max="10" value="${text(risk?.spread_shock_multiplier ?? 0)}"></label>
          <label>Spread shock lookback (N)<input id="shock-lookback" type="number" step="10" min="10" max="2000" value="${text(risk?.spread_shock_lookback ?? 100)}"></label>
          <label>Shock cooldown sec<input id="shock-cooldown" type="number" step="60" min="0" max="86400" value="${text(risk?.spread_shock_cooldown_seconds ?? 900)}"></label>
          <label>MT5 send retries<input id="mt5-retries" type="number" step="1" min="0" max="5" value="${text(risk?.mt5_send_max_retries ?? 0)}"></label>
          <label>MT5 retry dev step pts<input id="mt5-dev-step" type="number" step="1" min="1" max="200" value="${text(risk?.mt5_retry_deviation_step_points ?? 5)}"></label>
          <label>MTF D1 trend filter<input id="mtf-d1-enabled" type="checkbox" ${risk?.enable_mtf_d1_trend_filter ? 'checked' : ''}></label>
          <label>MTF D1 EMA period<input id="mtf-d1-period" type="number" step="10" min="20" max="500" value="${text(risk?.mtf_d1_ema_period ?? 200)}"></label>
        </fieldset>
        <div class="control-actions"><button type="submit" ${disabled}>Apply risk</button><span id="risk-control-status" class="control-status">${statusText}</span></div>
      </form>
      <div class="control-actions" style="margin-top:12px;border-top:1px solid var(--line);padding-top:12px">
        <button type="button" id="restart-bot-btn" onclick="restartBot()" style="background:#b42318;color:#fff;border:0;padding:8px 16px;border-radius:6px;cursor:pointer">Restart bot</button>
        <span id="restart-bot-status" class="control-status">Stops supervisor + all 4 services and respawns them. Browser will reconnect in ~10s.</span>
      </div>`;
    }
    async function restartBot() {
      if (!confirm('Restart bot? This will stop all 4 services (api, data_monitor, trader_long, trader_short) and the supervisor, then respawn them. Open positions stay on the broker — only the bot processes restart. Continue?')) return;
      const status = document.getElementById('restart-bot-status');
      const btn = document.getElementById('restart-bot-btn');
      btn.disabled = true;
      status.textContent = 'sending restart...';
      try {
        const response = await fetch('/supervisor/restart', { method: 'POST' });
        if (!response.ok) {
          status.textContent = 'restart request rejected (' + response.status + ')';
          btn.disabled = false;
          return;
        }
        const body = await response.json();
        status.textContent = 'restart bootstrap pid=' + body.bootstrap_pid + ' — reconnecting...';
        setTimeout(() => location.reload(), 12000);
      } catch (err) {
        status.textContent = 'restart failed: ' + err;
        btn.disabled = false;
      }
    }
    async function applyRiskConfig(event) {
      event.preventDefault();
      const status = document.getElementById('risk-control-status');
      const payload = {
        risk_per_trade_pct: Number(document.getElementById('risk-per-trade').value),
        slot_risk_pct: Number(document.getElementById('slot-risk').value),
        max_total_open_risk_pct: Number(document.getElementById('total-risk').value),
        max_open_positions: Number(document.getElementById('max-positions').value),
        max_trades_per_day: Number(document.getElementById('max-trades-day').value),
        max_trades_per_month: Number(document.getElementById('max-trades-month').value),
        max_total_open_lot_size: Number(document.getElementById('max-total-lot').value),
        max_lot_size: Number(document.getElementById('max-lot-size').value),
        min_signal_score: Number(document.getElementById('min-score').value),
        live_min_signal_score: Number(document.getElementById('live-min-score').value),
        max_single_loss_usd: Number(document.getElementById('max-single-loss').value),
        max_losing_positions_per_day: Number(document.getElementById('max-losing-day').value),
        max_daily_loss_pct: Number(document.getElementById('daily-loss').value),
        max_floating_loss_pct: Number(document.getElementById('floating-loss').value),
        atr_stop_multiplier: Number(document.getElementById('atr-stop-mult').value),
        take_profit_r_multiple: Number(document.getElementById('tp-r-multiple').value),
        reduce_lot_on_high_political_risk: Number(document.getElementById('high-risk-lot-x').value),
        micro_balance_mode: document.getElementById('micro-balance').checked,
        micro_balance_stop_distance: Number(document.getElementById('micro-stop').value),
        block_high_impact_news: document.getElementById('block-news').checked,
        block_high_political_risk: document.getElementById('block-political').checked,
        require_protected_positions: document.getElementById('require-protected').checked,
        require_profit_lab_promotion: document.getElementById('require-profit-lab').checked,
        profit_lab_max_age_hours: Number(document.getElementById('profit-lab-max-age').value),
        min_direction_agreement: Number(document.getElementById('min-direction-agreement').value),
        technical_buy_threshold: Number(document.getElementById('tech-buy-threshold').value),
        technical_sell_threshold: Number(document.getElementById('tech-sell-threshold').value),
        tp_multiplier_mixed_regime_factor: Number(document.getElementById('tp-mixed-factor').value),
        disable_ai_agents: document.getElementById('disable-ai').checked,
        news_blackout_minutes: Number(document.getElementById('news-blackout').value),
        preferred_session_hours_utc: (document.getElementById('preferred-hours').value || '').split(',').map(s => s.trim()).filter(s => s !== '').map(Number).filter(n => Number.isFinite(n) && n >= 0 && n <= 23),
        outside_preferred_score_penalty: Number(document.getElementById('outside-penalty').value),
        max_consecutive_losses_per_day: Number(document.getElementById('max-streak').value),
        consecutive_loss_lot_reduction: Number(document.getElementById('streak-reducer').value),
        tick_volume_breakout_multiplier: Number(document.getElementById('tick-vol-mult').value),
        tick_volume_lookback_bars: Number(document.getElementById('tick-vol-lookback').value),
        spread_shock_multiplier: Number(document.getElementById('shock-mult').value),
        spread_shock_lookback: Number(document.getElementById('shock-lookback').value),
        spread_shock_cooldown_seconds: Number(document.getElementById('shock-cooldown').value),
        mt5_send_max_retries: Number(document.getElementById('mt5-retries').value),
        mt5_retry_deviation_step_points: Number(document.getElementById('mt5-dev-step').value),
        enable_mtf_d1_trend_filter: document.getElementById('mtf-d1-enabled').checked,
        mtf_d1_ema_period: Number(document.getElementById('mtf-d1-period').value),
        require_demo_account: false
      };
      status.textContent = 'saving...';
      const response = await fetch('/risk-config', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      });
      if (!response.ok) {
        status.textContent = 'save failed';
        return;
      }
      status.textContent = 'saved';
      await load();
    }
    function renderLiveSummary(summary) {
      if (!summary) return '<div class="muted">No live summary yet</div>';
      const pnlCls = Number(summary.live_pnl || 0) >= 0 ? 'good' : 'bad';
      const riskCls = Number(summary.available_risk || 0) > 0 ? 'good' : 'bad';
      return `<div class="grid">
        ${cell('Live PnL', fmt(summary.live_pnl), pnlCls)}
        ${cell('Floating PnL', fmt(summary.floating_pnl), Number(summary.floating_pnl || 0) >= 0 ? 'good' : 'bad')}
        ${cell('Current risk', `${fmt(summary.open_risk)} / ${fmt(summary.risk_budget)}`)}
        ${cell('Free risk', fmt(summary.available_risk), riskCls)}
        ${cell('Min SL distance', summary.min_sl_distance == null ? 'n/a' : fmt(summary.min_sl_distance))}
        ${cell('Avg SL distance', summary.avg_sl_distance == null ? 'n/a' : fmt(summary.avg_sl_distance))}
        ${cell('Next action', summary.next_action || 'scan')}
      </div>`;
    }
    function renderDailyReport(report) {
      if (!report) return '<div class="muted">No report yet</div>';
      const pnlCls = Number(report.realized_pnl || 0) >= 0 ? 'good' : 'bad';
      const blocks = (report.top_block_reasons || []).slice(0, 4).map(item => `<span class="pill warn">${text(item.category)}: ${text(item.count)}</span>`).join('');
      const entries = (report.entry_reasons || []).slice(0, 3).map(item => `<div class="muted">#${text(item.id)} ${text(item.action)} ${text(item.lot_size)} lot, score ${text(item.score)} - ${text(item.why)}</div>`).join('');
      return `<div class="grid">
        ${cell('Realized today', fmt(report.realized_pnl), pnlCls)}
        ${cell('Closed deals', report.closed_deals ?? 0)}
        ${cell('Wins / losses', `${text(report.winning_closes ?? 0)} / ${text(report.losing_closes ?? 0)}`)}
        ${cell('Entries', report.accepted_trade_count ?? 0)}
      </div>
      <div style="margin-top:8px">${blocks || '<span class="muted">No blocks today</span>'}</div>
      <div style="margin-top:8px">${entries || '<span class="muted">No accepted entries today</span>'}</div>`;
    }
    function renderForecast(panel) {
      if (!panel || panel.status === 'forecast-unavailable') {
        return `<div class="muted">forecast unavailable: ${text(panel?.error || 'no data')}</div>`;
      }
      const dir = panel.direction || {};
      const fan = panel.fan_chart || {};
      const horizonsHtml = (dir.forecast || []).map(row => {
        const pUp = (row.probability_up * 100).toFixed(1);
        const pDown = (row.probability_down * 100).toFixed(1);
        const tilt = row.probability_up > 0.55 ? 'good' : row.probability_up < 0.45 ? 'bad' : 'muted';
        const evidence = (row.contributions || []).filter(c => !c.skipped);
        const evidenceText = evidence.length === 0
          ? '<span class="muted">no agents with enough history</span>'
          : evidence.slice(0, 4).map(c => `<span class="muted" style="margin-right:8px">${c.agent} ${c.bias} @ ${c.hit_rate_pct}%</span>`).join('');
        return `
          <tr>
            <td><b>${row.horizon_minutes}m</b></td>
            <td class="${tilt}"><b>${pUp}%</b> up</td>
            <td class="muted">${pDown}% down</td>
            <td class="muted">log-odds ${row.log_odds >= 0 ? '+' : ''}${row.log_odds.toFixed(2)}</td>
            <td>${evidenceText}</td>
          </tr>`;
      }).join('');
      const bands = fan.bands || [];
      const current = fan.current_price || 0;
      const bandsHtml = bands.filter((_, i) => i % 4 === 0 || i === bands.length - 1).map(b => `
        <tr>
          <td><b>+${b.hour}h</b></td>
          <td class="bad">${b.p5.toFixed(2)}</td>
          <td class="muted">${b.p25.toFixed(2)}</td>
          <td><b>${b.p50.toFixed(2)}</b></td>
          <td class="muted">${b.p75.toFixed(2)}</td>
          <td class="good">${b.p95.toFixed(2)}</td>
          <td class="muted">range ${(b.p95 - b.p5).toFixed(2)}pt</td>
        </tr>`).join('');
      const annualVol = fan.annualised_vol_pct !== undefined ? `${fan.annualised_vol_pct}%` : 'n/a';
      return `
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px">
          <div>
            <h3 style="margin:0 0 6px 0">Direction P(up) by horizon</h3>
            <div class="muted" style="margin-bottom:6px">Per-agent historical hit rate × current bias × confidence. log-odds &gt; 0 = up, &lt; 0 = down.</div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Horizon</th><th>P(up)</th><th>P(down)</th><th>log-odds</th><th>Top contributors</th></tr></thead>
                <tbody>${horizonsHtml || '<tr><td colspan="5" class="muted">no data</td></tr>'}</tbody>
              </table>
            </div>
          </div>
          <div>
            <h3 style="margin:0 0 6px 0">24h Monte Carlo fan (current ${current.toFixed(2)})</h3>
            <div class="muted" style="margin-bottom:6px">GBM from M15 realised vol. Annualised vol ${annualVol}.</div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>+h</th><th>p5</th><th>p25</th><th>p50</th><th>p75</th><th>p95</th><th>spread</th></tr></thead>
                <tbody>${bandsHtml || '<tr><td colspan="7" class="muted">no data</td></tr>'}</tbody>
              </table>
            </div>
          </div>
        </div>`;
    }
    function renderEntryConditions(data) {
      if (!data) return '<div class="muted">No entry condition data</div>';
      const setups = (data.setups || []).map(s => `<tr><td>${text(s.name)}</td><td>${statusPill(s.direction)}</td><td>${text(s.trigger ?? 'n/a')}</td><td>${s.remaining_points == null ? 'n/a' : text(s.remaining_points)}</td><td>${s.active ? '<span class="good">active</span>' : '<span class="warn">waiting</span>'}</td><td>${text(s.note)}</td></tr>`).join('');
      const conditions = (data.conditions || []).map(c => `<tr><td>${text(c.name)}</td><td>${c.passed ? '<span class="good">passed</span>' : '<span class="warn">waiting</span>'}</td><td>${text(c.current)}</td><td>${text(c.waiting_for)}</td></tr>`).join('');
      const levels = data.levels || {};
      return `<div class="grid">
        ${cell('Price', data.price ?? 'n/a')}
        ${cell('Action', data.latest_action || 'n/a')}
        ${cell('Score / threshold', `${text(data.score)} / ${text(data.threshold)}`)}
        ${cell('Waiting conditions', data.waiting_count ?? 'n/a', Number(data.waiting_count || 0) === 0 ? 'good' : 'warn')}
        ${cell('M15 support', levels.support_m15 ?? 'n/a')}
        ${cell('M15 resistance', levels.resistance_m15 ?? 'n/a')}
        ${cell('H1 EMA50', levels.ema50_h1 ?? 'n/a')}
        ${cell('H1 EMA200', levels.ema200_h1 ?? 'n/a')}
      </div>
      <div class="table-wrap" style="margin-top:10px"><table><thead><tr><th>Setup</th><th>Direction</th><th>Trigger</th><th>Pts left</th><th>Status</th><th>Note</th></tr></thead><tbody>${setups}</tbody></table></div>
      <div class="table-wrap" style="margin-top:10px"><table><thead><tr><th>Condition</th><th>Status</th><th>Current</th><th>Waiting for</th></tr></thead><tbody>${conditions}</tbody></table></div>
      <div class="muted" style="margin-top:8px">${text(data.risk_reason || '')}</div>`;
    }
    function renderWhy(item) {
      if (!item) return '<div class="muted">Решений пока нет</div>';
      const reasons = (item.signal_reasons || []).slice(0, 8).map(r => `<span class="pill">${text(r)}</span>`).join('');
      const forecast = item.forecast || {};
      const directionCls = forecast.direction === 'BUY' || forecast.direction === 'SELL' ? 'good' : 'warn';
      return `<div class="reason"><strong>Главная причина:</strong> ${text(item.risk_reason || 'нет блока')}</div>
        <div class="forecast">
          ${cell('Forecast', forecast.direction || item.action || 'n/a', directionCls)}
          ${cell('Score', forecast.score ?? item.score ?? 'n/a')}
          ${cell('Порог входа', forecast.threshold ?? 'n/a')}
          ${cell('Risk veto', item.risk_veto ? 'да' : 'нет', item.risk_veto ? 'bad' : 'good')}
        </div>
        <div style="margin-top:10px">${reasons || '<span class="muted">Причин сигнала пока нет</span>'}</div>`;
    }
    function renderAgents(item) {
      if (!item || !item.agent_votes) return '<div class="muted">Нет голосов агентов</div>';
      return `<div class="agent-list">${item.agent_votes.map(v => `<div class="agent">
        <div class="agent-head"><span class="agent-name">${text(v.agent)}</span>${statusPill(v.bias)}<span class="muted">${text(v.confidence)}%</span></div>
        <div class="muted">${text(v.risk_level)} | ${text(v.reason)}</div>
      </div>`).join('')}</div>`;
    }
    function renderStrategyStatus(status) {
      if (!status) return '<div class="muted">Нет статуса</div>';
      const runtime = status.runtime || {};
      const cls = runtime.effective_order_mode === 'real_mt5' ? 'good' : 'warn';
      return `<span class="${cls}">${text(runtime.effective_order_mode || 'paper')}</span>`;
    }
    function renderMarketContext(data) {
      const macro = data.macro || {};
      const political = data.political || {};
      const news = macro.high_impact_event_now ? '<span class="bad">сейчас есть важная новость</span>' : macro.high_impact_event_soon ? '<span class="warn">скоро важная новость</span>' : '<span class="good">сейчас чисто</span>';
      return `<div class="grid">
        ${cell('Политика', political.regime || 'n/a', political.regime === 'NORMAL' ? 'good' : 'warn')}
        ${cell('Safe haven', political.safe_haven_pressure ?? 'n/a')}
        ${cell('Real yield', macro.real_yield_trend ?? 'n/a')}
        ${cell('Jobs surprise', macro.jobs_surprise ?? 'n/a')}
      </div><div style="margin-top:8px">${news}</div><div class="muted">${text(political.note || '')}</div>`;
    }
    function renderBacktest(summary) {
      const approved = summary.approved_long_short || {};
      const wf = summary.walk_forward_approved_long_short || {};
      const forward = wf.forward_2026 || {};
      const coverage = summary.data_coverage || {};
      return `<div class="grid">
        ${cell('Return', `${approved.return_pct ?? 'n/a'}%`)}
        ${cell('Max DD', `${approved.max_drawdown_pct ?? 'n/a'}%`)}
        ${cell('Expectancy', approved.expectancy_r ?? 'n/a')}
        ${cell('Forward 2026', `${forward.return_pct ?? 'n/a'}%`, Number(forward.return_pct || 0) >= 0 ? 'good' : 'bad')}
        ${cell('Data from', coverage.price_start || 'n/a')}
        ${cell('Data to', coverage.price_end || 'n/a')}
        ${cell('Rows', coverage.price_rows ?? 'n/a')}
        ${cell('Report updated', approved.artifact_updated_at || 'n/a')}
      </div><div class="muted">Backtest это фильтр качества, не гарантия прибыли.</div>`;
    }
    async function load() {
      const data = await fetch('/dashboard?symbol=GOLD&_=' + Date.now(), { cache: 'no-store' }).then(r => r.json());
      document.getElementById('last-refresh').textContent = `обновлено ${new Date().toLocaleTimeString('ru-RU', { hour12: false })}`;
      document.getElementById('price').textContent = `${Number(data.price.bid).toFixed(2)} / ${Number(data.price.ask).toFixed(2)}`;
      document.getElementById('spread').textContent = `спред ${Number(data.price.spread).toFixed(2)}, не блокирует вход`;
      const latest = data.latest_decisions && data.latest_decisions.length ? data.latest_decisions[0] : null;
      const explain = data.decision_explanations && data.decision_explanations.length ? data.decision_explanations[0] : null;
      document.getElementById('latest-decision').innerHTML = latest ? statusPill(latest.action) : 'нет';
      document.getElementById('latest-decision-meta').textContent = latest ? `#${latest.id} | score ${latest.score} | ${time(latest.created_at)}` : '';
      document.getElementById('system-mode').innerHTML = renderStrategyStatus(data.strategy_status);
      const runtime = data.strategy_status?.runtime || {};
      document.getElementById('system-mode-meta').textContent = `supervisor ${runtime.supervisor_mode || 'unknown'}, live orders ${runtime.effective_live_order_enabled ? 'on' : 'off'}`;
      document.getElementById('positions-count').textContent = data.positions.length;
      document.getElementById('positions-meta').textContent = `${data.risk_dashboard?.open_positions ?? data.positions.length} / ${data.risk_dashboard?.max_positions ?? 'n/a'} максимум`;
      document.getElementById('live-summary').innerHTML = renderLiveSummary(data.live_summary);
      document.getElementById('daily-report').innerHTML = renderDailyReport(data.daily_report);
      document.getElementById('forecast').innerHTML = renderForecast(data.forecast);
      document.getElementById('entry-conditions').innerHTML = renderEntryConditions(data.entry_conditions);
      document.getElementById('risk-dashboard').innerHTML = renderRiskDashboard(data.risk_dashboard) + renderSessionGate(data.session_gate);
      document.getElementById('risk-control').innerHTML = renderRiskControl(data.risk_dashboard, data.risk_mode, data.balance_risk_policies);
      document.getElementById('runtime-alerts').innerHTML = renderRuntimeAlerts(data.runtime_alerts || []);
      document.getElementById('why-no-trade').innerHTML = renderWhy(explain);
      document.getElementById('agent-votes').innerHTML = renderAgents(explain);
      document.getElementById('market-context').innerHTML = renderMarketContext(data);
      loadResearchWidgets();
      document.getElementById('positions').innerHTML = `<div class="table-wrap">${table(data.positions, [['Ticket','ticket'], ['Side','side'], ['Lot','volume'], ['Profit','profit'], ['SL','sl'], ['SL dist','sl_distance'], ['Cash risk','cash_risk'], ['TP','tp'], ['Защита','protected', v => v ? '<span class="good">да</span>' : '<span class="bad">нет</span>']])}</div>`;
      document.getElementById('events').innerHTML = `<div class="table-wrap">${table((data.upcoming_events || []).slice(0, 8), [['Время','time', time], ['Impact','impact'], ['Событие','event'], ['Forecast','forecast']])}</div>`;
      document.getElementById('decisions').innerHTML = `<div class="table-wrap">${table((data.latest_decisions || []).slice(0, 10), [['ID','id'], ['Время','created_at', time], ['Action','action', statusPill], ['Score','score'], ['Risk','risk_level']])}</div>`;
      document.getElementById('outcomes').innerHTML = `<div class="table-wrap">${table((data.latest_outcomes || []).slice(0, 10), [['Decision','decision_id'], ['Horizon','horizon_minutes'], ['Action','action', statusPill], ['Move','move_points'], ['Correct','direction_correct']])}</div>`;
      document.getElementById('backtest').innerHTML = renderBacktest(data.backtest_summary || {});
    }
    async function loadResearchWidgets() {
      const [journal, mixed, indicators] = await Promise.all([
        fetch('/journal-analytics?limit=2000&_=' + Date.now(), { cache: 'no-store' }).then(r => r.json()),
        fetch('/research/mixed-regime-report?_=' + Date.now(), { cache: 'no-store' }).then(r => r.json()),
        fetch('/research/indicator-discovery?_=' + Date.now(), { cache: 'no-store' }).then(r => r.json()),
      ]);
      document.getElementById('agent-scorecard').innerHTML = `<div class="table-wrap">${table((journal.agent_scorecard || []).slice(0, 8), [['Agent','agent'], ['Bias','bias', statusPill], ['Total','total'], ['Winrate','winrate_pct'], ['Avg pts','avg_signed_points'], ['Agree %','final_action_agreement_pct'], ['Blocked supported','blocked_supported']])}</div>`;
      document.getElementById('mixed-regime').innerHTML = `<div class="table-wrap">${table((mixed.best_candidates || []).slice(0, 8), [['Setup','setup'], ['H','horizon_bars'], ['N','sample_count'], ['Direction','preferred_direction', statusPill], ['Avg pts','avg_move_points'], ['Up %','up_rate_pct'], ['Down %','down_rate_pct']])}</div><div class="muted">${text(mixed.implementation_note || '')}</div>`;
      document.getElementById('indicator-discovery').innerHTML = `<div class="table-wrap">${table((indicators.best_candidates || indicators.rows || []).slice(0, 10), [['Indicator','indicator'], ['Rule','rule'], ['Direction','direction', statusPill], ['N','sample_count'], ['Winrate','winrate_pct'], ['Avg pts','avg_move_points'], ['Score','score'], ['Use','recommendation']])}</div><div class="muted">${text(indicators.implementation_note || '')}</div>`;
    }
    load();
    setInterval(load, 30000);
  </script>
</body>
</html>
"""


@app.get("/ui/entry-conditions", response_class=HTMLResponse)
def entry_conditions_ui() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GOLD Entry Conditions</title>
  <style>
    :root { font-family: Arial, sans-serif; --bg:#f3f5f7; --panel:#fff; --line:#d9e0e8; --text:#18212f; --muted:#667085; --good:#067647; --bad:#b42318; --warn:#9a5b00; --brand:#0f766e; }
    * { box-sizing: border-box; }
    body { margin:0; background:var(--bg); color:var(--text); }
    header { padding:14px 18px; background:#172033; color:white; display:flex; justify-content:space-between; align-items:center; gap:12px; }
    header a { color:white; margin-right:10px; text-decoration:none; font-size:13px; }
    main { padding:16px; display:grid; gap:12px; grid-template-columns:repeat(12, 1fr); }
    section { grid-column:span 12; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:14px; }
    h1 { margin:0; font-size:18px; } h2 { margin:0 0 10px; font-size:15px; }
    button { border:0; background:var(--brand); color:white; padding:8px 10px; border-radius:6px; cursor:pointer; }
    .grid { display:grid; grid-template-columns:repeat(4, minmax(130px,1fr)); gap:10px; }
    .cell { border:1px solid #e6ebf1; border-radius:6px; padding:10px; background:#fbfcfe; min-width:0; }
    .label { color:var(--muted); font-size:11px; text-transform:uppercase; }
    .number { margin-top:4px; font-size:18px; font-weight:700; overflow-wrap:anywhere; }
    .muted { color:var(--muted); font-size:12px; }
    .good { color:var(--good); font-weight:700; } .bad { color:var(--bad); font-weight:700; } .warn { color:var(--warn); font-weight:700; }
    .pill { display:inline-block; padding:3px 8px; border-radius:999px; background:#eef2f6; margin:2px 4px 2px 0; font-size:12px; }
    table { width:100%; border-collapse:collapse; font-size:13px; } th, td { text-align:left; padding:8px 7px; border-bottom:1px solid #e8edf3; vertical-align:top; }
    th { color:var(--muted); font-size:11px; text-transform:uppercase; }
    .table-wrap { overflow-x:auto; }
    @media (max-width:800px) { .grid { grid-template-columns:1fr; } header { align-items:flex-start; flex-direction:column; } }
  </style>
</head>
<body>
  <header>
    <div><h1>GOLD Entry Conditions</h1><div id="last-refresh" class="muted">loading...</div></div>
    <nav><a href="/ui">Main dashboard</a><a href="/ui/validation">Validation</a><button onclick="load()">Refresh</button></nav>
  </header>
  <main>
    <section><h2>Current State</h2><div id="summary"></div></section>
    <section><h2>Trigger Levels</h2><div id="setups"></div></section>
    <section><h2>Conditions Bot Is Waiting For</h2><div id="conditions"></div></section>
    <section><h2>Agent Summary</h2><div id="agents"></div></section>
  </main>
  <script>
    function text(value) { return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch])); }
    function cell(label, value, cls = '') { return `<div class="cell"><div class="label">${text(label)}</div><div class="number ${cls}">${text(value)}</div></div>`; }
    function status(value) { return value ? '<span class="good">passed</span>' : '<span class="warn">waiting</span>'; }
    function table(rows, cols) {
      if (!rows || !rows.length) return '<div class="muted">No data</div>';
      return '<div class="table-wrap"><table><thead><tr>' + cols.map(c => `<th>${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + cols.map(c => `<td>${c[2] ? c[2](r[c[1]], r) : text(r[c[1]])}</td>`).join('') + '</tr>').join('') +
        '</tbody></table></div>';
    }
    async function load() {
      const data = await fetch('/entry-conditions?symbol=GOLD&_=' + Date.now(), {cache:'no-store'}).then(r => r.json());
      const levels = data.levels || {};
      document.getElementById('last-refresh').textContent = `updated ${new Date().toLocaleTimeString()}`;
      document.getElementById('summary').innerHTML = `<div class="grid">
        ${cell('Price', data.price ?? 'n/a')}
        ${cell('Latest action', data.latest_action || 'n/a')}
        ${cell('Direction', data.direction || 'n/a')}
        ${cell('Score / threshold', `${text(data.score)} / ${text(data.threshold)}`)}
        ${cell('Waiting count', data.waiting_count ?? 'n/a', Number(data.waiting_count || 0) === 0 ? 'good' : 'warn')}
        ${cell('Support M15', levels.support_m15 ?? 'n/a')}
        ${cell('Resistance M15', levels.resistance_m15 ?? 'n/a')}
        ${cell('ATR M15', levels.atr_m15 ?? 'n/a')}
      </div><div class="muted" style="margin-top:8px">${text(data.risk_reason || '')}</div>`;
      document.getElementById('setups').innerHTML = table(data.setups || [], [
        ['Setup','name'], ['Direction','direction'], ['Trigger','trigger'], ['Points left','remaining_points'], ['Status','active', v => v ? '<span class="good">active</span>' : '<span class="warn">waiting</span>'], ['Note','note']
      ]);
      document.getElementById('conditions').innerHTML = table(data.conditions || [], [
        ['Condition','name'], ['Status','passed', status], ['Current','current'], ['Waiting for','waiting_for']
      ]);
      document.getElementById('agents').innerHTML = table(data.agent_summary || [], [
        ['Agent','agent'], ['Bias','bias'], ['Confidence','confidence'], ['Reason','reason']
      ]);
    }
    load();
    setInterval(load, 30000);
  </script>
</body>
</html>
"""


@app.get("/ui/agents", response_class=HTMLResponse)
def agents_ui() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Agent Keys</title>
  <style>
    :root { color-scheme: light; font-family: Arial, sans-serif; }
    body { margin: 0; background: #f4f6f8; color: #18212f; }
    header { padding: 16px 24px; background: #1e293b; color: white; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    header a { color: white; margin-right: 12px; text-decoration: none; font-size: 13px; }
    button { border: 0; background: #0f766e; color: white; padding: 8px 10px; border-radius: 6px; cursor: pointer; }
    main { padding: 18px; display: grid; grid-template-columns: repeat(12, 1fr); gap: 12px; }
    section { grid-column: span 12; background: white; border: 1px solid #e5eaf1; border-radius: 6px; padding: 14px; }
    .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
    .card { border: 1px solid #e5eaf1; border-radius: 6px; padding: 12px; background: #fbfcfe; min-width: 0; }
    .name { font-size: 16px; font-weight: 700; }
    .key { font-family: Consolas, monospace; overflow-wrap: anywhere; color: #0f766e; margin-top: 5px; }
    .muted { color: #64748b; font-size: 12px; }
    .pill { display: inline-block; margin: 8px 6px 0 0; padding: 4px 8px; border-radius: 999px; background: #e6f4f1; color: #0f766e; font-size: 12px; }
    ul { margin: 8px 0 0; padding-left: 18px; }
    li { margin: 3px 0; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } header { flex-direction: column; align-items: flex-start; } }
  </style>
</head>
<body>
  <header>
    <div><strong>Business Agent Keys</strong><div id="summary" class="muted">loading...</div></div>
    <div><a href="/ui">Main dashboard</a><a href="/ui/agents/corrections">Business corrections</a><a href="/ui/agents/dev-prompts">Dev prompts</a><a href="/ui/agents/backlog">Backlog</a><a href="/ui/journal-analytics">Journal analytics</a><a href="/ui/execution">Execution analytics</a><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section>
      <h2>Active Scaffold</h2>
      <div id="keys"></div>
    </section>
    <section>
      <h2>Agents</h2>
      <div id="agents" class="grid"></div>
    </section>
  </main>
  <script>
    function text(value) {
      return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    }
    function list(items) {
      return '<ul>' + (items || []).map(item => `<li>${text(item)}</li>`).join('') + '</ul>';
    }
    function renderAgent(agent) {
      return `<div class="card">
        <div class="name">${text(agent.agent)}</div>
        <div class="key">${text(agent.key)}</div>
        <div class="muted">${text(agent.status)} | ${text(agent.maturity)}</div>
        <p>${text(agent.role)}</p>
        <div class="muted">Owns</div>${list(agent.owns)}
        <div class="muted">Next actions</div>${list(agent.next_actions)}
      </div>`;
    }
    async function load() {
      const data = await fetch('/agents/business?_=' + Date.now(), { cache: 'no-store' }).then(r => r.json());
      document.getElementById('summary').textContent = `${data.agent_count} agents | ${data.status}`;
      document.getElementById('keys').innerHTML = data.keys.map(key => `<span class="pill">${text(key)}</span>`).join('');
      document.getElementById('agents').innerHTML = data.agents.map(renderAgent).join('');
    }
    load();
  </script>
</body>
</html>
"""


@app.get("/ui/agents/corrections", response_class=HTMLResponse)
def agent_corrections_ui() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Business Corrections</title>
  <style>
    :root { color-scheme: light; font-family: Arial, sans-serif; }
    body { margin: 0; background: #f4f6f8; color: #18212f; }
    header { padding: 16px 24px; background: #1e293b; color: white; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    header a { color: white; margin-right: 12px; text-decoration: none; font-size: 13px; }
    button { border: 0; background: #0f766e; color: white; padding: 8px 10px; border-radius: 6px; cursor: pointer; }
    main { padding: 18px; display: grid; grid-template-columns: repeat(12, 1fr); gap: 12px; }
    section { grid-column: span 12; background: white; border: 1px solid #e5eaf1; border-radius: 6px; padding: 14px; }
    .span-4 { grid-column: span 4; }
    .span-8 { grid-column: span 8; }
    .value { font-size: 22px; font-weight: 700; }
    .muted { color: #64748b; font-size: 12px; }
    .pill { display: inline-block; margin: 4px 6px 0 0; padding: 4px 8px; border-radius: 999px; background: #e6f4f1; color: #0f766e; font-size: 12px; }
    .pending { background: #fff4e5; color: #9a5b00; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid #e5eaf1; vertical-align: top; }
    @media (max-width: 860px) { .span-4, .span-8 { grid-column: span 12; } header { flex-direction: column; align-items: flex-start; } }
  </style>
</head>
<body>
  <header>
    <div><strong>Business Corrections</strong><div id="summary" class="muted">loading...</div></div>
    <div><a href="/ui">Main dashboard</a><a href="/ui/agents">Agent keys</a><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section class="span-4"><h2>Risk Strategy</h2><div id="risk-strategy"></div></section>
    <section class="span-4"><h2>Research</h2><div id="research"></div></section>
    <section class="span-4"><h2>Journal</h2><div id="journal"></div></section>
    <section class="span-12"><h2>Corrections</h2><div id="corrections"></div></section>
  </main>
  <script>
    function text(value) {
      return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    }
    function rows(obj) {
      return Object.entries(obj || {}).map(([k, v]) => `<div><span class="muted">${text(k)}</span><div>${text(Array.isArray(v) ? v.join(', ') : v)}</div></div>`).join('');
    }
    function table(items) {
      if (!items || !items.length) return '<div class="muted">No corrections</div>';
      return '<table><thead><tr><th>Agent</th><th>Status</th><th>Correction</th><th>Reason</th><th>Guardrail</th></tr></thead><tbody>' +
        items.map(item => `<tr>
          <td><strong>${text(item.agent)}</strong><div class="muted">${text(item.key)}</div></td>
          <td><span class="pill ${item.applied ? '' : 'pending'}">${text(item.status)}</span></td>
          <td>${text(item.correction)}</td>
          <td>${text(item.reason)}</td>
          <td>${text(item.guardrail)}</td>
        </tr>`).join('') +
        '</tbody></table>';
    }
    async function load() {
      const data = await fetch('/agents/business/corrections?_=' + Date.now(), { cache: 'no-store' }).then(r => r.json());
      document.getElementById('summary').textContent = data.status;
      document.getElementById('risk-strategy').innerHTML = rows(data.risk_strategy);
      document.getElementById('research').innerHTML = rows(data.research);
      document.getElementById('journal').innerHTML = rows(data.journal);
      document.getElementById('corrections').innerHTML = table(data.corrections);
    }
    load();
    setInterval(load, 30000);
  </script>
</body>
</html>
"""


@app.get("/ui/agents/dev-prompts", response_class=HTMLResponse)
def agent_dev_prompts_ui() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Development Prompts</title>
  <style>
    :root { color-scheme: light; font-family: Arial, sans-serif; }
    body { margin: 0; background: #f4f6f8; color: #18212f; }
    header { padding: 16px 24px; background: #1e293b; color: white; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    header a { color: white; margin-right: 12px; text-decoration: none; font-size: 13px; }
    button { border: 0; background: #0f766e; color: white; padding: 8px 10px; border-radius: 6px; cursor: pointer; }
    main { padding: 18px; display: grid; grid-template-columns: repeat(12, 1fr); gap: 12px; }
    section { grid-column: span 12; background: white; border: 1px solid #e5eaf1; border-radius: 6px; padding: 14px; }
    .prompt { border: 1px solid #e5eaf1; border-radius: 6px; padding: 12px; background: #fbfcfe; margin-bottom: 12px; }
    .meta { color: #64748b; font-size: 12px; }
    .pill { display: inline-block; margin: 4px 6px 0 0; padding: 4px 8px; border-radius: 999px; background: #e6f4f1; color: #0f766e; font-size: 12px; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #101828; color: #f8fafc; padding: 12px; border-radius: 6px; font-size: 12px; line-height: 1.45; }
    @media (max-width: 860px) { header { flex-direction: column; align-items: flex-start; } main { padding: 10px; } }
  </style>
</head>
<body>
  <header>
    <div><strong>Development Prompts</strong><div id="summary" class="meta">loading...</div></div>
    <div><a href="/ui">Main dashboard</a><a href="/ui/agents">Agent keys</a><a href="/ui/agents/corrections">Business corrections</a><a href="/ui/agents/backlog">Backlog</a><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section>
      <h2>Context</h2>
      <pre id="context">loading...</pre>
    </section>
    <section>
      <h2>Agent Prompts</h2>
      <div id="prompts"></div>
    </section>
  </main>
  <script>
    function text(value) {
      return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    }
    function renderPrompt(item) {
      const sources = (item.context_sources || []).map(source => `<span class="pill">${text(source)}</span>`).join('');
      const guardrails = (item.guardrails || []).map(rule => `<span class="pill">${text(rule)}</span>`).join('');
      return `<div class="prompt">
        <h3>${text(item.title)}</h3>
        <div class="meta">${text(item.agent)} | ${text(item.key)} | priority ${text(item.priority)}</div>
        <div>${sources}</div>
        <pre>${text(item.prompt)}</pre>
        <div class="meta">Expected code change: ${text(item.expected_code_change)}</div>
        <div>${guardrails}</div>
      </div>`;
    }
    async function load() {
      const data = await fetch('/agents/business/dev-prompts?symbol=GOLD&_=' + Date.now(), { cache: 'no-store' }).then(r => r.json());
      document.getElementById('summary').textContent = `${data.prompt_count} prompts | ${data.status}`;
      document.getElementById('context').textContent = JSON.stringify(data.context, null, 2);
      document.getElementById('prompts').innerHTML = (data.prompts || []).map(renderPrompt).join('');
    }
    load();
    setInterval(load, 30000);
  </script>
</body>
</html>
"""


@app.get("/ui/agents/backlog", response_class=HTMLResponse)
def agent_backlog_ui() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Supervisor Backlog</title>
  <style>
    :root { color-scheme: light; font-family: Arial, sans-serif; }
    body { margin: 0; background: #f4f6f8; color: #18212f; }
    header { padding: 16px 24px; background: #1e293b; color: white; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    header a { color: white; margin-right: 12px; text-decoration: none; font-size: 13px; }
    button { border: 0; background: #0f766e; color: white; padding: 8px 10px; border-radius: 6px; cursor: pointer; }
    main { padding: 18px; display: grid; grid-template-columns: repeat(12, 1fr); gap: 12px; }
    section { grid-column: span 12; background: white; border: 1px solid #e5eaf1; border-radius: 6px; padding: 14px; }
    .span-4 { grid-column: span 4; }
    .value { font-size: 22px; font-weight: 700; }
    .muted { color: #64748b; font-size: 12px; }
    .item { border: 1px solid #e5eaf1; border-radius: 6px; padding: 12px; background: #fbfcfe; margin-bottom: 12px; }
    .rank { color: #0f766e; font-weight: 700; }
    .pill { display: inline-block; margin: 4px 6px 0 0; padding: 4px 8px; border-radius: 999px; background: #e6f4f1; color: #0f766e; font-size: 12px; }
    .critical { background: #fee4e2; color: #b42318; }
    .high { background: #fff4e5; color: #9a5b00; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #101828; color: #f8fafc; padding: 12px; border-radius: 6px; font-size: 12px; line-height: 1.45; }
    ul { margin: 8px 0 0; padding-left: 18px; }
    li { margin: 4px 0; }
    @media (max-width: 860px) { .span-4 { grid-column: span 12; } header { flex-direction: column; align-items: flex-start; } main { padding: 10px; } }
  </style>
</head>
<body>
  <header>
    <div><strong>Supervisor Backlog</strong><div id="summary" class="muted">loading...</div></div>
    <div><a href="/ui">Main dashboard</a><a href="/ui/agents">Agent keys</a><a href="/ui/agents/dev-prompts">Dev prompts</a><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section class="span-4"><h2>Top Blocker</h2><div id="top-blocker" class="value">...</div><div id="top-blocker-meta" class="muted"></div></section>
    <section class="span-4"><h2>Execution</h2><div id="execution" class="value">...</div><div id="execution-meta" class="muted"></div></section>
    <section class="span-4"><h2>Research</h2><div id="research" class="value">...</div><div id="research-meta" class="muted"></div></section>
    <section><h2>Ranked Development Backlog</h2><div id="items"></div></section>
    <section><h2>Context</h2><pre id="context">loading...</pre></section>
  </main>
  <script>
    function text(value) {
      return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    }
    function list(items) {
      return '<ul>' + (items || []).map(item => `<li>${text(item)}</li>`).join('') + '</ul>';
    }
    function priorityClass(value) {
      if (value === 'critical') return 'critical';
      if (value === 'high') return 'high';
      return '';
    }
    function renderItem(item) {
      return `<div class="item">
        <div><span class="rank">#${text(item.rank)}</span> <strong>${text(item.title)}</strong></div>
        <div><span class="pill ${priorityClass(item.priority)}">${text(item.priority)}</span><span class="pill">${text(item.owner_agent)}</span><span class="pill">${text(item.linked_prompt_key)}</span></div>
        <div class="muted">Evidence</div>${list(item.evidence)}
        <div class="muted">Acceptance criteria</div>${list(item.acceptance_criteria)}
      </div>`;
    }
    async function load() {
      const data = await fetch('/agents/business/backlog?symbol=GOLD&_=' + Date.now(), { cache: 'no-store' }).then(r => r.json());
      const ctx = data.context || {};
      const top = data.top_blocker || {};
      const execution = ctx.execution || {};
      const research = ctx.research || {};
      document.getElementById('summary').textContent = `${data.item_count} items | ${data.status}`;
      document.getElementById('top-blocker').textContent = top.category || 'n/a';
      document.getElementById('top-blocker-meta').textContent = top.share_pct == null ? '' : `${top.count}/${top.blocked_count} blocked, ${top.share_pct}%`;
      document.getElementById('execution').textContent = `${execution.accepted ?? 0}/${execution.total ?? 0}`;
      document.getElementById('execution-meta').textContent = `rejected ${execution.rejected ?? 0}, missing telemetry ${execution.missing_telemetry ?? 0}`;
      document.getElementById('research').textContent = `${research.backtest_return_pct ?? 'n/a'}%`;
      document.getElementById('research-meta').textContent = `DD ${research.backtest_max_drawdown_pct ?? 'n/a'}%, 2026 ${research.walk_forward_forward_2026 ?? 'n/a'}`;
      document.getElementById('items').innerHTML = (data.items || []).map(renderItem).join('');
      document.getElementById('context').textContent = JSON.stringify(ctx, null, 2);
    }
    load();
    setInterval(load, 30000);
  </script>
</body>
</html>
"""


@app.get("/execution-analytics")
def execution_analytics(response: Response, limit: int = 100) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(_journal.execution_analytics(limit=max(1, min(limit, 500))))


@app.get("/journal-analytics")
def journal_analytics(response: Response, limit: int = 1000) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(_journal.journal_analytics(limit=max(1, min(limit, 10_000))))


@app.get("/strategy/quality")
def strategy_quality(response: Response, limit: int = 2000) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(_journal.signal_quality_report(limit=max(1, min(limit, 10_000))))


@app.post("/strategy/auto-optimize")
def strategy_auto_optimize(response: Response, limit: int = 2000) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    report = optimize_live_profile(journal=_journal, limit=max(1, min(limit, 10_000)))
    save_auto_optimizer_report(report)
    return _to_json(report)


@app.get("/deals/analytics")
def deal_analytics(
    response: Response,
    limit: int = 100,
    bot_only: bool = True,
    current_only: bool = True,
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(_journal.deal_analytics(limit=max(1, min(limit, 500)), bot_only=bot_only, current_only=current_only))


@app.post("/mt5/deals/sync")
def mt5_deals_sync(response: Response, symbol: str = "GOLD", days: int = 30, bot_only: bool = True) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    result = sync_mt5_deals(symbol=symbol, days=max(1, min(days, 365)), journal=_journal, bot_only=bot_only)
    return {
        "status": "synced",
        "sync": _to_json(result),
        "deals": _to_json(_journal.deal_analytics(limit=100, current_only=True)),
        "all_journal_deals": _to_json(_journal.deal_analytics(limit=100, current_only=False)),
    }


@app.get("/validation/live-vs-backtest")
def live_vs_backtest_validation(response: Response, limit: int = 2000) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_live_vs_backtest_report(_journal, limit=max(1, min(limit, 10_000))))


@app.get("/research/mixed-regime-report")
def mixed_regime_report(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_mixed_regime_report())


@app.get("/research/indicator-discovery")
def indicator_discovery(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_indicator_discovery_report())


@app.get("/research/strategy-miner")
def strategy_miner(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_strategy_miner_report(use_cache=False))


@app.get("/research/agent-cluster-correlation")
def agent_cluster_correlation(response: Response, limit: int = 5000) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_agent_cluster_correlation_report(limit=max(1, min(limit, 20_000))))


@app.get("/research/strategy-lab-v2")
def strategy_lab_v2(response: Response, top_n: int = 5) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_strategy_lab_v2_report(top_n=max(1, min(top_n, 20))))


@app.get("/research/promotion-gate")
def promotion_gate(response: Response, top_n: int = 5) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_promotion_gate_report(top_n=max(1, min(top_n, 20))))


@app.get("/research/forward-m1-lab")
def forward_m1_lab(response: Response, top_n: int = 20) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_forward_m1_lab_report(top_n=max(1, min(top_n, 50))))


@app.get("/research/shadow-tracker")
def shadow_tracker(response: Response, top_n: int = 20, limit: int = 5000) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_shadow_tracker_report(top_n=max(1, min(top_n, 50)), limit=max(1, min(limit, 20_000))))


@app.get("/research/combo-veto-simulator")
def combo_veto_simulator(response: Response, min_combo_sample: int = 5, bad_winrate_pct: float = 45.0) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(
        build_combo_veto_simulator_report(
            min_combo_sample=max(2, min(min_combo_sample, 100)),
            bad_winrate_pct=max(0.0, min(bad_winrate_pct, 100.0)),
        )
    )


@app.get("/research/mean-reversion-replay")
def mean_reversion_replay(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_mean_reversion_replay_report())


@app.get("/ui/research/strategy-miner", response_class=HTMLResponse)
def strategy_miner_ui() -> str:
    return """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Strategy Miner</title>
  <style>
    :root { font-family: Arial, sans-serif; color-scheme: light; }
    body { margin:0; background:#f4f6f8; color:#18212f; }
    header { padding:16px 24px; background:#172033; color:white; display:flex; justify-content:space-between; gap:12px; align-items:center; }
    header a { color:white; margin-right:12px; text-decoration:none; font-size:13px; }
    button { border:0; background:#0f766e; color:white; padding:8px 10px; border-radius:6px; cursor:pointer; }
    main { padding:16px; display:grid; gap:12px; grid-template-columns:repeat(12,1fr); }
    section { grid-column:span 12; background:white; border:1px solid #d9e0e8; border-radius:8px; padding:14px; }
    .span-3 { grid-column:span 3; }
    .span-6 { grid-column:span 6; }
    .value { font-size:24px; font-weight:700; }
    .muted { color:#667085; font-size:12px; }
    .good { color:#067647; font-weight:700; }
    .bad { color:#b42318; font-weight:700; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th,td { text-align:left; padding:8px 7px; border-bottom:1px solid #e8edf3; vertical-align:top; }
    th { color:#667085; font-size:11px; text-transform:uppercase; }
    @media(max-width:900px){ .span-3,.span-6{grid-column:span 12;} header{flex-direction:column; align-items:flex-start;} }
  </style>
</head>
<body>
  <header>
    <div><strong>Strategy Miner</strong><div id="status" class="muted">loading...</div></div>
    <div><a href="/ui">Dashboard</a><a href="/ui/research/indicator-discovery">Indicators</a><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section class="span-3"><h2>Candidates</h2><div id="candidates" class="value">...</div><div class="muted">rules mined from history</div></section>
    <section class="span-3"><h2>Approved</h2><div id="approved" class="value">...</div><div class="muted">survived train/validation/forward</div></section>
    <section class="span-3"><h2>Rows</h2><div id="rows" class="value">...</div><div id="coverage" class="muted"></div></section>
    <section class="span-3"><h2>Cost</h2><div id="cost" class="value">...</div><div class="muted">estimated points per trade</div></section>
    <section><h2>Top Rules</h2><div id="table"></div></section>
    <section class="span-6"><h2>Self-development Queue</h2><div id="queue"></div></section>
    <section class="span-6"><h2>Method</h2><div id="method"></div></section>
  </main>
  <script>
    function text(value) { return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch])); }
    function table(rows) {
      if (!rows || !rows.length) return '<div class="muted">No mined rules yet</div>';
      const cols = [
        ['Rule','rule_key'], ['Family','family'], ['Dir','direction'], ['Score','score'],
        ['Train','train'], ['Val','validation'], ['Forward','forward'], ['Use','recommendation'], ['Why','rationale']
      ];
      return '<table><thead><tr>' + cols.map(c => `<th>${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + cols.map(c => {
          const v = r[c[1]];
          if (v && typeof v === 'object') return `<td>${text(v.sample_count)} / ${text(v.avg_net_points)} pts / ${text(v.winrate_pct)}%</td>`;
          const cls = c[1] === 'recommendation' && v === 'candidate' ? 'good' : c[1] === 'recommendation' && v === 'reject' ? 'bad' : '';
          return `<td class="${cls}">${text(v)}</td>`;
        }).join('') + '</tr>').join('') + '</tbody></table>';
    }
    function queue(rows) {
      if (!rows || !rows.length) return '<div class="muted">No queue</div>';
      return '<table><thead><tr><th>Priority</th><th>Rule</th><th>Prompt</th></tr></thead><tbody>' +
        rows.map(r => `<tr><td>${text(r.priority)}</td><td>${text(r.rule_key)}</td><td>${text(r.prompt)}</td></tr>`).join('') +
        '</tbody></table>';
    }
    async function load() {
      document.getElementById('status').textContent = 'running...';
      const data = await fetch('/research/strategy-miner?_=' + Date.now(), {cache:'no-store'}).then(r => r.json());
      const coverage = data.data_coverage || {};
      const method = data.method || {};
      document.getElementById('status').textContent = data.status || 'done';
      document.getElementById('candidates').textContent = data.candidate_count ?? 'n/a';
      document.getElementById('approved').textContent = data.approved_candidate_count ?? 'n/a';
      document.getElementById('rows').textContent = coverage.price_rows ?? 'n/a';
      document.getElementById('coverage').textContent = `${coverage.price_start || ''} -> ${coverage.price_end || ''}`;
      document.getElementById('cost').textContent = method.estimated_cost_points ?? 'n/a';
      document.getElementById('table').innerHTML = table((data.top_candidates || []).slice(0, 30));
      document.getElementById('queue').innerHTML = queue(data.self_development_queue || []);
      document.getElementById('method').innerHTML = `<div class="muted">${text(method.principle || '')}</div><pre>${text(JSON.stringify(method, null, 2))}</pre>`;
    }
    load();
  </script>
</body>
</html>
"""


@app.get("/research/profit-lab")
def profit_lab(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(build_profit_lab_report(use_cache=False))


@app.get("/ui/setups", response_class=HTMLResponse)
def setups_ui() -> str:
    """Setup Evidence dashboard — Codex 17:04 P4 #8 ownership.

    Shows live setup_identity inventory + per-trade cost benchmark.
    Placeholder banner when supervisor has not yet picked up the
    setup_identity-aware aggregator (decisions_with_setup_identity = 0).
    """
    return """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Setup Evidence — XAUUSD</title>
  <style>
    body { margin:0; font-family:Arial,sans-serif; background:#f4f6f8; color:#18212f; }
    header { background:#172033; color:#fff; padding:14px 22px; display:flex; gap:12px; align-items:center; }
    header a { color:#fff; text-decoration:none; font-size:13px; margin-right:12px; }
    main { padding:18px; display:grid; gap:14px; grid-template-columns:repeat(12,1fr); }
    section { grid-column:span 12; background:#fff; border:1px solid #d9e0e8; border-radius:8px; padding:14px; }
    .span-6 { grid-column:span 6; }
    h1 { font-size:18px; margin:0 12px 0 0; }
    h2 { font-size:14px; margin:0 0 10px; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th,td { padding:7px 9px; border-bottom:1px solid #e8edf3; text-align:left; vertical-align:top; }
    th { font-size:11px; text-transform:uppercase; color:#667085; }
    .muted { color:#667085; font-size:12px; }
    .pill { display:inline-block; padding:2px 8px; border-radius:10px; font-size:11px; }
    .pill.cand { background:#fef3c7; color:#854d0e; }
    .pill.prom { background:#dcfce7; color:#166534; }
    .pill.shad { background:#dbeafe; color:#1e40af; }
    .pill.quar { background:#fee2e2; color:#b91c1c; }
    .banner { padding:10px 14px; border-radius:6px; margin-bottom:10px; background:#fef3c7; color:#854d0e; font-size:13px; }
    .banner.ok { background:#dcfce7; color:#166534; }
    code { font-family:ui-monospace,monospace; font-size:12px; background:#f1f5f9; padding:1px 5px; border-radius:3px; }
    @media(max-width:900px){.span-6{grid-column:span 12;}}
  </style>
</head>
<body>
<header>
  <h1>Setup Evidence</h1>
  <a href="/ui">← Dashboard</a>
  <a href="/ui/research/profit-lab">Profit Lab</a>
  <a href="/ui/research/strategy-miner">Strategy Miner</a>
</header>
<main>
  <section>
    <div id="status-banner" class="banner">Loading…</div>
    <p class="muted">Codex 17:04 P0 #1: каждый live signal получает <code>setup_id</code>. Promotion статусы (candidate → shadow → promoted → quarantined) выставляются Codex <code>promotion_gate.py</code> когда тот landed.</p>
  </section>
  <section class="span-6">
    <h2>Setup library</h2>
    <div class="muted" id="setup-meta">—</div>
    <table id="setup-table">
      <thead><tr><th>Setup id</th><th>Status</th><th>Decisions</th><th>WR</th><th>Net PnL</th><th>Last seen</th></tr></thead>
      <tbody><tr><td colspan="6" class="muted">Loading…</td></tr></tbody>
    </table>
  </section>
  <section class="span-6">
    <h2>Cost benchmark (local XM vs future ECN baseline)</h2>
    <div class="muted" id="cost-meta">—</div>
    <table id="cost-table">
      <thead><tr><th>Slice</th><th>Trades</th><th>Avg cost</th><th>Spread</th><th>Drag %</th></tr></thead>
      <tbody><tr><td colspan="5" class="muted">Loading…</td></tr></tbody>
    </table>
  </section>
</main>
<script>
const fmt = x => (x===null||x===undefined)?'—':(typeof x === 'number' ? (Math.abs(x)>=1?x.toFixed(2):x.toFixed(4)) : String(x));
async function loadSetups(){
  const r = await fetch('/research/setups?limit=2000');
  if(!r.ok){ document.getElementById('status-banner').textContent='setup endpoint error '+r.status; return; }
  const j = await r.json();
  const banner = document.getElementById('status-banner');
  if((j.decisions_with_setup_identity||0)===0){
    banner.className='banner';
    banner.innerHTML='<b>Waiting for setup_identity in journal.</b> Codex shipped <code>core/setup_identity.py</code>; supervisor restart picks it up. '+j.decisions_scanned+' decisions предшествуют этому коду.';
  } else {
    banner.className='banner ok';
    banner.textContent='setup_identity active — '+j.decisions_with_setup_identity+'/'+j.decisions_scanned+' decisions tagged, '+j.distinct_setups+' distinct setups.';
  }
  document.getElementById('setup-meta').textContent='Distinct setups: '+j.distinct_setups+' • Decisions scanned: '+j.decisions_scanned;
  const tb = document.querySelector('#setup-table tbody');
  if(!(j.setups||[]).length){
    tb.innerHTML='<tr><td colspan="6" class="muted">No setup_identity rows yet. Restart supervisor to pick up Codex aggregator change.</td></tr>';
    return;
  }
  const pillClass = (st) => ({
    'promoted':'prom','shadow':'shad','quarantined':'quar','rejected':'quar'
  })[st] || 'cand';
  tb.innerHTML = j.setups.slice(0,30).map(s => `
    <tr>
      <td><code>${s.setup_id}</code></td>
      <td><span class="pill ${pillClass(s.status)}">${s.status||'candidate'}</span>${s.risk_tier?' <span class="muted">'+s.risk_tier+'</span>':''}</td>
      <td>${s.decisions}</td>
      <td>${fmt(s.winrate_pct)}%</td>
      <td>${fmt(s.net_pnl)}</td>
      <td class="muted">${s.last_seen||'—'}</td>
    </tr>
  `).join('');
}
async function loadCost(){
  const r = await fetch('/research/cost-benchmark?limit=500');
  if(!r.ok){ return; }
  const j = await r.json();
  document.getElementById('cost-meta').textContent='Total trades: '+j.sample_trades+' • Avg cost/trade: $'+fmt(j.all.avg_cost_per_trade)+' • Drag: '+fmt(j.all.cost_drag_pct_of_gross)+'%';
  const rows = [{key:'ALL',...j.all}, ...(j.by_session||[]).map(r=>({...r,key:'session: '+r.key})), ...(j.by_direction||[]).map(r=>({...r,key:'dir: '+r.key}))];
  document.querySelector('#cost-table tbody').innerHTML = rows.map(r => `
    <tr>
      <td>${r.key}</td>
      <td>${r.trades}</td>
      <td>$${fmt(r.avg_cost_per_trade)}</td>
      <td>${fmt(r.avg_spread_at_send)}</td>
      <td>${fmt(r.cost_drag_pct_of_gross)}%</td>
    </tr>
  `).join('');
}
loadSetups(); loadCost();
</script>
</body></html>
"""


@app.get("/ui/research/profit-lab", response_class=HTMLResponse)
def profit_lab_ui() -> str:
    return """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Profit Lab</title>
  <style>
    :root { font-family: Arial, sans-serif; color-scheme: light; }
    body { margin:0; background:#f4f6f8; color:#18212f; }
    header { padding:16px 24px; background:#172033; color:white; display:flex; justify-content:space-between; gap:12px; align-items:center; }
    header a { color:white; margin-right:12px; text-decoration:none; font-size:13px; }
    button { border:0; background:#0f766e; color:white; padding:8px 10px; border-radius:6px; cursor:pointer; }
    main { padding:16px; display:grid; gap:12px; grid-template-columns:repeat(12,1fr); }
    section { grid-column:span 12; background:white; border:1px solid #d9e0e8; border-radius:8px; padding:14px; }
    .span-3 { grid-column:span 3; }
    .span-6 { grid-column:span 6; }
    .value { font-size:24px; font-weight:700; }
    .muted { color:#667085; font-size:12px; }
    .good { color:#067647; font-weight:700; }
    .warn { color:#b54708; font-weight:700; }
    .bad { color:#b42318; font-weight:700; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th,td { text-align:left; padding:8px 7px; border-bottom:1px solid #e8edf3; vertical-align:top; }
    th { color:#667085; font-size:11px; text-transform:uppercase; }
    @media(max-width:900px){ .span-3,.span-6{grid-column:span 12;} header{flex-direction:column; align-items:flex-start;} }
  </style>
</head>
<body>
  <header>
    <div><strong>Profit Lab</strong><div id="status" class="muted">loading...</div></div>
    <div><a href="/ui">Dashboard</a><a href="/ui/research/strategy-miner">Strategy Miner</a><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section class="span-3"><h2>Tested</h2><div id="tested" class="value">...</div><div class="muted">strategy candidates</div></section>
    <section class="span-3"><h2>80%+</h2><div id="high-precision" class="value">...</div><div class="muted">high precision candidates</div></section>
    <section class="span-3"><h2>Promote</h2><div id="promote" class="value">...</div><div class="muted">shadow/quarantine only</div></section>
    <section class="span-3"><h2>Shadow</h2><div id="shadow" class="value">...</div><div class="muted">watch candidates</div></section>
    <section><h2>Promotion Gate</h2><div id="promotions"></div></section>
    <section class="span-6"><h2>NO_TRADE Gates</h2><div id="gates"></div></section>
    <section class="span-6"><h2>Promotion Queue</h2><div id="queue"></div></section>
  </main>
  <script>
    function text(value) { return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch])); }
    function verdict(v) {
      const cls = v === 'promote' ? 'good' : v === 'shadow' ? 'warn' : 'bad';
      return `<span class="${cls}">${text(v)}</span>`;
    }
    function table(rows, cols) {
      if (!rows || !rows.length) return '<div class="muted">No rows</div>';
      return '<table><thead><tr>' + cols.map(c => `<th>${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + cols.map(c => `<td>${c[2] ? c[2](r[c[1]], r) : text(r[c[1]])}</td>`).join('') + '</tr>').join('') +
        '</tbody></table>';
    }
    async function load() {
      document.getElementById('status').textContent = 'running...';
      const data = await fetch('/research/profit-lab?_=' + Date.now(), {cache:'no-store'}).then(r => r.json());
      const method = data.method || {};
      document.getElementById('status').textContent = `${data.status || 'done'} | target ${method.target_winrate_pct ?? 80}%`;
      document.getElementById('tested').textContent = data.tested_candidate_count ?? 'n/a';
      document.getElementById('high-precision').textContent = data.high_precision_count ?? 'n/a';
      document.getElementById('promote').textContent = data.promote_count ?? 'n/a';
      document.getElementById('shadow').textContent = data.shadow_count ?? 'n/a';
      document.getElementById('promotions').innerHTML = table((data.top_promotions || []).slice(0, 20), [
        ['Rule','rule_key'], ['Dir','direction'], ['Family','family'], ['Verdict','promotion_verdict', verdict],
        ['Winrate','avg_window_winrate_pct'], ['Worst WR','worst_window_winrate_pct'], ['Avg pts','avg_window_points'],
        ['Worst pts','worst_window_points'], ['Pass','pass_rate_pct'], ['Why','rationale']
      ]);
      document.getElementById('gates').innerHTML = table(data.no_trade_gates || [], [
        ['Action','action'], ['Rule','rule_key'], ['Dir','direction'], ['Winrate','avg_window_winrate_pct'],
        ['Avg pts','avg_window_points'], ['Reason','reason']
      ]);
      document.getElementById('queue').innerHTML = table(data.promotion_queue || [], [
        ['Priority','priority'], ['Rule','rule_key'], ['Verdict','verdict'], ['Prompt','prompt']
      ]);
    }
    load();
  </script>
</body>
</html>
"""


@app.get("/ui/research/indicator-discovery", response_class=HTMLResponse)
def indicator_discovery_ui() -> str:
    return """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Indicator Discovery</title>
  <style>
    :root { font-family: Arial, sans-serif; color-scheme: light; }
    body { margin:0; background:#f4f6f8; color:#18212f; }
    header { padding:16px 24px; background:#172033; color:white; display:flex; justify-content:space-between; gap:12px; align-items:center; }
    header a { color:white; margin-right:12px; text-decoration:none; font-size:13px; }
    button { border:0; background:#0f766e; color:white; padding:8px 10px; border-radius:6px; cursor:pointer; }
    main { padding:16px; display:grid; gap:12px; grid-template-columns:repeat(12,1fr); }
    section { grid-column:span 12; background:white; border:1px solid #d9e0e8; border-radius:8px; padding:14px; }
    .span-4 { grid-column:span 4; }
    .value { font-size:24px; font-weight:700; }
    .muted { color:#667085; font-size:12px; }
    .good { color:#067647; font-weight:700; }
    .warn { color:#9a5b00; font-weight:700; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th,td { text-align:left; padding:8px 7px; border-bottom:1px solid #e8edf3; vertical-align:top; }
    th { color:#667085; font-size:11px; text-transform:uppercase; }
    @media(max-width:900px){ .span-4{grid-column:span 12;} header{flex-direction:column; align-items:flex-start;} }
  </style>
</head>
<body>
  <header>
    <div><strong>Indicator Discovery</strong><div id="status" class="muted">loading...</div></div>
    <div><a href="/ui">Dashboard</a><a href="/ui/research/gold-strategy-lab">Gold Lab</a><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section class="span-4"><h2>Price rows</h2><div id="rows" class="value">...</div><div id="coverage" class="muted"></div></section>
    <section class="span-4"><h2>Best candidates</h2><div id="candidates" class="value">...</div><div class="muted">historical indicator rules</div></section>
    <section class="span-4"><h2>Forward horizon</h2><div id="horizon" class="value">...</div><div class="muted">M15 bars</div></section>
    <section><h2>Live integrations</h2><div id="integrations"></div></section>
    <section><h2>Model-ranked indicators</h2><div id="table"></div><div id="note" class="muted"></div></section>
  </main>
  <script>
    function text(value) { return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch])); }
    function table(rows) {
      if (!rows || !rows.length) return '<div class="muted">No discovered candidates yet</div>';
      const cols = [['Indicator','indicator'], ['Rule','rule'], ['Direction','direction'], ['N','sample_count'], ['Winrate','winrate_pct'], ['Avg pts','avg_move_points'], ['Score','score'], ['Use','recommendation']];
      return '<table><thead><tr>' + cols.map(c => `<th>${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + cols.map(c => `<td>${text(r[c[1]])}</td>`).join('') + '</tr>').join('') + '</tbody></table>';
    }
    function integrations(rows) {
      if (!rows || !rows.length) return '<div class="muted">No live integrations</div>';
      const cols = [['Agent','agent'], ['Rule','rule'], ['Direction','direction'], ['Status','status'], ['Notes','notes']];
      return '<table><thead><tr>' + cols.map(c => `<th>${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + cols.map(c => `<td>${text(r[c[1]])}</td>`).join('') + '</tr>').join('') + '</tbody></table>';
    }
    async function load() {
      document.getElementById('status').textContent = 'running...';
      const data = await fetch('/research/indicator-discovery?_=' + Date.now(), {cache:'no-store'}).then(r => r.json());
      const coverage = data.data_coverage || {};
      document.getElementById('status').textContent = data.status || 'done';
      document.getElementById('rows').textContent = coverage.price_rows ?? 'n/a';
      document.getElementById('coverage').textContent = `${coverage.price_start || ''} -> ${coverage.price_end || ''}`;
      document.getElementById('candidates').textContent = (data.best_candidates || []).length;
      document.getElementById('horizon').textContent = coverage.forward_horizon_bars ?? 'n/a';
      document.getElementById('integrations').innerHTML = integrations(data.live_integrations || []);
      document.getElementById('table').innerHTML = table((data.best_candidates || data.rows || []).slice(0, 30));
      document.getElementById('note').textContent = data.implementation_note || '';
    }
    load();
  </script>
</body>
</html>
"""


@app.get("/ui/validation", response_class=HTMLResponse)
def live_validation_ui() -> str:
    return """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Live vs Backtest</title>
  <style>
    :root { font-family: Arial, sans-serif; color-scheme: light; }
    body { margin: 0; background: #f4f6f8; color: #18212f; }
    header { padding: 16px 24px; background: #172033; color: white; display:flex; justify-content:space-between; gap:12px; align-items:center; }
    header a { color:white; margin-right:12px; text-decoration:none; font-size:13px; }
    button { border:0; background:#0f766e; color:white; padding:8px 10px; border-radius:6px; cursor:pointer; }
    main { padding:16px; display:grid; gap:12px; grid-template-columns:repeat(12,1fr); }
    section { grid-column:span 12; background:white; border:1px solid #d9e0e8; border-radius:8px; padding:14px; }
    .span-4 { grid-column:span 4; }
    .value { font-size:24px; font-weight:700; }
    .muted { color:#667085; font-size:12px; }
    .good { color:#067647; font-weight:700; }
    .bad { color:#b42318; font-weight:700; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th,td { text-align:left; padding:8px 7px; border-bottom:1px solid #e8edf3; vertical-align:top; }
    @media(max-width:900px){ .span-4{grid-column:span 12;} header{flex-direction:column; align-items:flex-start;} }
  </style>
</head>
<body>
  <header>
    <div><strong>Live vs Backtest</strong><div id="summary" class="muted">loading...</div></div>
    <div><a href="/ui">Dashboard</a><a href="/ui/journal-analytics">Journal</a><button onclick="syncDeals()">Sync MT5 deals</button><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section class="span-4"><h2>Verdict</h2><div id="verdict" class="value">...</div><div class="muted">готовность к масштабированию</div></section>
    <section class="span-4"><h2>MT5 Deals PnL</h2><div id="pnl" class="value">...</div><div id="pnl-meta" class="muted"></div></section>
    <section class="span-4"><h2>Forward 2026</h2><div id="forward" class="value">...</div><div id="forward-meta" class="muted"></div></section>
    <section><h2>Checks</h2><div id="checks"></div></section>
    <section><h2>Live Quality</h2><pre id="live"></pre></section>
  </main>
  <script>
    function text(value){ return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch])); }
    function table(rows){
      if(!rows || !rows.length) return '<div class="muted">Нет данных</div>';
      return '<table><thead><tr><th>Check</th><th>Status</th><th>Value</th><th>Target</th><th>Reason</th></tr></thead><tbody>' +
        rows.map(r => `<tr><td>${text(r.name)}</td><td class="${r.passed ? 'good' : 'bad'}">${r.passed ? 'passed' : 'failed'}</td><td>${text(r.value)}</td><td>${text(r.target)}</td><td>${text(r.reason)}</td></tr>`).join('') +
        '</tbody></table>';
    }
    async function load(){
      const data = await fetch('/validation/live-vs-backtest?_=' + Date.now(), {cache:'no-store'}).then(r => r.json());
      document.getElementById('summary').textContent = data.status;
      document.getElementById('verdict').textContent = data.verdict;
      document.getElementById('verdict').className = data.verdict === 'ready_for_small_demo' ? 'value good' : 'value bad';
      document.getElementById('pnl').textContent = data.mt5_deals.net_pnl;
      document.getElementById('pnl').className = Number(data.mt5_deals.net_pnl || 0) >= 0 ? 'value good' : 'value bad';
      document.getElementById('pnl-meta').textContent = `${data.mt5_deals.total} deals, winrate ${data.mt5_deals.winrate_pct ?? 'n/a'}%`;
      document.getElementById('forward').textContent = `${data.forward_2026.return_pct ?? 'n/a'}%`;
      document.getElementById('forward').className = Number(data.forward_2026.return_pct || 0) >= 0 ? 'value good' : 'value bad';
      document.getElementById('forward-meta').textContent = `DD ${data.forward_2026.max_drawdown_pct ?? 'n/a'}%, expectancy ${data.forward_2026.expectancy_r ?? 'n/a'}`;
      document.getElementById('checks').innerHTML = table(data.checks || []);
      document.getElementById('live').textContent = JSON.stringify(data.live, null, 2);
    }
    async function syncDeals(){
      document.getElementById('summary').textContent = 'syncing MT5 deals...';
      await fetch('/mt5/deals/sync?symbol=GOLD&days=60', {method:'POST'});
      await load();
    }
    load();
    setInterval(load, 30000);
  </script>
</body>
</html>
"""


@app.get("/ui/journal-analytics", response_class=HTMLResponse)
def journal_analytics_ui() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>XAUUSD Journal Analytics</title>
  <style>
    :root { color-scheme: light; font-family: Arial, sans-serif; }
    body { margin: 0; background: #f4f6f8; color: #18212f; }
    header { padding: 16px 24px; background: #1e293b; color: white; display: flex; justify-content: space-between; align-items: center; }
    header a { color: white; margin-right: 12px; text-decoration: none; font-size: 13px; }
    main { padding: 16px; display: grid; gap: 12px; grid-template-columns: repeat(12, 1fr); }
    section { background: white; border: 1px solid #d8dee8; border-radius: 8px; padding: 14px; box-shadow: 0 1px 2px rgba(20, 30, 45, .06); }
    h2 { margin: 0 0 10px; font-size: 15px; }
    .span-3 { grid-column: span 3; }
    .span-4 { grid-column: span 4; }
    .span-6 { grid-column: span 6; }
    .span-12 { grid-column: span 12; }
    .value { font-size: 24px; font-weight: 700; }
    .muted { color: #64748b; font-size: 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 7px 6px; border-bottom: 1px solid #e5eaf1; vertical-align: top; }
    .good { color: #067647; font-weight: 700; }
    .bad { color: #b42318; font-weight: 700; }
    .mono { font-family: Consolas, monospace; font-size: 12px; }
    .time { white-space: nowrap; font-variant-numeric: tabular-nums; }
    @media (max-width: 900px) { .span-3, .span-4, .span-6 { grid-column: span 12; } main { padding: 10px; } }
  </style>
</head>
<body>
  <header>
    <div><strong>Journal Analytics</strong><div id="last-refresh" class="muted">Decision, block, outcome and score quality</div></div>
    <div><a href="/ui">Main dashboard</a><a href="/ui/execution">Execution analytics</a><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section class="span-3"><h2>Decisions</h2><div id="decision-count" class="value">...</div><div class="muted">latest journal rows</div></section>
    <section class="span-3"><h2>Blocked</h2><div id="blocked-count" class="value">...</div><div class="muted">risk not allowed</div></section>
    <section class="span-3"><h2>Accepted</h2><div id="accepted-count" class="value">...</div><div class="muted">accepted trade decisions</div></section>
    <section class="span-3"><h2>Winrate</h2><div id="winrate" class="value">...</div><div id="profit-loss-meta" class="muted"></div></section>
    <section class="span-6"><h2>Top Block Reasons</h2><div id="block-reasons"></div></section>
    <section class="span-6"><h2>Spread Win/Loss</h2><div id="spread-win-loss"></div></section>
    <section class="span-6"><h2>Horizon Performance</h2><div id="horizon-performance"></div></section>
    <section class="span-6"><h2>Score Performance</h2><div id="score-performance"></div></section>
    <section class="span-6"><h2>Action Performance</h2><div id="action-performance"></div></section>
    <section class="span-6"><h2>Recent Accepted</h2><div id="recent-accepted"></div></section>
    <section class="span-12"><h2>Recent Profit/Loss Outcomes</h2><div id="recent-outcomes"></div></section>
    <section class="span-12"><h2>Recent Blocks</h2><div id="recent-blocked"></div></section>
  </main>
  <script>
    function text(value) {
      return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    }
    function fmt(value, digits = 2) {
      if (value === null || value === undefined || Number.isNaN(Number(value))) return 'n/a';
      return Number(value).toFixed(digits);
    }
    function formatTime(value) {
      if (!value) return '';
      const parsed = new Date(value);
      if (Number.isNaN(parsed.getTime())) return text(value);
      return `<span class="time">${text(parsed.toLocaleString())}</span>`;
    }
    function table(rows, cols, empty = 'No data') {
      if (!rows || !rows.length) return `<div class="muted">${empty}</div>`;
      return '<table><thead><tr>' + cols.map(c => `<th>${text(c[0])}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + cols.map(c => `<td>${c[2] ? c[2](r[c[1]], r) : text(r[c[1]])}</td>`).join('') + '</tr>').join('') +
        '</tbody></table>';
    }
    function pct(value) { return value == null ? 'n/a' : `${fmt(value)}%`; }
    function outcome(value) {
      if (value === 'win') return '<span class="good">win</span>';
      if (value === 'loss') return '<span class="bad">loss</span>';
      return text(value);
    }
    function signed(value) {
      const cls = Number(value) >= 0 ? 'good' : 'bad';
      return value == null ? '' : `<span class="${cls}">${fmt(value)}</span>`;
    }
    async function load() {
      const data = await fetch('/journal-analytics?limit=2000&_=' + Date.now(), { cache: 'no-store' }).then(r => r.json());
      const pl = data.profit_loss || {};
      document.getElementById('last-refresh').textContent = `Last refresh ${new Date().toLocaleTimeString()}`;
      document.getElementById('decision-count').textContent = data.decision_count ?? 0;
      document.getElementById('blocked-count').textContent = data.blocked_count ?? 0;
      document.getElementById('accepted-count').textContent = data.accepted_trade_count ?? 0;
      document.getElementById('winrate').textContent = pct(pl.winrate_pct);
      document.getElementById('profit-loss-meta').textContent = `wins ${pl.wins ?? 0}, losses ${pl.losses ?? 0}, avg ${pl.avg_signed_points ?? 'n/a'} pts`;
      document.getElementById('block-reasons').innerHTML = table(data.block_reasons || [], [
        ['Reason','category'], ['Count','count'], ['Latest ID','latest_id'], ['Latest message','latest_reason']
      ]);
      document.getElementById('spread-win-loss').innerHTML = table(data.spread_win_loss || [], [
        ['Outcome','outcome', outcome], ['Count','count'], ['Avg decision spread','avg_decision_spread_points'], ['Avg send spread','avg_send_spread_points']
      ]);
      document.getElementById('horizon-performance').innerHTML = table(data.horizon_performance || [], [
        ['Horizon','horizon'], ['Total','total'], ['Wins','wins'], ['Losses','losses'], ['Winrate','winrate_pct', pct], ['Avg pts','avg_signed_points', signed], ['Avg spread','avg_spread_points']
      ]);
      document.getElementById('score-performance').innerHTML = table(data.score_performance || [], [
        ['Score','score_bucket'], ['Total','total'], ['Wins','wins'], ['Losses','losses'], ['Winrate','winrate_pct', pct], ['Avg pts','avg_signed_points', signed], ['Avg spread','avg_spread_points']
      ]);
      document.getElementById('action-performance').innerHTML = table(data.action_performance || [], [
        ['Action','action'], ['Total','total'], ['Wins','wins'], ['Losses','losses'], ['Winrate','winrate_pct', pct], ['Avg pts','avg_signed_points', signed], ['Avg spread','avg_spread_points']
      ]);
      document.getElementById('recent-accepted').innerHTML = table((data.recent_accepted || []).slice(0, 20), [
        ['ID','id'], ['Time','created_at', formatTime], ['Horizon','horizon'], ['Action','action'], ['Score','score'], ['Spread','spread_points'], ['Order','execution_order_id']
      ]);
      document.getElementById('recent-outcomes').innerHTML = table((data.recent_outcomes || []).slice(0, 50), [
        ['Decision','decision_id'], ['Eval','evaluated_at', formatTime], ['Horizon','horizon'], ['Outcome H','outcome_horizon'], ['Action','action'], ['Score','score'], ['Outcome','outcome', outcome], ['Signed pts','signed_result_points', signed], ['Spread','spread_points']
      ]);
      document.getElementById('recent-blocked').innerHTML = table((data.recent_blocked || []).slice(0, 50), [
        ['ID','id'], ['Time','created_at', formatTime], ['Horizon','horizon'], ['Action','action'], ['Score','score'], ['Category','block_category'], ['Reason','risk_reason']
      ]);
    }
    load();
    setInterval(load, 30000);
  </script>
</body>
</html>
"""


@app.get("/ui/execution", response_class=HTMLResponse)
def execution_analytics_ui() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>XAUUSD Execution Analytics</title>
  <style>
    :root { color-scheme: light; font-family: Arial, sans-serif; }
    body { margin: 0; background: #f4f6f8; color: #18212f; }
    header { padding: 16px 24px; background: #1e293b; color: white; display: flex; justify-content: space-between; align-items: center; }
    header a { color: white; margin-right: 12px; text-decoration: none; font-size: 13px; }
    main { padding: 16px; display: grid; gap: 12px; grid-template-columns: repeat(12, 1fr); }
    section { background: white; border: 1px solid #d8dee8; border-radius: 8px; padding: 14px; box-shadow: 0 1px 2px rgba(20, 30, 45, .06); }
    h2 { margin: 0 0 10px; font-size: 15px; }
    .span-3 { grid-column: span 3; }
    .span-6 { grid-column: span 6; }
    .span-12 { grid-column: span 12; }
    .value { font-size: 24px; font-weight: 700; }
    .muted { color: #64748b; font-size: 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 7px 6px; border-bottom: 1px solid #e5eaf1; vertical-align: top; }
    .bad { color: #b42318; font-weight: 700; }
    .good { color: #067647; font-weight: 700; }
    .mono { font-family: Consolas, monospace; font-size: 12px; }
    .time { white-space: nowrap; font-variant-numeric: tabular-nums; }
    .type { color: #475569; font-size: 12px; white-space: nowrap; }
    @media (max-width: 900px) { .span-3, .span-6 { grid-column: span 12; } main { padding: 10px; } }
  </style>
</head>
<body>
  <header>
    <div><strong>Execution Analytics</strong><div id="last-refresh" class="muted">MT5 fill quality and retcodes</div></div>
    <div><a href="/ui">Main dashboard</a><button onclick="load()">Refresh</button></div>
  </header>
  <main>
    <section class="span-3"><h2>Accepted</h2><div id="accepted" class="value">...</div><div id="total" class="muted"></div></section>
    <section class="span-3"><h2>Avg Slippage</h2><div id="avg-slippage" class="value">...</div><div class="muted">signed, adverse positive</div></section>
    <section class="span-3"><h2>Avg Latency</h2><div id="avg-latency" class="value">...</div><div id="max-latency" class="muted"></div></section>
    <section class="span-3"><h2>Avg Spread</h2><div id="avg-spread" class="value">...</div><div class="muted">at order send</div></section>
    <section class="span-6"><h2>Order Check Retcodes</h2><div id="check-retcodes"></div></section>
    <section class="span-6"><h2>Order Send Retcodes</h2><div id="send-retcodes"></div></section>
    <section class="span-12"><h2>Recent Executions</h2><div id="executions"></div></section>
  </main>
  <script>
    function text(value) {
      return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    }
    function table(rows, cols) {
      if (!rows || !rows.length) return '<div class="muted">No data yet. New MT5 orders will populate this table.</div>';
      return '<table><thead><tr>' + cols.map(c => `<th>${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + cols.map(c => `<td>${c[2] ? c[2](r[c[1]], r) : text(r[c[1]])}</td>`).join('') + '</tr>').join('') +
        '</tbody></table>';
    }
    function counts(obj) {
      return table(Object.entries(obj || {}).map(([retcode, count]) => ({ retcode, count })), [['Retcode','retcode'], ['Count','count']]);
    }
    function formatTime(value) {
      if (!value) return '';
      const parsed = new Date(value);
      if (Number.isNaN(parsed.getTime())) return text(value);
      const parts = new Intl.DateTimeFormat(undefined, {
        year: 'numeric',
        month: '2-digit',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      }).formatToParts(parsed).reduce((acc, part) => {
        acc[part.type] = part.value;
        return acc;
      }, {});
      return `<span class="time">${parts.day}.${parts.month}.${parts.year} ${parts.hour}:${parts.minute}:${parts.second}</span>`;
    }
    function recordType(value) {
      return `<span class="type">${value === 'execution_event' ? 'event' : 'decision'}</span>`;
    }
    async function load() {
      const data = await fetch('/execution-analytics?limit=150&_=' + Date.now(), { cache: 'no-store' }).then(r => r.json());
      document.getElementById('last-refresh').textContent = `Last refresh ${new Date().toLocaleTimeString()}`;
      document.getElementById('accepted').textContent = `${data.accepted} / ${data.total}`;
      document.getElementById('total').textContent = `rejected ${data.rejected}, missing telemetry ${data.missing_telemetry}`;
      document.getElementById('avg-slippage').textContent = data.avg_slippage ?? 'n/a';
      document.getElementById('avg-latency').textContent = data.avg_latency_ms == null ? 'n/a' : `${data.avg_latency_ms} ms`;
      document.getElementById('max-latency').textContent = data.max_latency_ms == null ? '' : `max ${data.max_latency_ms} ms`;
      document.getElementById('avg-spread').textContent = data.avg_spread_at_send ?? 'n/a';
      document.getElementById('check-retcodes').innerHTML = counts(data.order_check_retcode_counts);
      document.getElementById('send-retcodes').innerHTML = counts(data.order_send_retcode_counts);
      document.getElementById('executions').innerHTML = table(data.items || [], [
        ['Type','record_type', recordType],
        ['ID','id'],
        ['Time','created_at', formatTime],
        ['Action','action'],
        ['Lot','lot_size'],
        ['Accepted','execution_accepted', v => v ? '<span class="good">yes</span>' : '<span class="bad">no</span>'],
        ['Order','execution_order_id', v => `<span class="mono">${text(v)}</span>`],
        ['Message','execution_message'],
        ['Requested','requested_price'],
        ['Filled','filled_price'],
        ['Slippage','slippage'],
        ['Latency','latency_ms', v => v == null ? '' : `${text(v)} ms`],
        ['Spread','spread_at_send'],
        ['Check','order_check_retcode'],
        ['Send','order_send_retcode'],
        ['Send comment','order_send_comment'],
      ]);
    }
    load();
    setInterval(load, 30000);
  </script>
</body>
</html>
"""


@app.get("/journal/latest")
def journal_latest(limit: int = 20) -> dict[str, Any]:
    return {"items": _journal.latest(limit=max(1, min(limit, 100)))}


@app.get("/daily-report")
def daily_report(response: Response, day: str | None = None) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return _to_json(_journal.daily_report(day=day))


@app.get("/calendar/upcoming")
def calendar_upcoming(hours: int = 48, currency: str = "USD", impact: str = "HIGH") -> dict[str, Any]:
    events = EconomicCalendar().upcoming(
        hours=max(1, min(hours, 240)),
        currency=currency,
        min_impact=impact,
    )
    return {"items": _to_json([asdict(event) for event in events])}


@app.post("/calendar/import")
def calendar_import(request: CalendarImportRequest) -> dict[str, Any]:
    events = [
        EconomicEvent(
            time=_parse_event_time(item.time),
            currency=item.currency.upper(),
            impact=item.impact.upper(),
            event=item.event,
            actual=item.actual,
            forecast=item.forecast,
            previous=item.previous,
            source=item.source,
        )
        for item in request.events
    ]
    count = EconomicCalendar().save_events(events)
    try:
        from xauusd_system.data.store import MarketDataStore

        db_count = MarketDataStore().import_calendar_csv("data/raw/economic_calendar.csv")
    except Exception:
        db_count = None
    return {"imported": count, "db_calendar_rows": db_count}


@app.post("/data/refresh")
def data_refresh(request: DataRefreshRequest) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if request.refresh_fundamentals:
        result["fundamentals_rows"] = FundamentalDataCollector().collect(
            from_date=request.from_date,
            to_date=request.to_date,
            output="data/raw/fundamentals.csv",
        )
    if request.refresh_political:
        result["political_rows"] = PoliticalDataCollector().collect(
            from_date=request.from_date,
            to_date=request.to_date,
            output="data/raw/political.csv",
        )
    result["economic_calendar_rows"] = FredReleaseCalendarCollector().collect(
        from_date=request.from_date,
        to_date=request.to_date,
        output="data/raw/economic_calendar.csv",
    )
    return result


@app.post("/research/gold-strategy-lab")
def gold_strategy_lab(request: GoldStrategyLabRequest) -> dict[str, Any]:
    refresh: dict[str, Any] = {"mt5_prices": "skipped"}
    if request.refresh_mt5_prices:
        result = MT5DataCollector(_config).collect_candles(
            timeframe=request.timeframe,
            from_date=request.from_date,
            to_date=request.to_date,
            output=request.prices_output,
        )
        refresh["mt5_prices"] = _to_json(asdict(result))
        try:
            from xauusd_system.data.store import MarketDataStore

            refresh["db_prices_rows"] = MarketDataStore().import_price_csv(
                request.prices_output,
                symbol="GOLD",
                timeframe=request.timeframe,
            )
        except Exception as exc:
            refresh["db_prices_error"] = f"{type(exc).__name__}: {exc}"
    blueprint = build_gold_strategy_blueprint(
        prices_path=request.prices_output,
        fundamentals_path="data/raw/fundamentals.csv",
        political_path="data/raw/political.csv",
        political_news_path="data/raw/political_news.csv",
        calendar_path="data/raw/economic_calendar.csv",
        output_path=request.output_path,
    )
    return {"refresh": refresh, "blueprint": _to_json(blueprint)}


@app.get("/ui/research/gold-strategy-lab", response_class=HTMLResponse)
def gold_strategy_lab_ui() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Gold Strategy Lab</title>
  <style>
    :root { color-scheme: light; font-family: Arial, sans-serif; }
    body { margin: 0; background: #f4f6f8; color: #18212f; }
    header { padding: 16px 24px; background: #1e293b; color: white; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    header a { color: white; margin-right: 12px; text-decoration: none; font-size: 13px; }
    main { padding: 18px; display: grid; grid-template-columns: repeat(12, 1fr); gap: 12px; }
    section { grid-column: span 12; background: white; border: 1px solid #e5eaf1; border-radius: 6px; padding: 14px; }
    .span-4 { grid-column: span 4; }
    button { border: 0; background: #0f766e; color: white; padding: 8px 10px; border-radius: 6px; cursor: pointer; }
    label { display: inline-flex; align-items: center; gap: 6px; margin-right: 10px; font-size: 13px; }
    .value { font-size: 22px; font-weight: 700; }
    .muted { color: #64748b; font-size: 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid #e5eaf1; vertical-align: top; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #101828; color: #f8fafc; padding: 12px; border-radius: 6px; font-size: 12px; line-height: 1.45; }
    @media (max-width: 860px) { .span-4 { grid-column: span 12; } header { flex-direction: column; align-items: flex-start; } }
  </style>
</head>
<body>
  <header>
    <div><strong>Gold Strategy Lab</strong><div id="status" class="muted">ready</div></div>
    <div><a href="/ui">Main dashboard</a><a href="/ui/agents/dev-prompts">Dev prompts</a></div>
  </header>
  <main>
    <section>
      <label><input id="refresh-mt5" type="checkbox" /> Refresh MT5 price history</label>
      <button onclick="runLab()">Run Gold Lab</button>
      <div class="muted">Refresh MT5 rewrites data/raw/xauusd_prices.csv from broker history.</div>
    </section>
    <section class="span-4"><h2>Price Rows</h2><div id="price-rows" class="value">...</div><div id="coverage" class="muted"></div></section>
    <section class="span-4"><h2>Fundamentals</h2><div id="fund-rows" class="value">...</div><div class="muted">macro rows</div></section>
    <section class="span-4"><h2>Candidates</h2><div id="candidate-count" class="value">...</div><div class="muted">rules proposed</div></section>
    <section><h2>Candidate Rules</h2><div id="rules"></div></section>
    <section><h2>Next Code Prompt</h2><pre id="next">...</pre></section>
  </main>
  <script>
    function text(value) {
      return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    }
    function table(rows) {
      if (!rows || !rows.length) return '<div class="muted">No candidate rules</div>';
      return '<table><thead><tr><th>Name</th><th>Direction</th><th>Evidence</th><th>Target</th></tr></thead><tbody>' +
        rows.map(r => `<tr><td>${text(r.name)}</td><td>${text(r.direction)}</td><td>${text(r.evidence)}</td><td>${text(r.implementation_target)}</td></tr>`).join('') +
        '</tbody></table>';
    }
    async function runLab() {
      document.getElementById('status').textContent = 'running...';
      const refresh = document.getElementById('refresh-mt5').checked;
      const data = await fetch('/research/gold-strategy-lab', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ refresh_mt5_prices: refresh, output_path: 'artifacts/gold_strategy_blueprint.json' }),
      }).then(r => r.json());
      const b = data.blueprint || {};
      const c = b.data_coverage || {};
      document.getElementById('status').textContent = b.status || 'done';
      document.getElementById('price-rows').textContent = c.price_rows ?? 'n/a';
      document.getElementById('coverage').textContent = `${c.price_start || ''} -> ${c.price_end || ''}`;
      document.getElementById('fund-rows').textContent = c.fundamental_rows ?? 'n/a';
      document.getElementById('candidate-count').textContent = (b.candidate_rules || []).length;
      document.getElementById('rules').innerHTML = table(b.candidate_rules || []);
      document.getElementById('next').textContent = b.next_code_prompt || '';
    }
    runLab();
  </script>
</body>
</html>
"""


def _parse_event_time(value: str):
    return __import__("datetime").datetime.fromisoformat(value.replace("Z", "+00:00"))


@app.post("/political-override")
def political_override(request: PoliticalOverrideRequest) -> dict[str, Any]:
    global _political_state
    _political_state = PoliticalState(
        regime=PoliticalRegime(request.regime),
        safe_haven_pressure=request.safe_haven_pressure,
        manual_note=request.note,
    )
    return {"political_override": _to_json(asdict(_political_state))}


@app.post("/risk-config")
def patch_risk_config(request: RiskConfigPatchRequest) -> dict[str, Any]:
    global _config
    patch = request.model_dump(exclude_none=True)
    if patch.get("live_trading_enabled") is True:
        raise HTTPException(
            status_code=400,
            detail="live_trading_enabled cannot be enabled through the API",
        )
    patch.pop("live_trading_enabled", None)
    slot_risk_pct = patch.pop("slot_risk_pct", None)
    if slot_risk_pct is not None:
        slot_count = int(patch.get("max_open_positions") or _config.risk.max_open_positions)
        patch["position_risk_budget_pcts"] = tuple(float(slot_risk_pct) for _ in range(slot_count))
    if patch:
        _config = replace(_config, risk=replace(_config.risk, **patch))
        save_runtime_app_config(_config, risk_mode="custom")
        append_runtime_alert(
            "risk_config_changed",
            "Runtime risk config changed manually",
            severity="info",
            fields=sorted(patch),
        )
    return {
        "risk_mode": load_runtime_risk_mode(_config),
        "risk": _to_json(asdict(_config.risk)),
    }


@app.get("/risk-modes")
def risk_modes() -> dict[str, Any]:
    return {
        "active": load_runtime_risk_mode(_config),
        "modes": risk_mode_catalog(),
    }


@app.get("/risk-balance-policies")
def risk_balance_policies() -> dict[str, Any]:
    return {
        "policies": balance_risk_policy_catalog(),
    }


@app.post("/risk-balance-policy")
def set_risk_balance_policy(request: BalanceRiskPolicyRequest) -> dict[str, Any]:
    global _config
    _config = apply_balance_risk_policy(_config, request.balance, request.mode)
    risk_mode = f"balance_{request.balance}_{request.mode}"
    save_runtime_app_config(_config, risk_mode=risk_mode)
    append_runtime_alert(
        "risk_balance_policy_changed",
        f"Risk policy changed to balance {request.balance} / {request.mode}",
        severity="info",
        balance=request.balance,
        mode=request.mode,
    )
    return {
        "balance": request.balance,
        "mode": request.mode,
        "risk_mode": load_runtime_risk_mode(_config),
        "risk": _to_json(asdict(_config.risk)),
        "policies": balance_risk_policy_catalog(),
    }


@app.post("/risk-mode")
def set_risk_mode(request: RiskModeRequest) -> dict[str, Any]:
    global _config
    _config = apply_risk_mode(_config, request.mode)
    save_runtime_app_config(_config, risk_mode=request.mode)
    append_runtime_alert(
        "risk_mode_changed",
        f"Risk mode changed to {request.mode}",
        severity="info",
        mode=request.mode,
    )
    return {
        "risk_mode": request.mode,
        "risk": _to_json(asdict(_config.risk)),
        "modes": risk_mode_catalog(),
    }


@app.post("/analyze")
def analyze(request: AnalyzeRequest) -> dict[str, Any]:
    snapshot, result = _evaluate(request)
    journal_id = (
        _journal.record_decision(snapshot, result, "api.analyze", app_config=_config)
        if request.record_journal
        else None
    )
    return {
        "journal_id": journal_id,
        "symbol": snapshot.symbol,
        "price": snapshot.tick.mid,
        "spread": snapshot.tick.spread,
        "signal": _to_json(asdict(result.signal)),
        "horizon": _to_json(asdict(result.horizon)),
        "risk": _to_json(asdict(result.risk)),
        "knowledge": _to_json(asdict(result.knowledge)),
        "execution": _to_json(asdict(result.execution)),
    }


@app.post("/risk-check")
def risk_check(request: AnalyzeRequest) -> dict[str, Any]:
    snapshot, result = _evaluate(request)
    return {
        "symbol": snapshot.symbol,
        "price": snapshot.tick.mid,
        "spread": snapshot.tick.spread,
        "signal_action": result.signal.action.value,
        "signal_score": result.signal.score,
        "horizon": _to_json(asdict(result.horizon)),
        "risk": _to_json(asdict(result.risk)),
        "knowledge": _to_json(asdict(result.knowledge)),
    }


@app.post("/trader/decide")
def trader_decide(request: AnalyzeRequest) -> dict[str, Any]:
    snapshot, result = _evaluate(request)
    journal_id = (
        _journal.record_decision(snapshot, result, "api.trader_decide", app_config=_config)
        if request.record_journal
        else None
    )
    return {
        "journal_id": journal_id,
        "brain": "TraderBrain",
        "api_mode": "paper",
        "effective_order_mode": "paper",
        "mode": "paper",
        "symbol": snapshot.symbol,
        "decision": result.signal.action.value,
        "horizon": _to_json(asdict(result.horizon)),
        "score": result.signal.score,
        "confidence": result.signal.confidence,
        "risk_allowed": result.risk.allowed,
        "risk_reason": result.risk.reason,
        "lot_size": result.risk.lot_size,
        "stop_loss": result.risk.stop_loss,
        "take_profit": result.risk.take_profit,
        "knowledge": _to_json(asdict(result.knowledge)),
        "execution": _to_json(asdict(result.execution)),
        "agent_decisions": _to_json([asdict(item) for item in result.signal.agent_decisions]),
    }
