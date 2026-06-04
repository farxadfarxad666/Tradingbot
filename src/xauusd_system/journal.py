from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from xauusd_system.core.engine import EngineResult
from xauusd_system.models import MarketSnapshot


DECISION_PAYLOAD_SCHEMA_VERSION = "decision-payload.v3"
STRATEGY_VERSION = "xauusd-strategy.v1"


def _read_git_sha() -> str:
    """Return current git HEAD short SHA, or 'unknown' on any failure.

    Cached in module-level _GIT_SHA after first call — the SHA cannot
    change during a process's lifetime, so re-running git per decision
    would just burn fork() syscalls. Failures (no .git, no git binary,
    detached HEAD weirdness) are silently swallowed and produce 'unknown'.
    """
    global _GIT_SHA
    if _GIT_SHA is not None:
        return _GIT_SHA
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
            cwd=Path(__file__).resolve().parent.parent.parent,
        )
        if result.returncode == 0 and result.stdout.strip():
            _GIT_SHA = result.stdout.strip()
            return _GIT_SHA
    except (OSError, subprocess.SubprocessError):
        pass
    _GIT_SHA = "unknown"
    return _GIT_SHA


_GIT_SHA: str | None = None
_HOSTNAME: str | None = None


def _hostname() -> str:
    """Return process hostname, cached. Failures (rare) return 'unknown'."""
    global _HOSTNAME
    if _HOSTNAME is not None:
        return _HOSTNAME
    try:
        _HOSTNAME = socket.gethostname() or "unknown"
    except OSError:
        _HOSTNAME = "unknown"
    return _HOSTNAME


def _collect_provenance(
    *,
    source: str,
    snapshot: MarketSnapshot,
    result: EngineResult,
    app_config: Any = None,
) -> dict[str, Any]:
    """Build the provenance block embedded in every journaled decision.

    Goal: any historical decision must be fully reconstructible from the
    journal alone — what code was running, on which host, with which
    runtime risk config, in which horizon. Without this, post-mortem on
    a losing trade has to guess which gates were active.
    """
    provenance: dict[str, Any] = {
        "schema_version": DECISION_PAYLOAD_SCHEMA_VERSION,
        "strategy_version": STRATEGY_VERSION,
        "source": source,
        "symbol": snapshot.symbol,
        "signal_contract_version": result.signal.forecast.get("contract_version"),
        "horizon": result.horizon.horizon.value,
        "git_sha": _read_git_sha(),
        "source_pid": os.getpid(),
        "source_hostname": _hostname(),
        "python_version": sys.version.split()[0],
    }
    if app_config is not None and getattr(app_config, "risk", None) is not None:
        try:
            provenance["config_snapshot"] = asdict(app_config.risk)
        except TypeError:
            # app_config.risk is not a dataclass (mock, partial); skip silently.
            provenance["config_snapshot"] = None
        try:
            from xauusd_system.config import infer_risk_mode

            provenance["risk_mode"] = infer_risk_mode(app_config.risk)
        except Exception:
            provenance["risk_mode"] = None
    return provenance


def _compute_shadow_match(signal: Any) -> dict[str, Any]:
    """H1 audit: tag each decision with promotion_gate verdict for later A/B.

    Lazy-imported so journal.py doesn't pull in research deps when unused.
    Always returns a dict — `shadow_match.status="unmatched"` when no setup_id
    or no gate artifact is available.
    """
    try:
        from xauusd_system.research.shadow_match import shadow_match_from_signal

        return shadow_match_from_signal(signal)
    except Exception as exc:  # pragma: no cover - defensive, never block journal
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


class _JournalConnection:
    def __init__(self, connection: Any, backend: str) -> None:
        object.__setattr__(self, "_connection", connection)
        object.__setattr__(self, "backend", backend)

    def __enter__(self) -> "_JournalConnection":
        self._connection.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> object:
        result = self._connection.__exit__(exc_type, exc, tb)
        self._connection.close()
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_connection", "backend"}:
            object.__setattr__(self, name, value)
            return
        if name == "row_factory" and self.backend == "postgres":
            return
        setattr(self._connection, name, value)

    def execute(self, query: str, params: tuple[object, ...] | list[object] = ()):
        return self._connection.execute(_param_sql(query, self.backend), params)

    def executemany(self, query: str, params: list[tuple[object, ...]]):
        if self.backend == "postgres":
            cursor = self._connection.cursor()
            cursor.executemany(_param_sql(query, self.backend), params)
            return cursor
        return self._connection.executemany(query, params)


_SQLITE_PRODUCTION_WARNING_EMITTED = False


def _maybe_warn_sqlite_multiwriter() -> None:
    """Print a one-time stderr warning when the journal falls back to SQLite.

    Production deployments run five concurrent writers (api, data_monitor,
    trader_long, trader_short, position_guard). SQLite + WAL mode handles
    this, but writes serialize on the WAL lock and can stall under bursty
    load; Postgres is the documented production backend. We only print
    once per process so tests that create many TradeJournal instances stay
    quiet, and we route to stderr so the message is visible alongside the
    other startup lines.
    """
    global _SQLITE_PRODUCTION_WARNING_EMITTED
    if _SQLITE_PRODUCTION_WARNING_EMITTED:
        return
    # Skip during pytest collection so the test suite stays free of warnings.
    if "PYTEST_CURRENT_TEST" in os.environ:
        _SQLITE_PRODUCTION_WARNING_EMITTED = True
        return
    _SQLITE_PRODUCTION_WARNING_EMITTED = True
    import sys as _sys
    _sys.stderr.write(
        "journal=sqlite_backend WARNING five concurrent writers (api / "
        "data_monitor / trader_long / trader_short / position_guard) all "
        "serialize on the same SQLite WAL lock. Set DATABASE_URL to a "
        "Postgres instance for production. See docs/SERVER_DATABASE.md.\n"
    )


class TradeJournal:
    def __init__(
        self,
        path: str | Path = "data/journal/trades.sqlite3",
        *,
        database_url: str | None = None,
        instance_id: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.database_url = database_url or _database_url_from_env(self.path)
        self.backend = "postgres" if self.database_url else "sqlite"
        self.instance_id = instance_id or _env_value("INSTANCE_ID") or "local"
        if self.backend == "sqlite":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            _maybe_warn_sqlite_multiwriter()
        self._init_db()

    def _connect(self):
        if self.backend == "postgres":
            try:
                import psycopg
                from psycopg.rows import dict_row
            except ImportError as exc:  # pragma: no cover - deployment dependency
                raise RuntimeError("DATABASE_URL requires psycopg; install with: python -m pip install 'psycopg[binary]'") from exc
            return _JournalConnection(psycopg.connect(str(self.database_url), row_factory=dict_row), self.backend)
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        return _JournalConnection(connection, self.backend)

    def record_decision(
        self,
        snapshot: MarketSnapshot,
        result: EngineResult,
        source: str,
        app_config: Any = None,
    ) -> int:
        with self._connect() as connection:
            returning = "RETURNING id" if self.backend == "postgres" else ""
            cursor = connection.execute(
                f"""
                INSERT INTO decisions (
                    instance_id,
                    created_at,
                    source,
                    symbol,
                    price,
                    spread,
                    action,
                    score,
                    confidence,
                    risk_level,
                    risk_allowed,
                    lot_size,
                    stop_loss,
                    take_profit,
                    execution_accepted,
                    execution_order_id,
                    execution_message,
                    requested_price,
                    filled_price,
                    slippage,
                    latency_ms,
                    spread_at_send,
                    order_check_retcode,
                    order_send_retcode,
                    order_check_comment,
                    order_send_comment,
                    payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                {returning}
                """,
                (
                    self.instance_id,
                    datetime.now(timezone.utc).isoformat(),
                    source,
                    snapshot.symbol,
                    snapshot.tick.mid,
                    snapshot.tick.spread,
                    result.signal.action.value,
                    result.signal.score,
                    result.signal.confidence,
                    result.signal.risk_level.value,
                    int(result.risk.allowed),
                    result.risk.lot_size,
                    result.risk.stop_loss,
                    result.risk.take_profit,
                    int(result.execution.accepted),
                    result.execution.order_id,
                    result.execution.message,
                    result.execution.requested_price,
                    result.execution.filled_price,
                    result.execution.slippage,
                    result.execution.latency_ms,
                    result.execution.spread_at_send,
                    result.execution.order_check_retcode,
                    result.execution.order_send_retcode,
                    result.execution.order_check_comment,
                    result.execution.order_send_comment,
                    json.dumps(
                        {
                            "signal": asdict(result.signal),
                            "risk": asdict(result.risk),
                            "execution": asdict(result.execution),
                            "knowledge": asdict(result.knowledge),
                            "horizon": asdict(result.horizon),
                            "shadow_match": _compute_shadow_match(result.signal),
                            "provenance": _collect_provenance(
                                source=source,
                                snapshot=snapshot,
                                result=result,
                                app_config=app_config,
                            ),
                        },
                        default=str,
                    ),
                ),
            )
            connection.commit()
            if self.backend == "postgres":
                row = cursor.fetchone()
                return int(row["id"]) if row else 0
            return int(cursor.lastrowid)

    def record_execution_event(
        self,
        *,
        source: str,
        symbol: str,
        action: str,
        lot_size: float | None,
        execution_accepted: bool,
        execution_order_id: str | None,
        execution_message: str,
        requested_price: float | None = None,
        filled_price: float | None = None,
        slippage: float | None = None,
        latency_ms: int | None = None,
        spread_at_send: float | None = None,
        order_check_retcode: int | None = None,
        order_send_retcode: int | None = None,
        order_check_comment: str | None = None,
        order_send_comment: str | None = None,
    ) -> int:
        with self._connect() as connection:
            returning = "RETURNING id" if self.backend == "postgres" else ""
            cursor = connection.execute(
                f"""
                INSERT INTO execution_events (
                    instance_id,
                    created_at,
                    source,
                    symbol,
                    action,
                    lot_size,
                    execution_accepted,
                    execution_order_id,
                    execution_message,
                    requested_price,
                    filled_price,
                    slippage,
                    latency_ms,
                    spread_at_send,
                    order_check_retcode,
                    order_send_retcode,
                    order_check_comment,
                    order_send_comment
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                {returning}
                """,
                (
                    self.instance_id,
                    datetime.now(timezone.utc).isoformat(),
                    source,
                    symbol,
                    action,
                    lot_size,
                    int(execution_accepted),
                    execution_order_id,
                    execution_message,
                    requested_price,
                    filled_price,
                    slippage,
                    latency_ms,
                    spread_at_send,
                    order_check_retcode,
                    order_send_retcode,
                    order_check_comment,
                    order_send_comment,
                ),
            )
            connection.commit()
            if self.backend == "postgres":
                row = cursor.fetchone()
                return int(row["id"]) if row else 0
            return int(cursor.lastrowid)

    def record_deal_event(
        self,
        *,
        source: str,
        ticket: str,
        order_id: str | None,
        position_id: str | None,
        deal_time: datetime,
        symbol: str,
        action: str,
        entry: str,
        volume: float,
        price: float,
        profit: float,
        commission: float = 0.0,
        swap: float = 0.0,
        magic: int | None = None,
        comment: str | None = None,
        raw_json: str | None = None,
        last_seen_sync_at: str | None = None,
    ) -> int:
        synced_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            conflict_sql = (
                "ON CONFLICT(instance_id, ticket) DO UPDATE SET "
                "synced_at = EXCLUDED.synced_at, "
                "last_seen_sync_at = EXCLUDED.last_seen_sync_at, "
                "source = EXCLUDED.source, "
                "order_id = EXCLUDED.order_id, "
                "position_id = EXCLUDED.position_id, "
                "deal_time = EXCLUDED.deal_time, "
                "symbol = EXCLUDED.symbol, "
                "action = EXCLUDED.action, "
                "entry = EXCLUDED.entry, "
                "volume = EXCLUDED.volume, "
                "price = EXCLUDED.price, "
                "profit = EXCLUDED.profit, "
                "commission = EXCLUDED.commission, "
                "swap = EXCLUDED.swap, "
                "magic = EXCLUDED.magic, "
                "comment = EXCLUDED.comment, "
                "raw_json = EXCLUDED.raw_json "
                "RETURNING id"
                if self.backend == "postgres"
                else ""
            )
            verb = "INSERT INTO" if self.backend == "postgres" else "INSERT OR REPLACE INTO"
            cursor = connection.execute(
                f"""
                {verb} deal_events (
                    instance_id,
                    ticket,
                    synced_at,
                    last_seen_sync_at,
                    source,
                    order_id,
                    position_id,
                    deal_time,
                    symbol,
                    action,
                    entry,
                    volume,
                    price,
                    profit,
                    commission,
                    swap,
                    magic,
                    comment,
                    raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                {conflict_sql}
                """,
                (
                    self.instance_id,
                    ticket,
                    synced_at,
                    last_seen_sync_at,
                    source,
                    order_id,
                    position_id,
                    deal_time.isoformat(),
                    symbol,
                    action,
                    entry,
                    volume,
                    price,
                    profit,
                    commission,
                    swap,
                    magic,
                    comment,
                    raw_json,
                ),
            )
            connection.commit()
            if self.backend == "postgres":
                row = cursor.fetchone()
                return int(row["id"]) if row else 0
            return int(cursor.lastrowid)

    def latest(
        self,
        limit: int = 20,
        *,
        include_payload: bool = False,
        instance_id: str | None = None,
    ) -> list[dict[str, object]]:
        payload_column = ", payload_json" if include_payload else ""
        where, params = _instance_where(instance_id)
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                f"""
                SELECT id, instance_id, created_at, source, symbol, price, spread, action, score,
                       confidence, risk_level, risk_allowed, lot_size, stop_loss,
                       take_profit, execution_accepted, execution_order_id,
                       execution_message,
                       requested_price, filled_price, slippage, latency_ms,
                       spread_at_send, order_check_retcode, order_send_retcode,
                       order_check_comment, order_send_comment
                       {payload_column}
                FROM decisions
                {where}
                ORDER BY id DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
        decisions = [dict(row) for row in rows]
        if include_payload:
            for decision in decisions:
                decision["payload"] = _parse_payload(str(decision.pop("payload_json", "{}")))
        return decisions

    def latest_explanations(self, limit: int = 10) -> list[dict[str, object]]:
        explanations: list[dict[str, object]] = []
        for decision in self.latest(limit=limit, include_payload=True):
            payload = decision.get("payload")
            if not isinstance(payload, dict):
                payload = {}
            signal = _payload_dict(payload.get("signal"))
            risk = _payload_dict(payload.get("risk"))
            horizon = _payload_dict(payload.get("horizon"))
            knowledge = _payload_dict(payload.get("knowledge"))
            provenance = _payload_dict(payload.get("provenance"))
            agent_votes = _agent_votes(signal.get("agent_decisions"))
            risk_reason = str(risk.get("reason") or "")
            risk_allowed = bool(decision["risk_allowed"])
            signal_reasons = [str(item) for item in signal.get("reasons", []) if str(item)]
            forecast = _payload_dict(signal.get("forecast"))
            explanations.append(
                {
                    "id": decision["id"],
                    "created_at": decision["created_at"],
                    "source": decision["source"],
                    "symbol": decision["symbol"],
                    "action": decision["action"],
                    "price": decision["price"],
                    "spread": decision["spread"],
                    "score": decision["score"],
                    "confidence": decision["confidence"],
                    "risk_level": decision["risk_level"],
                    "risk_allowed": risk_allowed,
                    "risk_veto": not risk_allowed,
                    "risk_reason": risk_reason,
                    "risk_controls": risk.get("controls", []),
                    "calendar_veto": (not risk_allowed) and "high-impact news" in risk_reason.lower(),
                    "calendar_control": risk_allowed and "high-impact news" in risk_reason.lower(),
                    "spread_filter": _spread_filter(decision, risk_reason, risk_allowed),
                    "trend_filters": _trend_filters(agent_votes, signal_reasons),
                    "forecast": forecast,
                    "execution": {
                        "accepted": bool(decision["execution_accepted"]),
                        "order_id": decision["execution_order_id"],
                        "message": decision.get("execution_message"),
                        "requested_price": decision.get("requested_price"),
                        "filled_price": decision.get("filled_price"),
                        "slippage": decision.get("slippage"),
                        "latency_ms": decision.get("latency_ms"),
                        "spread_at_send": decision.get("spread_at_send"),
                        "order_check_retcode": decision.get("order_check_retcode"),
                        "order_send_retcode": decision.get("order_send_retcode"),
                        "order_check_comment": decision.get("order_check_comment"),
                        "order_send_comment": decision.get("order_send_comment"),
                    },
                    "agent_votes": agent_votes,
                    "signal_reasons": signal_reasons,
                    "horizon": {
                        "horizon": horizon.get("horizon"),
                        "confidence": horizon.get("confidence"),
                        "warnings": horizon.get("warnings", []),
                        "notes": horizon.get("notes", []),
                    },
                    "knowledge": {
                        "warnings": knowledge.get("warnings", []),
                        "notes": knowledge.get("notes", []),
                    },
                    "provenance": provenance,
                }
            )
        return explanations

    def setup_identity_payloads(self, limit: int = 200) -> list[str]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT payload_json
                FROM decisions
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [str(_row_value(row, "payload_json") or "") for row in rows]

    def setup_research_rows(self, limit: int = 2000) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            decisions = connection.execute(
                """
                SELECT id, created_at, action, score, payload_json
                FROM decisions
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
            outcomes = connection.execute(
                """
                SELECT decision_id, net_pnl, outcome
                FROM trade_outcomes
                """
            ).fetchall()
        return [dict(row) for row in decisions], [dict(row) for row in outcomes]

    def cost_benchmark_rows(self, limit: int = 1000) -> list[dict[str, object]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT t.action, t.net_pnl, t.pnl, t.commission, t.swap, t.volume,
                       t.entry_time, t.outcome,
                       d.score, d.spread_at_send, d.spread, d.payload_json
                FROM trade_outcomes t
                LEFT JOIN decisions d ON d.id = t.decision_id
                ORDER BY t.recorded_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def performance_breakdown_rows(self, limit: int = 1000) -> list[dict[str, object]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT t.action, t.net_pnl, t.outcome, t.exit_reason, t.entry_time,
                       d.score, d.payload_json
                FROM trade_outcomes t
                LEFT JOIN decisions d ON d.id = t.decision_id
                ORDER BY t.recorded_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def ai_ab_decision_rows(self, limit: int = 2000) -> list[dict[str, object]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT id, score, execution_accepted, payload_json
                FROM decisions
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def session_block_summary(
        self,
        *,
        now: datetime | None = None,
        windows_days: tuple[int, ...] = (1, 7, 30),
    ) -> dict[str, object]:
        now = now or datetime.now(timezone.utc)
        max_days = max(windows_days) if windows_days else 30
        oldest = now - timedelta(days=max_days)
        window_counts: dict[str, int] = {}
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            for days in windows_days:
                cutoff = (now - timedelta(days=days)).isoformat()
                count = connection.execute(
                    """
                    SELECT COUNT(*) AS total
                    FROM decisions
                    WHERE created_at >= ?
                      AND payload_json LIKE ?
                    """,
                    (cutoff, '%session_blocked%'),
                ).fetchone()
                window_counts[f"{days}d"] = int(count["total"] or 0)
            rows = connection.execute(
                """
                SELECT id, created_at, source, symbol, action, score, risk_allowed,
                       execution_accepted, payload_json
                FROM decisions
                WHERE created_at >= ?
                  AND payload_json LIKE ?
                ORDER BY id DESC
                LIMIT 5000
                """,
                (oldest.isoformat(), '%session_blocked%'),
            ).fetchall()

        reasons: Counter[str] = Counter()
        latest: dict[str, object] | None = None
        latest_ts = ""
        for row in rows:
            payload = _parse_payload(str(row["payload_json"] or "{}"))
            risk = _payload_dict(payload.get("risk"))
            controls = [
                str(control)
                for control in risk.get("controls", [])
                if str(control).startswith("session_blocked:")
            ]
            if not controls:
                continue
            for control in controls:
                reasons[control.removeprefix("session_blocked:").strip()] += 1
            row_ts = str(row["created_at"] or "")
            if latest is None or row_ts > latest_ts:
                latest_ts = row_ts
                latest = {
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "source": row["source"],
                    "symbol": row["symbol"],
                    "action": row["action"],
                    "score": row["score"],
                    "risk_allowed": bool(row["risk_allowed"]),
                    "execution_accepted": bool(row["execution_accepted"]),
                    "controls": controls,
                }

        return {
            "counts": window_counts,
            "blocked_by_reason": dict(reasons),
            "latest": latest,
        }

    def execution_analytics(self, limit: int = 100) -> dict[str, object]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT *
                FROM (
                    SELECT id, created_at, source, symbol, action, lot_size,
                           execution_accepted, execution_order_id,
                           execution_message,
                           requested_price, filled_price, slippage, latency_ms,
                           spread_at_send, order_check_retcode, order_send_retcode,
                           order_check_comment, order_send_comment,
                           'decision' AS record_type
                    FROM decisions
                    WHERE execution_order_id IS NOT NULL
                       OR requested_price IS NOT NULL
                       OR order_check_retcode IS NOT NULL
                       OR order_send_retcode IS NOT NULL
                       OR (risk_allowed = 1 AND execution_accepted = 0 AND execution_message IS NOT NULL)
                    UNION ALL
                    SELECT id, created_at, source, symbol, action, lot_size,
                           execution_accepted, execution_order_id,
                           execution_message,
                           requested_price, filled_price, slippage, latency_ms,
                           spread_at_send, order_check_retcode, order_send_retcode,
                           order_check_comment, order_send_comment,
                           'execution_event' AS record_type
                    FROM execution_events
                )
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        items = [dict(row) for row in rows]
        accepted = [item for item in items if bool(item["execution_accepted"])]
        rejected = [item for item in items if not bool(item["execution_accepted"])]
        slippages = [float(item["slippage"]) for item in accepted if item.get("slippage") is not None]
        latencies = [int(item["latency_ms"]) for item in items if item.get("latency_ms") is not None]
        spreads = [float(item["spread_at_send"]) for item in items if item.get("spread_at_send") is not None]
        return {
            "limit": max(1, limit),
            "total": len(items),
            "accepted": len(accepted),
            "rejected": len(rejected),
            "missing_telemetry": sum(1 for item in items if item.get("requested_price") is None),
            "avg_slippage": _avg(slippages),
            "max_slippage": round(max(slippages), 5) if slippages else None,
            "avg_latency_ms": _avg(latencies),
            "max_latency_ms": max(latencies) if latencies else None,
            "avg_spread_at_send": _avg(spreads),
            "order_check_retcode_counts": _value_counts(item.get("order_check_retcode") for item in items),
            "order_send_retcode_counts": _value_counts(item.get("order_send_retcode") for item in items),
            "items": items,
        }

    def journal_analytics(self, limit: int = 1000) -> dict[str, object]:
        limit = max(1, min(limit, 10_000))
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            decision_rows = connection.execute(
                """
                SELECT id, created_at, source, symbol, price, spread, action, score,
                       risk_level, risk_allowed, execution_accepted, execution_order_id,
                       execution_message, spread_at_send, payload_json
                FROM decisions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            outcome_rows = connection.execute(
                """
                SELECT o.id, o.decision_id, o.horizon_minutes, o.evaluated_at,
                       o.price_after, o.move_points, o.direction_correct,
                       d.created_at, d.source, d.symbol, d.price AS price_before,
                       d.spread, d.spread_at_send, d.action, d.score, d.risk_level,
                       d.risk_allowed, d.execution_accepted, d.execution_order_id,
                       d.payload_json
                FROM outcomes o
                JOIN decisions d ON d.id = o.decision_id
                ORDER BY o.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        decisions = [self._analytics_decision(dict(row)) for row in decision_rows]
        outcomes = [self._analytics_outcome(dict(row)) for row in outcome_rows]
        directional = [item for item in outcomes if item["direction_correct"] is not None]
        executed_directional = [item for item in directional if bool(item.get("execution_accepted"))]
        blocked_directional = [
            item
            for item in directional
            if not bool(item.get("execution_accepted")) and not bool(item.get("risk_allowed"))
        ]
        public_outcomes = [_without_payload(item) for item in outcomes]
        blocked = [item for item in decisions if not bool(item["risk_allowed"])]
        accepted = [item for item in decisions if bool(item["execution_accepted"]) and item["action"] != "NO_TRADE"]
        return {
            "limit": limit,
            "decision_count": len(decisions),
            "blocked_count": len(blocked),
            "accepted_trade_count": len(accepted),
            "outcome_count": len(outcomes),
            "directional_outcome_count": len(directional),
            "executed_directional_outcome_count": len(executed_directional),
            "blocked_directional_outcome_count": len(blocked_directional),
            "block_reasons": _top_block_reasons(blocked),
            "profit_loss": _profit_loss_summary(executed_directional),
            "executed_trade_quality": _profit_loss_summary(executed_directional),
            "signal_quality": _profit_loss_summary(directional),
            "blocked_signal_quality": _profit_loss_summary(blocked_directional),
            "recent_outcomes": public_outcomes[:100],
            "spread_win_loss": _spread_win_loss(executed_directional),
            "horizon_performance": _group_performance(executed_directional, "horizon"),
            "score_performance": _score_performance(executed_directional),
            "action_performance": _group_performance(executed_directional, "action"),
            "signal_horizon_performance": _group_performance(directional, "horizon"),
            "signal_score_performance": _score_performance(directional),
            "signal_action_performance": _group_performance(directional, "action"),
            "agent_scorecard": _agent_scorecard(outcomes),
            "recent_blocked": blocked[:100],
            "recent_accepted": accepted[:100],
            "deal_analytics": self.deal_analytics(limit=100, current_only=True),
            "broker_reconciliation": self.broker_reconciliation(current_only=True),
            "trade_outcomes": self.trade_outcome_analytics(limit=100),
        }

    def signal_quality_report(self, limit: int = 2000) -> dict[str, object]:
        analytics = self.journal_analytics(limit=limit)
        signal_horizon = analytics["signal_horizon_performance"]
        signal_score = analytics["signal_score_performance"]
        signal_action = analytics["signal_action_performance"]
        executed_horizon = analytics["horizon_performance"]
        executed_score = analytics["score_performance"]
        return {
            "limit": analytics["limit"],
            "decision_count": analytics["decision_count"],
            "accepted_trade_count": analytics["accepted_trade_count"],
            "outcome_count": analytics["outcome_count"],
            "executed_trade_quality": analytics["executed_trade_quality"],
            "all_signal_quality": analytics["signal_quality"],
            "best_signal_horizons": _positive_rows(signal_horizon, "horizon"),
            "best_signal_score_buckets": _positive_rows(signal_score, "score_bucket"),
            "best_signal_actions": _positive_rows(signal_action, "action"),
            "best_executed_horizons": _positive_rows(executed_horizon, "horizon"),
            "best_executed_score_buckets": _positive_rows(executed_score, "score_bucket"),
            "top_block_reasons": analytics["block_reasons"][:10],
            "agent_scorecard": analytics["agent_scorecard"][:10],
        }

    def deal_analytics(self, limit: int = 100, *, bot_only: bool = True, current_only: bool = False) -> dict[str, object]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            all_rows = connection.execute(
                """
                SELECT id, ticket, synced_at, last_seen_sync_at, source, order_id, position_id, deal_time,
                       symbol, action, entry, volume, price, profit, commission,
                       swap, magic, comment
                FROM deal_events
                ORDER BY deal_time DESC, id DESC
                """
            ).fetchall()
        all_items = [dict(row) for row in all_rows]
        latest_sync_seen_at = _latest_deal_sync_marker(all_items)
        current_items = _filter_current_deal_sync(all_items, latest_sync_seen_at) if current_only else all_items
        if bot_only:
            all_bot_position_ids = _bot_position_ids(all_items)
            all_filtered = [item for item in all_items if _is_bot_deal_row(item, all_bot_position_ids)]
            bot_position_ids = _bot_position_ids(current_items)
            filtered = [item for item in current_items if _is_bot_deal_row(item, bot_position_ids)]
        else:
            all_filtered = all_items
            filtered = current_items
        current_tickets = {str(item.get("ticket")) for item in filtered if item.get("ticket") is not None}
        stale_filtered = [
            item
            for item in all_filtered
            if latest_sync_seen_at
            and item.get("last_seen_sync_at") != latest_sync_seen_at
            and str(item.get("ticket")) not in current_tickets
        ]
        items = filtered[: max(1, limit)]
        realized = [
            _deal_cashflow(item)
            for item in filtered
        ]
        wins = [value for value in realized if value > 0]
        losses = [value for value in realized if value < 0]
        return {
            "limit": max(1, limit),
            "bot_only": bot_only,
            "current_only": current_only,
            "latest_sync_seen_at": latest_sync_seen_at,
            "total": len(filtered),
            "all_deal_events": len(all_items),
            "skipped_manual": len(all_items) - len(filtered) if bot_only else 0,
            "stale_deal_events": len(stale_filtered),
            "stale_net_pnl": round(sum(_deal_cashflow(item) for item in stale_filtered), 2) if stale_filtered else 0.0,
            "returned": len(items),
            "net_pnl": round(sum(realized), 2) if realized else 0.0,
            "wins": len(wins),
            "losses": len(losses),
            "winrate_pct": round(len(wins) / (len(wins) + len(losses)) * 100.0, 2) if wins or losses else None,
            "avg_win": _avg(wins),
            "avg_loss": _avg(losses),
            "items": items,
        }

    def broker_reconciliation(self, *, current_only: bool = False, instance_id: str | None = None) -> dict[str, object]:
        deal_instance_sql = "WHERE instance_id = ?" if instance_id is not None else ""
        deal_params: tuple[object, ...] = (instance_id,) if instance_id is not None else ()
        accepted_instance_sql = "AND instance_id = ?" if instance_id is not None else ""
        accepted_params: tuple[object, ...] = (instance_id,) if instance_id is not None else ()
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            deal_rows = connection.execute(
                f"""
                SELECT id, ticket, synced_at, last_seen_sync_at, source, order_id, position_id, deal_time,
                       symbol, action, entry, volume, price, profit, commission,
                       swap, magic, comment, instance_id
                FROM deal_events
                {deal_instance_sql}
                ORDER BY deal_time ASC, id ASC
                """,
                deal_params,
            ).fetchall()
            accepted_rows = connection.execute(
                f"""
                SELECT id, instance_id, created_at, source, symbol, action, score, execution_order_id
                FROM decisions
                WHERE execution_accepted = 1
                  AND action != 'NO_TRADE'
                  AND execution_order_id IS NOT NULL
                  {accepted_instance_sql}
                """,
                accepted_params,
            ).fetchall()

        all_deals = [dict(row) for row in deal_rows]
        latest_sync_seen_at = _latest_deal_sync_marker(all_deals)
        deals = _filter_current_deal_sync(all_deals, latest_sync_seen_at) if current_only else all_deals
        accepted = [dict(row) for row in accepted_rows]
        accepted_order_ids = {str(row["execution_order_id"]) for row in accepted if row.get("execution_order_id")}
        bot_entries = [
            row
            for row in deals
            if _is_entry_row(row) and _has_strict_bot_identity(row) and row.get("position_id")
        ]
        bot_position_ids = {str(row["position_id"]) for row in bot_entries}
        deals_by_position: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in deals:
            position_id = row.get("position_id")
            if position_id and str(position_id) in bot_position_ids:
                deals_by_position[str(position_id)].append(row)

        positions: list[dict[str, object]] = []
        for entry in bot_entries:
            position_id = str(entry["position_id"])
            position_deals = deals_by_position.get(position_id, [])
            pnl = sum(_deal_cashflow(row) for row in position_deals)
            closed = any(not _is_entry_row(row) for row in position_deals)
            linked = bool(entry.get("order_id") and str(entry["order_id"]) in accepted_order_ids)
            positions.append(
                {
                    "position_id": position_id,
                    "order_id": entry.get("order_id"),
                    "opened_at": entry.get("deal_time"),
                    "linked_decision": linked,
                    "closed": closed,
                    "pnl": round(pnl, 2),
                }
            )

        closed_positions = [row for row in positions if row["closed"]]
        linked_positions = [row for row in positions if row["linked_decision"]]
        orphan_positions = [row for row in positions if not row["linked_decision"]]
        unmatched_decision_count = sum(
            1
            for row in accepted
            if row.get("execution_order_id")
            and str(row["execution_order_id"]) not in {str(entry.get("order_id")) for entry in bot_entries if entry.get("order_id")}
        )
        wins = [row for row in closed_positions if float(row["pnl"]) > 0.0]
        losses = [row for row in closed_positions if float(row["pnl"]) < 0.0]
        return {
            "current_only": current_only,
            "latest_sync_seen_at": latest_sync_seen_at,
            "all_deal_events": len(all_deals),
            "current_deal_events": len(deals),
            "stale_deal_events": len(all_deals) - len(deals) if current_only and latest_sync_seen_at else 0,
            "accepted_decisions": len(accepted),
            "strict_bot_entries": len(bot_entries),
            "strict_bot_positions": len(positions),
            "closed_positions": len(closed_positions),
            "open_positions_by_history": len(positions) - len(closed_positions),
            "matched_decision_positions": len(linked_positions),
            "orphan_entry_count": len(orphan_positions),
            "unmatched_accepted_decisions": unmatched_decision_count,
            "net_pnl": round(sum(float(row["pnl"]) for row in positions), 2),
            "matched_decision_pnl": round(sum(float(row["pnl"]) for row in linked_positions), 2),
            "orphan_pnl": round(sum(float(row["pnl"]) for row in orphan_positions), 2),
            "wins_closed": len(wins),
            "losses_closed": len(losses),
            "winrate_closed_pct": round(len(wins) / len(closed_positions) * 100.0, 2) if closed_positions else None,
            "avg_closed_pnl": _avg([float(row["pnl"]) for row in closed_positions]),
            "recent_orphan_entries": orphan_positions[-10:],
        }

    def sync_trade_outcomes_from_deals(
        self,
        *,
        symbol: str | None = None,
        current_only: bool = False,
        instance_id: str | None = None,
    ) -> dict[str, object]:
        """Persist realized closed-position PnL linked back to decisions.

        This is the production truth layer for research labels: strict bot entry
        deal -> decision execution_order_id -> position_id -> closed PnL.
        Orphan/manual/open positions are reported but not inserted.
        """
        effective_instance_id = instance_id if instance_id is not None else self.instance_id
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            deal_rows = connection.execute(
                """
                SELECT id, ticket, synced_at, last_seen_sync_at, source, order_id, position_id, deal_time,
                       symbol, action, entry, volume, price, profit, commission,
                       swap, magic, comment, instance_id
                FROM deal_events
                WHERE instance_id = ?
                ORDER BY deal_time ASC, id ASC
                """,
                (effective_instance_id,),
            ).fetchall()
            decision_rows = connection.execute(
                """
                SELECT id, instance_id, created_at, source, symbol, action, score, execution_order_id
                FROM decisions
                WHERE execution_accepted = 1
                  AND action IN ('BUY', 'SELL')
                  AND execution_order_id IS NOT NULL
                  AND instance_id = ?
                ORDER BY created_at ASC, id ASC
                """,
                (effective_instance_id,),
            ).fetchall()

        all_deals = [dict(row) for row in deal_rows]
        latest_sync_seen_at = _latest_deal_sync_marker(all_deals)
        deals = _filter_current_deal_sync(all_deals, latest_sync_seen_at) if current_only else all_deals
        if symbol:
            deals = [row for row in deals if str(row.get("symbol") or "") == symbol]
        decisions = [dict(row) for row in decision_rows]
        decisions_by_order = {
            str(row["execution_order_id"]): row
            for row in decisions
            if row.get("execution_order_id") and (symbol is None or str(row.get("symbol") or "") == symbol)
        }
        bot_entries = [
            row
            for row in deals
            if _is_entry_row(row) and _has_strict_bot_identity(row) and row.get("position_id")
        ]
        bot_position_ids = {str(row["position_id"]) for row in bot_entries}
        deals_by_position: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in deals:
            position_id = row.get("position_id")
            if position_id and str(position_id) in bot_position_ids:
                deals_by_position[str(position_id)].append(row)

        rows_to_insert: list[dict[str, object]] = []
        orphan_entries = 0
        open_positions = 0
        for entry in bot_entries:
            order_id = str(entry.get("order_id") or "")
            decision = decisions_by_order.get(order_id)
            if decision is None:
                orphan_entries += 1
                continue
            position_id = str(entry["position_id"])
            position_deals = sorted(deals_by_position.get(position_id, []), key=lambda row: str(row.get("deal_time") or ""))
            close_deals = [row for row in position_deals if not _is_entry_row(row)]
            if not close_deals:
                open_positions += 1
                continue
            final_close = close_deals[-1]
            pnl = round(sum(float(row.get("profit") or 0.0) for row in position_deals), 2)
            commission = round(sum(float(row.get("commission") or 0.0) for row in position_deals), 2)
            swap = round(sum(float(row.get("swap") or 0.0) for row in position_deals), 2)
            net_pnl = round(sum(_deal_cashflow(row) for row in position_deals), 2)
            rows_to_insert.append(
                {
                    "decision_id": int(decision["id"]),
                    "position_id": position_id,
                    "entry_order_id": order_id,
                    "entry_ticket": str(entry.get("ticket") or ""),
                    "entry_time": str(entry.get("deal_time") or ""),
                    "entry_price": float(entry.get("price") or 0.0),
                    "exit_time": str(final_close.get("deal_time") or ""),
                    "exit_price": float(final_close.get("price") or 0.0),
                    "action": str(entry.get("action") or ""),
                    "symbol": str(entry.get("symbol") or ""),
                    "volume": float(entry.get("volume") or 0.0),
                    "pnl": pnl,
                    "commission": commission,
                    "swap": swap,
                    "net_pnl": net_pnl,
                    "outcome": "win" if net_pnl > 0.0 else "loss" if net_pnl < 0.0 else "breakeven",
                    "exit_reason": _exit_reason(final_close),
                    "link_method": "entry_order_id",
                }
            )

        recorded_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            verb = "INSERT INTO" if self.backend == "postgres" else "INSERT OR REPLACE INTO"
            conflict_sql = (
                "ON CONFLICT(decision_id) DO UPDATE SET "
                "instance_id = EXCLUDED.instance_id, "
                "position_id = EXCLUDED.position_id, "
                "entry_order_id = EXCLUDED.entry_order_id, "
                "entry_ticket = EXCLUDED.entry_ticket, "
                "entry_time = EXCLUDED.entry_time, "
                "entry_price = EXCLUDED.entry_price, "
                "exit_time = EXCLUDED.exit_time, "
                "exit_price = EXCLUDED.exit_price, "
                "action = EXCLUDED.action, "
                "symbol = EXCLUDED.symbol, "
                "volume = EXCLUDED.volume, "
                "pnl = EXCLUDED.pnl, "
                "commission = EXCLUDED.commission, "
                "swap = EXCLUDED.swap, "
                "net_pnl = EXCLUDED.net_pnl, "
                "outcome = EXCLUDED.outcome, "
                "exit_reason = EXCLUDED.exit_reason, "
                "link_method = EXCLUDED.link_method, "
                "recorded_at = EXCLUDED.recorded_at"
                if self.backend == "postgres"
                else ""
            )
            for row in rows_to_insert:
                connection.execute(
                    f"""
                    {verb} trade_outcomes (
                        instance_id,
                        decision_id,
                        position_id,
                        entry_order_id,
                        entry_ticket,
                        entry_time,
                        entry_price,
                        exit_time,
                        exit_price,
                        action,
                        symbol,
                        volume,
                        pnl,
                        commission,
                        swap,
                        net_pnl,
                        outcome,
                        exit_reason,
                        link_method,
                        recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    {conflict_sql}
                    """,
                    (
                        self.instance_id,
                        row["decision_id"],
                        row["position_id"],
                        row["entry_order_id"],
                        row["entry_ticket"],
                        row["entry_time"],
                        row["entry_price"],
                        row["exit_time"],
                        row["exit_price"],
                        row["action"],
                        row["symbol"],
                        row["volume"],
                        row["pnl"],
                        row["commission"],
                        row["swap"],
                        row["net_pnl"],
                        row["outcome"],
                        row["exit_reason"],
                        row["link_method"],
                        recorded_at,
                    ),
                )
            connection.commit()

        analytics = self.trade_outcome_analytics(limit=100, symbol=symbol, instance_id=effective_instance_id)
        return {
            "status": "trade-outcomes-synced",
            "symbol": symbol,
            "instance_id": effective_instance_id,
            "current_only": current_only,
            "latest_sync_seen_at": latest_sync_seen_at,
            "strict_bot_entries": len(bot_entries),
            "linked_closed_positions": len(rows_to_insert),
            "orphan_entries": orphan_entries,
            "open_positions": open_positions,
            "analytics": analytics,
        }

    def trade_outcome_analytics(
        self,
        limit: int = 100,
        *,
        symbol: str | None = None,
        instance_id: str | None = None,
    ) -> dict[str, object]:
        limit = max(1, min(limit, 10_000))
        clauses: list[str] = []
        params_list: list[object] = []
        if symbol:
            clauses.append("t.symbol = ?")
            params_list.append(symbol)
        if instance_id is not None:
            clauses.append("t.instance_id = ?")
            params_list.append(instance_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params = tuple(params_list)
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            summary = connection.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN outcome = 'win' THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN outcome = 'loss' THEN 1 ELSE 0 END) AS losses,
                    SUM(net_pnl) AS net_pnl,
                    AVG(net_pnl) AS avg_net_pnl,
                    AVG(CASE WHEN outcome = 'win' THEN net_pnl END) AS avg_win,
                    AVG(CASE WHEN outcome = 'loss' THEN net_pnl END) AS avg_loss
                FROM trade_outcomes t
                {where}
                """,
                params,
            ).fetchone()
            rows = connection.execute(
                f"""
                SELECT t.*, d.created_at AS decision_created_at, d.source AS decision_source,
                       d.score AS decision_score, d.risk_level AS decision_risk_level
                FROM trade_outcomes t
                JOIN decisions d ON d.id = t.decision_id
                {where}
                ORDER BY t.exit_time DESC, t.id DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
        items = [dict(row) for row in rows]
        total = int(summary["total"] or 0) if summary else 0
        wins = int(summary["wins"] or 0) if summary else 0
        losses = int(summary["losses"] or 0) if summary else 0
        return {
            "limit": limit,
            "symbol": symbol,
            "instance_id": instance_id,
            "total": total,
            "returned": len(items),
            "wins": wins,
            "losses": losses,
            "winrate_pct": round(wins / (wins + losses) * 100.0, 2) if wins or losses else None,
            "net_pnl": round(float(summary["net_pnl"] or 0.0), 2) if summary else 0.0,
            "avg_net_pnl": round(float(summary["avg_net_pnl"]), 5) if summary and summary["avg_net_pnl"] is not None else None,
            "avg_win": round(float(summary["avg_win"]), 5) if summary and summary["avg_win"] is not None else None,
            "avg_loss": round(float(summary["avg_loss"]), 5) if summary and summary["avg_loss"] is not None else None,
            "items": items,
        }

    def _analytics_decision(self, row: dict[str, object]) -> dict[str, object]:
        payload = _parse_payload(str(row.pop("payload_json", "{}")))
        risk = _payload_dict(payload.get("risk"))
        horizon = _payload_dict(payload.get("horizon"))
        risk_reason = str(risk.get("reason") or row.get("execution_message") or "")
        return {
            **row,
            "risk_allowed": bool(row.get("risk_allowed")),
            "execution_accepted": bool(row.get("execution_accepted")),
            "risk_reason": risk_reason,
            "block_category": _block_category(risk_reason),
            "horizon": str(horizon.get("horizon") or "UNKNOWN"),
            "score_bucket": _score_bucket(row.get("score")),
            "spread_points": _spread_points(row.get("spread")),
            "spread_at_send_points": _spread_points(row.get("spread_at_send")),
        }

    def _analytics_outcome(self, row: dict[str, object]) -> dict[str, object]:
        payload = _parse_payload(str(row.pop("payload_json", "{}")))
        horizon = _payload_dict(payload.get("horizon"))
        direction_correct = row.get("direction_correct")
        return {
            **row,
            "risk_allowed": bool(row.get("risk_allowed")),
            "execution_accepted": bool(row.get("execution_accepted")),
            "direction_correct": None if direction_correct is None else bool(direction_correct),
            "outcome": "open" if direction_correct is None else "win" if bool(direction_correct) else "loss",
            "horizon": str(horizon.get("horizon") or "UNKNOWN"),
            "outcome_horizon": _horizon_label(int(row["horizon_minutes"])),
            "score_bucket": _score_bucket(row.get("score")),
            "spread_points": _spread_points(row.get("spread")),
            "spread_at_send_points": _spread_points(row.get("spread_at_send")),
            "signed_result_points": _signed_result_points(str(row.get("action") or ""), row.get("move_points")),
            "payload": payload,
        }

    def pending_outcomes(self, *, horizon_minutes: int, now: datetime | None = None, limit: int = 200) -> list[dict[str, object]]:
        current = now or datetime.now(timezone.utc)
        cutoff = current.timestamp() - horizon_minutes * 60
        instance_filter = self.instance_id
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT d.id, d.instance_id, d.created_at, d.symbol, d.price, d.action, d.score, d.risk_allowed
                FROM decisions d
                LEFT JOIN outcomes o
                  ON o.decision_id = d.id AND o.horizon_minutes = ?
                WHERE o.id IS NULL
                  AND d.instance_id = ?
                ORDER BY d.id ASC
                LIMIT ?
                """,
                (horizon_minutes, instance_filter, limit),
            ).fetchall()
        return [
            dict(row)
            for row in rows
            if datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00")).timestamp() <= cutoff
        ]

    def record_outcome(
        self,
        *,
        decision_id: int,
        horizon_minutes: int,
        evaluated_at: datetime,
        price_after: float,
        move_points: float,
        direction_correct: bool | None,
    ) -> int:
        with self._connect() as connection:
            verb = "INSERT INTO" if self.backend == "postgres" else "INSERT OR REPLACE INTO"
            conflict_sql = (
                "ON CONFLICT(decision_id, horizon_minutes) DO UPDATE SET "
                "instance_id = EXCLUDED.instance_id, "
                "evaluated_at = EXCLUDED.evaluated_at, "
                "price_after = EXCLUDED.price_after, "
                "move_points = EXCLUDED.move_points, "
                "direction_correct = EXCLUDED.direction_correct "
                "RETURNING id"
                if self.backend == "postgres"
                else ""
            )
            cursor = connection.execute(
                f"""
                {verb} outcomes (
                    instance_id,
                    decision_id,
                    horizon_minutes,
                    evaluated_at,
                    price_after,
                    move_points,
                    direction_correct
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                {conflict_sql}
                """,
                (
                    self.instance_id,
                    decision_id,
                    horizon_minutes,
                    evaluated_at.isoformat(),
                    price_after,
                    move_points,
                    None if direction_correct is None else int(direction_correct),
                ),
            )
            connection.commit()
            if self.backend == "postgres":
                row = cursor.fetchone()
                return int(row["id"]) if row else 0
            return int(cursor.lastrowid)

    def daily_report(self, day: str | None = None) -> dict[str, object]:
        report_day = day or datetime.now(timezone.utc).date().isoformat()
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            deal_rows = connection.execute(
                """
                SELECT ticket, deal_time, symbol, action, entry, volume, price,
                       profit, commission, swap, position_id, magic, comment
                FROM deal_events
                WHERE substr(deal_time, 1, 10) = ?
                ORDER BY deal_time DESC, id DESC
                """,
                (report_day,),
            ).fetchall()
            all_deal_rows = connection.execute(
                """
                SELECT position_id, entry, magic, comment
                FROM deal_events
                """
            ).fetchall()
            decision_rows = connection.execute(
                """
                SELECT id, created_at, source, symbol, action, score, risk_level,
                       risk_allowed, lot_size, stop_loss, take_profit,
                       execution_accepted, execution_order_id, payload_json
                FROM decisions
                WHERE substr(created_at, 1, 10) = ?
                ORDER BY id DESC
                LIMIT 300
                """,
                (report_day,),
            ).fetchall()

        all_deals = [dict(row) for row in deal_rows]
        bot_position_ids = _bot_position_ids([dict(row) for row in all_deal_rows])
        deals = [item for item in all_deals if _is_bot_deal_row(item, bot_position_ids)]
        close_deals = [item for item in deals if str(item.get("entry") or "").upper() in {"OUT", "OUT_BY"}]
        realized_values = [
            float(item.get("profit") or 0.0) + float(item.get("commission") or 0.0) + float(item.get("swap") or 0.0)
            for item in close_deals
        ]
        decisions = []
        block_counts: Counter[str] = Counter()
        entry_reasons: list[dict[str, object]] = []
        for row in decision_rows:
            item = dict(row)
            payload = _parse_payload(str(item.pop("payload_json", "{}")))
            risk = _payload_dict(payload.get("risk"))
            signal = _payload_dict(payload.get("signal"))
            horizon = _payload_dict(payload.get("horizon"))
            risk_reason = str(risk.get("reason") or "")
            item["risk_reason"] = risk_reason
            item["horizon"] = horizon.get("horizon")
            item["signal_reasons"] = signal.get("reasons", []) if isinstance(signal.get("reasons"), list) else []
            decisions.append(item)
            if not bool(item.get("risk_allowed")):
                block_counts[_block_category(risk_reason)] += 1
            if bool(item.get("execution_accepted")) and item.get("action") in {"BUY", "SELL"}:
                entry_reasons.append(
                    {
                        "id": item.get("id"),
                        "time": item.get("created_at"),
                        "source": item.get("source"),
                        "symbol": item.get("symbol"),
                        "action": item.get("action"),
                        "score": item.get("score"),
                        "risk_level": item.get("risk_level"),
                        "lot_size": item.get("lot_size"),
                        "stop_loss": item.get("stop_loss"),
                        "take_profit": item.get("take_profit"),
                        "horizon": item.get("horizon"),
                        "why": risk_reason or "; ".join(str(reason) for reason in item["signal_reasons"][:3]),
                    }
                )

        wins = [value for value in realized_values if value > 0]
        losses = [value for value in realized_values if value < 0]
        return {
            "day": report_day,
            "realized_pnl": round(sum(realized_values), 2),
            "gross_profit": round(sum(wins), 2),
            "gross_loss": round(sum(losses), 2),
            "closed_deals": len(close_deals),
            "winning_closes": len(wins),
            "losing_closes": len(losses),
            "entry_deals": sum(1 for item in deals if str(item.get("entry") or "").upper() == "IN"),
            "all_deal_events": len(all_deals),
            "skipped_manual_deals": len(all_deals) - len(deals),
            "decision_count": len(decisions),
            "accepted_trade_count": len(entry_reasons),
            "blocked_count": sum(block_counts.values()),
            "top_block_reasons": [
                {"category": category, "count": count}
                for category, count in block_counts.most_common(8)
            ],
            "entry_reasons": entry_reasons[:10],
            "recent_deals": deals[:20],
        }

    def latest_outcomes(self, limit: int = 50) -> list[dict[str, object]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT o.id, o.decision_id, o.horizon_minutes, o.evaluated_at,
                       o.price_after, o.move_points, o.direction_correct,
                       d.symbol, d.action, d.score, d.price AS price_before
                FROM outcomes o
                JOIN decisions d ON d.id = o.decision_id
                ORDER BY o.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def forward_stats(self) -> list[dict[str, object]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT o.horizon_minutes, o.move_points, o.direction_correct,
                       d.action, d.risk_allowed
                FROM outcomes o
                JOIN decisions d ON d.id = o.decision_id
                ORDER BY o.horizon_minutes ASC, o.id ASC
                """
            ).fetchall()
        groups: dict[int, list[dict[str, object]]] = defaultdict(list)
        for row in rows:
            groups[int(row["horizon_minutes"])].append(dict(row))
        stats: list[dict[str, object]] = []
        for horizon_minutes in sorted(groups):
            items = groups[horizon_minutes]
            directional = [item for item in items if item["direction_correct"] is not None]
            correct = [item for item in directional if bool(item["direction_correct"])]
            moves = [float(item["move_points"]) for item in items]
            action_counts = Counter(str(item["action"]) for item in items)
            stats.append(
                {
                    "horizon_minutes": horizon_minutes,
                    "label": _horizon_label(horizon_minutes),
                    "total": len(items),
                    "directional_total": len(directional),
                    "direction_correct": len(correct),
                    "direction_accuracy_pct": round(len(correct) / len(directional) * 100, 2) if directional else None,
                    "avg_move_points": round(sum(moves) / len(moves), 3) if moves else None,
                    "avg_abs_move_points": round(sum(abs(move) for move in moves) / len(moves), 3) if moves else None,
                    "action_counts": dict(action_counts),
                    "risk_allowed_count": sum(1 for item in items if bool(item["risk_allowed"])),
                }
            )
        return stats

    def _init_db(self) -> None:
        id_column = "SERIAL PRIMARY KEY" if self.backend == "postgres" else "INTEGER PRIMARY KEY AUTOINCREMENT"
        instance_column = "TEXT NOT NULL" if self.backend == "postgres" else "TEXT NOT NULL DEFAULT 'local'"
        with self._connect() as connection:
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS decisions (
                    id {id_column},
                    instance_id {instance_column},
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    price REAL NOT NULL,
                    spread REAL NOT NULL,
                    action TEXT NOT NULL,
                    score REAL NOT NULL,
                    confidence INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_allowed INTEGER NOT NULL,
                    lot_size REAL NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    execution_accepted INTEGER NOT NULL,
                    execution_order_id TEXT,
                    execution_message TEXT,
                    requested_price REAL,
                    filled_price REAL,
                    slippage REAL,
                    latency_ms INTEGER,
                    spread_at_send REAL,
                    order_check_retcode INTEGER,
                    order_send_retcode INTEGER,
                    order_check_comment TEXT,
                    order_send_comment TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            _ensure_columns(
                connection,
                "decisions",
                {
                    "instance_id": "TEXT NOT NULL DEFAULT 'local'",
                    "requested_price": "REAL",
                    "execution_message": "TEXT",
                    "filled_price": "REAL",
                    "slippage": "REAL",
                    "latency_ms": "INTEGER",
                    "spread_at_send": "REAL",
                    "order_check_retcode": "INTEGER",
                    "order_send_retcode": "INTEGER",
                    "order_check_comment": "TEXT",
                    "order_send_comment": "TEXT",
                },
            )
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS execution_events (
                    id {id_column},
                    instance_id {instance_column},
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    lot_size REAL,
                    execution_accepted INTEGER NOT NULL,
                    execution_order_id TEXT,
                    execution_message TEXT,
                    requested_price REAL,
                    filled_price REAL,
                    slippage REAL,
                    latency_ms INTEGER,
                    spread_at_send REAL,
                    order_check_retcode INTEGER,
                    order_send_retcode INTEGER,
                    order_check_comment TEXT,
                    order_send_comment TEXT
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_decisions_created ON decisions(created_at)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_decisions_symbol ON decisions(symbol)")
            _ensure_columns(connection, "execution_events", {"instance_id": "TEXT NOT NULL DEFAULT 'local'"})
            connection.execute("CREATE INDEX IF NOT EXISTS idx_execution_events_created ON execution_events(created_at)")
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS deal_events (
                    id {id_column},
                    instance_id {instance_column},
                    ticket TEXT NOT NULL,
                    synced_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    order_id TEXT,
                    position_id TEXT,
                    deal_time TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    entry TEXT NOT NULL,
                    volume REAL NOT NULL,
                    price REAL NOT NULL,
                    profit REAL NOT NULL,
                    commission REAL NOT NULL,
                    swap REAL NOT NULL,
                    magic INTEGER,
                    comment TEXT,
                    raw_json TEXT,
                    UNIQUE(instance_id, ticket)
                )
                """
            )
            _ensure_columns(
                connection,
                "deal_events",
                {
                    "instance_id": "TEXT NOT NULL DEFAULT 'local'",
                    "last_seen_sync_at": "TEXT",
                },
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_deal_events_time ON deal_events(deal_time)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_deal_events_symbol ON deal_events(symbol)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_deal_events_last_seen ON deal_events(last_seen_sync_at)")
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS outcomes (
                    id {id_column},
                    instance_id {instance_column},
                    decision_id INTEGER NOT NULL,
                    horizon_minutes INTEGER NOT NULL,
                    evaluated_at TEXT NOT NULL,
                    price_after REAL NOT NULL,
                    move_points REAL NOT NULL,
                    direction_correct INTEGER,
                    UNIQUE(decision_id, horizon_minutes)
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_outcomes_decision ON outcomes(decision_id)")
            _ensure_columns(connection, "outcomes", {"instance_id": "TEXT NOT NULL DEFAULT 'local'"})
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS trade_outcomes (
                    id {id_column},
                    instance_id {instance_column},
                    decision_id INTEGER NOT NULL UNIQUE,
                    position_id TEXT NOT NULL,
                    entry_order_id TEXT,
                    entry_ticket TEXT,
                    entry_time TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_time TEXT NOT NULL,
                    exit_price REAL NOT NULL,
                    action TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    volume REAL NOT NULL,
                    pnl REAL NOT NULL,
                    commission REAL NOT NULL,
                    swap REAL NOT NULL,
                    net_pnl REAL NOT NULL,
                    outcome TEXT NOT NULL,
                    exit_reason TEXT NOT NULL,
                    link_method TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_trade_outcomes_decision ON trade_outcomes(decision_id)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_trade_outcomes_position ON trade_outcomes(position_id)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_trade_outcomes_exit_time ON trade_outcomes(exit_time)")
            _ensure_columns(connection, "trade_outcomes", {"instance_id": "TEXT NOT NULL DEFAULT 'local'"})
            connection.commit()


def _parse_payload(value: str) -> dict[str, Any]:
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


BOT_MAGIC = 260427
BOT_COMMENT_MARKER = "xauusd"


def _bot_position_ids(rows: list[dict[str, object]]) -> set[str]:
    ids: set[str] = set()
    for row in rows:
        position_id = row.get("position_id")
        if not position_id:
            continue
        if _is_entry_row(row) and _has_strict_bot_identity(row):
            ids.add(str(position_id))
    return ids


def _is_bot_deal_row(row: dict[str, object], bot_position_ids: set[str]) -> bool:
    if _is_entry_row(row):
        return _has_strict_bot_identity(row)
    if _has_strict_bot_identity(row):
        return True
    position_id = row.get("position_id")
    return bool(position_id) and str(position_id) in bot_position_ids


def _is_entry_row(row: dict[str, object]) -> bool:
    return str(row.get("entry") or "").upper() == "IN"


def _has_strict_bot_identity(row: dict[str, object]) -> bool:
    try:
        magic = int(row.get("magic") or 0)
    except (TypeError, ValueError):
        magic = 0
    comment = str(row.get("comment") or "").lower()
    return magic == BOT_MAGIC and BOT_COMMENT_MARKER in comment


def _deal_cashflow(row: dict[str, object]) -> float:
    return (
        float(row.get("profit") or 0.0)
        + float(row.get("commission") or 0.0)
        + float(row.get("swap") or 0.0)
    )


def _exit_reason(row: dict[str, object] | None) -> str:
    if row is None:
        return "open"
    comment = str(row.get("comment") or "").lower()
    if "tp" in comment:
        return "take_profit"
    if "sl" in comment or "stop" in comment:
        return "stop_loss"
    return "closed"


def _latest_deal_sync_marker(rows: list[dict[str, object]]) -> str | None:
    markers = [str(row.get("last_seen_sync_at")) for row in rows if row.get("last_seen_sync_at")]
    return max(markers) if markers else None


def _filter_current_deal_sync(
    rows: list[dict[str, object]],
    latest_sync_seen_at: str | None,
) -> list[dict[str, object]]:
    if not latest_sync_seen_at:
        return rows
    return [row for row in rows if row.get("last_seen_sync_at") == latest_sync_seen_at]


def _payload_dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _without_payload(item: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in item.items() if key != "payload"}


def _agent_votes(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    votes: list[dict[str, object]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        votes.append(
            {
                "agent": item.get("agent"),
                "bias": item.get("bias"),
                "confidence": item.get("confidence"),
                "risk_level": item.get("risk_level"),
                "reason": item.get("reason"),
                "metadata": item.get("metadata") if isinstance(item.get("metadata"), dict) else {},
            }
        )
    return votes


def _agent_scorecard(outcomes: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], dict[str, object]] = {}
    for outcome in outcomes:
        move_points = outcome.get("move_points")
        if move_points is None:
            continue
        try:
            move = float(move_points)
        except (TypeError, ValueError):
            continue
        payload = outcome.get("payload")
        if not isinstance(payload, dict):
            continue
        signal = _payload_dict(payload.get("signal"))
        for vote in _agent_votes(signal.get("agent_decisions")):
            bias = str(vote.get("bias") or "")
            if bias not in {"BUY", "SELL"}:
                continue
            agent = str(vote.get("agent") or "unknown")
            key = (agent, bias)
            group = groups.setdefault(
                key,
                {
                    "agent": agent,
                    "bias": bias,
                    "total": 0,
                    "wins": 0,
                    "losses": 0,
                    "final_action_agree": 0,
                    "final_action_conflict": 0,
                    "blocked_supported": 0,
                    "signed_points": [],
                    "confidence_values": [],
                },
            )
            signed = move if bias == "BUY" else -move
            group["total"] = int(group["total"]) + 1
            if signed > 0:
                group["wins"] = int(group["wins"]) + 1
            elif signed < 0:
                group["losses"] = int(group["losses"]) + 1
            final_action = str(outcome.get("action") or "")
            if final_action in {"BUY", "SELL"}:
                if final_action == bias:
                    group["final_action_agree"] = int(group["final_action_agree"]) + 1
                    if not bool(outcome.get("risk_allowed")):
                        group["blocked_supported"] = int(group["blocked_supported"]) + 1
                else:
                    group["final_action_conflict"] = int(group["final_action_conflict"]) + 1
            signed_points = group["signed_points"]
            if isinstance(signed_points, list):
                signed_points.append(signed)
            confidence_values = group["confidence_values"]
            if isinstance(confidence_values, list) and vote.get("confidence") is not None:
                try:
                    confidence_values.append(float(vote.get("confidence") or 0.0))
                except (TypeError, ValueError):
                    pass

    rows: list[dict[str, object]] = []
    for group in groups.values():
        total = int(group["total"])
        wins = int(group["wins"])
        signed_points = group.pop("signed_points")
        confidence_values = group.pop("confidence_values")
        avg_signed = _avg([float(item) for item in signed_points]) if isinstance(signed_points, list) else None
        avg_confidence = _avg([float(item) for item in confidence_values]) if isinstance(confidence_values, list) else None
        rows.append(
            {
                **group,
                "winrate_pct": round(wins / total * 100.0, 2) if total else None,
                "final_action_agreement_pct": round(int(group["final_action_agree"]) / total * 100.0, 2) if total else None,
                "avg_signed_points": avg_signed,
                "avg_confidence": avg_confidence,
            }
        )
    return sorted(rows, key=lambda row: (row["winrate_pct"] if row["winrate_pct"] is not None else -1, row["total"]), reverse=True)


def _spread_filter(decision: dict[str, object], risk_reason: str, risk_allowed: bool) -> dict[str, object]:
    lowered_reason = risk_reason.lower()
    blocked = (not risk_allowed) and (
        "spread too high" in lowered_reason or "spread above limit" in lowered_reason
    )
    controlled = risk_allowed and ("wide spread" in lowered_reason or "spread override" in lowered_reason)
    return {
        "spread": decision.get("spread"),
        "blocked": blocked,
        "controlled": controlled,
        "reason": risk_reason if blocked or controlled else "",
    }


def _trend_filters(agent_votes: list[dict[str, object]], signal_reasons: list[str]) -> list[dict[str, object]]:
    filters: list[dict[str, object]] = []
    for vote in agent_votes:
        agent = str(vote.get("agent") or "")
        metadata = vote.get("metadata") if isinstance(vote.get("metadata"), dict) else {}
        if agent in {"technical", "ai_technical"} or any(key in metadata for key in ("trend", "ema_fast", "ema_slow", "rsi")):
            filters.append(
                {
                    "agent": agent,
                    "bias": vote.get("bias"),
                    "confidence": vote.get("confidence"),
                    "reason": vote.get("reason"),
                    "metadata": metadata,
                }
            )
    if filters:
        return filters
    return [{"agent": "signal", "reason": reason} for reason in signal_reasons if "trend" in reason.lower()]


def _horizon_label(minutes: int) -> str:
    labels = {15: "15m", 60: "1h", 240: "4h", 1440: "1d"}
    return labels.get(minutes, f"{minutes}m")


def _block_category(reason: str) -> str:
    lowered = reason.lower()
    if not lowered:
        return "unknown"
    checks = [
        ("no trade signal", "no trade signal"),
        ("signal score below threshold", "signal score below threshold"),
        ("max open positions", "max open positions"),
        ("without sl/tp", "missing SL/TP"),
        ("pyramiding blocked", "pyramiding"),
        ("max trades per day", "daily trade cap"),
        ("max trades per month", "monthly trade cap"),
        ("daily loss limit", "daily loss limit"),
        ("floating loss limit", "floating loss limit"),
        ("portfolio risk budget", "portfolio risk budget"),
        ("risk budget too small", "risk budget too small"),
        ("lot size rounded", "lot rounded to zero"),
        ("account is not demo", "non-demo account"),
        ("spread above limit", "spread"),
    ]
    for marker, category in checks:
        if marker in lowered:
            return category
    return reason.split(":", 1)[0][:80]


def _score_bucket(value: object) -> str:
    try:
        score = abs(float(value or 0.0))
    except (TypeError, ValueError):
        return "unknown"
    if score < 60:
        return "<60"
    if score < 70:
        return "60-69"
    if score < 80:
        return "70-79"
    if score < 90:
        return "80-89"
    return "90+"


def _spread_points(value: object) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value) / 0.01, 1)
    except (TypeError, ValueError):
        return None


def _signed_result_points(action: str, move_points: object) -> float | None:
    if move_points is None:
        return None
    try:
        move = float(move_points)
    except (TypeError, ValueError):
        return None
    if action == "SELL":
        return round(-move, 2)
    if action == "BUY":
        return round(move, 2)
    return None


def _top_block_reasons(items: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, dict[str, object]] = {}
    for item in items:
        category = str(item.get("block_category") or "unknown")
        group = groups.setdefault(
            category,
            {
                "category": category,
                "count": 0,
                "latest_reason": "",
                "latest_id": None,
                "actions": Counter(),
            },
        )
        group["count"] = int(group["count"]) + 1
        if not group["latest_reason"]:
            group["latest_reason"] = item.get("risk_reason") or ""
            group["latest_id"] = item.get("id")
        actions = group["actions"]
        if isinstance(actions, Counter):
            actions[str(item.get("action") or "UNKNOWN")] += 1
    rows = []
    for group in groups.values():
        actions = group.pop("actions")
        if isinstance(actions, Counter):
            group["actions"] = dict(actions)
        rows.append(group)
    return sorted(rows, key=lambda row: int(row["count"]), reverse=True)


def _profit_loss_summary(items: list[dict[str, object]]) -> dict[str, object]:
    wins = [item for item in items if item.get("direction_correct") is True]
    losses = [item for item in items if item.get("direction_correct") is False]
    signed = [float(item["signed_result_points"]) for item in items if item.get("signed_result_points") is not None]
    return {
        "total": len(items),
        "wins": len(wins),
        "losses": len(losses),
        "winrate_pct": round(len(wins) / len(items) * 100.0, 2) if items else None,
        "avg_signed_points": round(sum(signed) / len(signed), 2) if signed else None,
        "best_points": round(max(signed), 2) if signed else None,
        "worst_points": round(min(signed), 2) if signed else None,
    }


def _spread_win_loss(items: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for label, selected in (("win", [item for item in items if item.get("direction_correct") is True]), ("loss", [item for item in items if item.get("direction_correct") is False])):
        decision_spreads = [float(item["spread_points"]) for item in selected if item.get("spread_points") is not None]
        send_spreads = [float(item["spread_at_send_points"]) for item in selected if item.get("spread_at_send_points") is not None]
        rows.append(
            {
                "outcome": label,
                "count": len(selected),
                "avg_decision_spread_points": _avg(decision_spreads),
                "avg_send_spread_points": _avg(send_spreads),
            }
        )
    return rows


def _group_performance(items: list[dict[str, object]], key: str) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in items:
        groups[str(item.get(key) or "UNKNOWN")].append(item)
    rows = [_performance_row(key, label, selected) for label, selected in groups.items()]
    return sorted(rows, key=lambda row: (row["winrate_pct"] if row["winrate_pct"] is not None else -1, row["total"]), reverse=True)


def _score_performance(items: list[dict[str, object]]) -> list[dict[str, object]]:
    order = {"<60": 0, "60-69": 1, "70-79": 2, "80-89": 3, "90+": 4, "unknown": 5}
    rows = _group_performance(items, "score_bucket")
    return sorted(rows, key=lambda row: order.get(str(row["score_bucket"]), 99))


def _positive_rows(rows: object, label_key: str) -> list[dict[str, object]]:
    if not isinstance(rows, list):
        return []
    selected = [
        row
        for row in rows
        if isinstance(row, dict)
        and int(row.get("total") or 0) >= 1
        and (row.get("avg_signed_points") is None or float(row.get("avg_signed_points") or 0.0) >= 0.0)
    ]
    return sorted(
        selected,
        key=lambda row: (
            float(row.get("avg_signed_points") or 0.0),
            float(row.get("winrate_pct") or 0.0),
            int(row.get("total") or 0),
        ),
        reverse=True,
    )[:10]


def _performance_row(key: str, label: str, items: list[dict[str, object]]) -> dict[str, object]:
    wins = [item for item in items if item.get("direction_correct") is True]
    losses = [item for item in items if item.get("direction_correct") is False]
    signed = [float(item["signed_result_points"]) for item in items if item.get("signed_result_points") is not None]
    spreads = [float(item["spread_points"]) for item in items if item.get("spread_points") is not None]
    return {
        key: label,
        "total": len(items),
        "wins": len(wins),
        "losses": len(losses),
        "winrate_pct": round(len(wins) / len(items) * 100.0, 2) if items else None,
        "avg_signed_points": round(sum(signed) / len(signed), 2) if signed else None,
        "avg_spread_points": _avg(spreads),
    }


def _ensure_columns(connection: _JournalConnection, table: str, columns: dict[str, str]) -> None:
    if connection.backend == "postgres":
        rows = connection.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = ?
            """
            ,
            (table,),
        ).fetchall()
        existing = {str(row["column_name"]) for row in rows}
    else:
        existing = {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, column_type in columns.items():
        if name not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {column_type}")


def _avg(values: list[float] | list[int]) -> float | None:
    return round(sum(values) / len(values), 5) if values else None


def _value_counts(values: object) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for value in values:
        if value is None:
            counts["null"] += 1
        else:
            counts[str(value)] += 1
    return dict(counts)


def _row_value(row: Any, key: str) -> Any:
    if hasattr(row, "keys"):
        return row[key]
    return row[0]


def _param_sql(query: str, backend: str) -> str:
    if backend != "postgres":
        return query
    return query.replace("%", "%%").replace("?", "%s")


def _instance_where(instance_id: str | None, *, alias: str | None = None) -> tuple[str, tuple[object, ...]]:
    if instance_id is None:
        return "", ()
    column = f"{alias}.instance_id" if alias else "instance_id"
    return f"WHERE {column} = ?", (instance_id,)


def _env_value(name: str) -> str | None:
    return os.getenv(name) or _value_from_dotenv(name)


def _database_url_from_env(path: Path) -> str | None:
    if path != Path("data/journal/trades.sqlite3"):
        return None
    return _env_value("DATABASE_URL")


def _value_from_dotenv(name: str) -> str | None:
    for directory in (Path.cwd(), *Path.cwd().parents):
        env_path = directory / ".env"
        if not env_path.exists():
            continue
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            if key.strip() != name:
                continue
            value = value.strip().strip('"').strip("'")
            return value or None
    return None
