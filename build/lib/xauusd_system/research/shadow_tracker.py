from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.models import Candle
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.forward_m1_lab import build_forward_m1_lab_report
from xauusd_system.research.journal_db import connect_journal, journal_source_exists
from xauusd_system.research.mean_reversion_replay import _barriers, _metrics
from xauusd_system.research.meta_filter import _outcome_points
from xauusd_system.research.triple_barrier_replay import label_triple_barrier


def build_shadow_tracker_report(
    *,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    m1_prices_path: str | Path = "data/raw/xauusd_prices_m1.csv",
    output_path: str | Path | None = "artifacts/shadow_tracker.json",
    candidate_setups: list[dict[str, Any]] | None = None,
    m1_candles: list[Candle] | None = None,
    limit: int = 5000,
    top_n: int = 20,
    point: float = 0.01,
) -> dict[str, Any]:
    """Track live journal decisions that match forward-only setup candidates.

    Report-only. This does not create orders or alter risk. It answers: "when
    live analysis produced one of the candidate setup_ids, what would the
    TP/SL path have done on M1?"
    """

    candidates = candidate_setups if candidate_setups is not None else _candidate_setups(top_n=top_n)
    candidate_map = {str(item.get("setup_id")): item for item in candidates if item.get("setup_id")}
    m1_rows = _m1_rows(m1_prices_path, m1_candles)
    decisions = _load_decisions(Path(journal_path), limit=max(1, limit))
    rows = [
        row
        for decision in decisions
        for row in [_shadow_row(decision, candidate_map, m1_rows, point=point)]
        if row is not None
    ]
    unlabeled_reasons = _unlabeled_reasons(rows)
    report = {
        "status": "shadow-tracker-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "report_only_live_decision_shadow_tracking",
            "source": "journal decisions + forward_m1_lab candidate/watch setup_ids",
            "top_n": top_n,
            "limit": limit,
            "m1_prices_path": str(m1_prices_path),
            "promotion_policy": "never opens trades; evidence only for future shadow/promotion review",
            "live_integration": "disabled",
        },
        "data_coverage": {
            "candidate_setups": len(candidate_map),
            "decisions_scanned": len(decisions),
            "matched_decisions": len(rows),
            "labeled_decisions": len([row for row in rows if row.get("outcome") != "not_matured"]),
            "unlabeled_reasons": unlabeled_reasons,
            "m1_candles": len(m1_rows),
            "m1_start": m1_rows[0].time.isoformat() if m1_rows else None,
            "m1_end": m1_rows[-1].time.isoformat() if m1_rows else None,
        },
        "candidate_setups": list(candidate_map.values()),
        "summary": _metrics(rows),
        "by_setup": _by_setup(rows),
        "examples": rows[:100],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _candidate_setups(*, top_n: int) -> list[dict[str, Any]]:
    report = build_forward_m1_lab_report(output_path=None, top_n=top_n)
    return [
        item
        for item in report.get("setups", [])
        if isinstance(item, dict) and item.get("status") in {"candidate", "watch"}
    ]


def _load_decisions(path: Path, *, limit: int) -> list[dict[str, Any]]:
    if not journal_source_exists(path):
        return []
    with connect_journal(path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, source, symbol, price, action, score,
                   confidence, risk_allowed, stop_loss, take_profit, payload_json
            FROM decisions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def _shadow_row(
    decision: dict[str, Any],
    candidate_map: dict[str, dict[str, Any]],
    m1_rows: list[Candle],
    *,
    point: float,
) -> dict[str, Any] | None:
    payload = _parse_payload(str(decision.get("payload_json") or "{}"))
    signal = payload.get("signal") if isinstance(payload.get("signal"), dict) else {}
    forecast = signal.get("forecast") if isinstance(signal.get("forecast"), dict) else {}
    identity = forecast.get("setup_identity") if isinstance(forecast.get("setup_identity"), dict) else {}
    setup_id = str(identity.get("setup_id") or "")
    candidate = candidate_map.get(setup_id)
    if candidate is None:
        return None
    action = str(decision.get("action") or signal.get("action") or candidate.get("direction") or "").upper()
    if action not in {"BUY", "SELL"}:
        return None
    entry_time = _parse_time(str(decision.get("created_at") or ""))
    entry_price = _float(decision.get("price"))
    if not m1_rows:
        return _unlabeled(decision, candidate, setup_id, action, entry_time, entry_price, "missing M1 candles")
    if entry_time < m1_rows[0].time or entry_time > m1_rows[-1].time:
        return _unlabeled(decision, candidate, setup_id, action, entry_time, entry_price, "decision outside M1 coverage")
    stop_loss, take_profit = _barriers_for(decision, payload, candidate, action=action, entry_price=entry_price, point=point)
    horizon_bars = int((candidate.get("best_config") or {}).get("horizon_bars") or 16) * 15
    label = label_triple_barrier(
        m1_rows,
        entry_time=entry_time,
        action=action,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        horizon_bars=horizon_bars,
        point=point,
    )
    return {
        "decision_id": decision.get("id"),
        "created_at": decision.get("created_at"),
        "source": decision.get("source"),
        "symbol": decision.get("symbol"),
        "setup_id": setup_id,
        "candidate_status": candidate.get("status"),
        "action": action,
        "score": _float(decision.get("score")),
        "confidence": _float(decision.get("confidence")),
        "risk_allowed": bool(decision.get("risk_allowed")),
        "entry_price": round(entry_price, 5),
        "stop_loss": round(stop_loss, 5),
        "take_profit": round(take_profit, 5),
        "label": label.to_dict(),
        "outcome": label.outcome,
        "outcome_points": _outcome_points(label, action=action, entry_price=entry_price, point=point, sl_points=_sl_points(action, entry_price, stop_loss, point)),
    }


def _unlabeled(
    decision: dict[str, Any],
    candidate: dict[str, Any],
    setup_id: str,
    action: str,
    entry_time: datetime,
    entry_price: float,
    reason: str,
) -> dict[str, Any]:
    return {
        "decision_id": decision.get("id"),
        "created_at": entry_time.isoformat(),
        "source": decision.get("source"),
        "symbol": decision.get("symbol"),
        "setup_id": setup_id,
        "candidate_status": candidate.get("status"),
        "action": action,
        "score": _float(decision.get("score")),
        "confidence": _float(decision.get("confidence")),
        "risk_allowed": bool(decision.get("risk_allowed")),
        "entry_price": round(entry_price, 5),
        "outcome": "not_matured",
        "outcome_points": 0.0,
        "label": {
            "entry_time": entry_time.isoformat(),
            "action": action,
            "entry_price": round(entry_price, 5),
            "outcome": "not_matured",
            "reason": reason,
        },
    }


def _barriers_for(
    decision: dict[str, Any],
    payload: dict[str, Any],
    candidate: dict[str, Any],
    *,
    action: str,
    entry_price: float,
    point: float,
) -> tuple[float, float]:
    risk = payload.get("risk") if isinstance(payload.get("risk"), dict) else {}
    stop_loss = _float_or_none(decision.get("stop_loss") or risk.get("stop_loss"))
    take_profit = _float_or_none(decision.get("take_profit") or risk.get("take_profit"))
    if stop_loss is not None and take_profit is not None and stop_loss > 0 and take_profit > 0:
        return stop_loss, take_profit
    config = candidate.get("best_config") if isinstance(candidate.get("best_config"), dict) else {}
    tp_points = _float(config.get("tp_points")) or 100.0
    sl_points = _float(config.get("sl_points")) or 100.0
    return _barriers(action=action, entry_price=entry_price, tp_points=tp_points, sl_points=sl_points, point=point)


def _sl_points(action: str, entry_price: float, stop_loss: float, point: float) -> float:
    if action == "BUY":
        return abs(entry_price - stop_loss) / point
    return abs(stop_loss - entry_price) / point


def _by_setup(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("setup_id") or "unknown")].append(row)
    output = [{"setup_id": setup_id, "metrics": _metrics(items)} for setup_id, items in groups.items()]
    output.sort(key=lambda item: int(item["metrics"].get("matured_count") or 0), reverse=True)
    return output


def _unlabeled_reasons(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        if row.get("outcome") != "not_matured":
            continue
        label = row.get("label") if isinstance(row.get("label"), dict) else {}
        counts[str(label.get("reason") or "unknown")] += 1
    return dict(sorted(counts.items()))


def _m1_rows(path: str | Path, candles: list[Candle] | None) -> list[Candle]:
    if candles is not None:
        return candles
    target = Path(path)
    if not target.exists():
        return []
    by_time = {item.time: item for item in load_price_csv(target)}
    return [by_time[key] for key in sorted(by_time)]


def _parse_payload(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
