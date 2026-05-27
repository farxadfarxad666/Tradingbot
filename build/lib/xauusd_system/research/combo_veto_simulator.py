from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.research.journal_db import connect_journal


DEFAULT_DIMENSIONS = ("session", "action", "score_bucket", "gold_regime")


def build_combo_veto_simulator_report(
    *,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    output_path: str | Path | None = "artifacts/combo_veto_simulator.json",
    symbol: str | None = "GOLD",
    dimensions: tuple[str, ...] = DEFAULT_DIMENSIONS,
    min_combo_sample: int = 5,
    bad_winrate_pct: float = 45.0,
    train_fraction: float = 0.70,
    top_n: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Simulate vetoing bad realized trade combinations.

    Report-only. This identifies candidate veto keys on the chronological train
    split, then measures what would happen if those keys were removed from
    train/forward/all closed trades. It does not change runtime risk logic.
    """

    rows = [_row_features(row) for row in _load_rows(Path(journal_path), symbol=symbol)]
    train, forward = _chronological_split(rows, train_fraction=train_fraction)
    train_combos = _combo_metrics(train, dimensions=dimensions)
    all_combos = _combo_metrics(rows, dimensions=dimensions)
    forward_combos = _combo_metrics(forward, dimensions=dimensions)
    candidates = _candidate_vetoes(
        train_combos,
        all_combos=all_combos,
        forward_combos=forward_combos,
        min_combo_sample=min_combo_sample,
        bad_winrate_pct=bad_winrate_pct,
    )
    watchlist = _bad_combo_watchlist(
        all_combos,
        candidate_keys={str(candidate["combo_key"]) for candidate in candidates},
        min_combo_sample=min_combo_sample,
        bad_winrate_pct=bad_winrate_pct,
    )
    report = {
        "status": "combo-veto-simulator-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "realized_combo_veto_report_only",
            "source": "trade_outcomes joined to decisions.payload_json",
            "dimensions": dimensions,
            "train_fraction": train_fraction,
            "min_combo_sample": min_combo_sample,
            "bad_winrate_pct": bad_winrate_pct,
            "candidate_policy": "candidate discovered only on train split when sample is enough, WR is weak, and net PnL is negative",
            "live_integration": "disabled",
        },
        "scope": {"symbol": symbol},
        "data_coverage": {
            "trade_outcomes": len(rows),
            "train_count": len(train),
            "forward_count": len(forward),
        },
        "baseline": {
            "all": _metrics(rows),
            "train": _metrics(train),
            "forward": _metrics(forward),
        },
        "candidate_vetoes": candidates,
        "watchlist_not_promoted": watchlist,
        "simulation": {
            f"top_{n}": _simulate_veto(rows, train, forward, candidates[:n], dimensions=dimensions)
            for n in top_n
        },
        "combo_metrics": all_combos[:100],
        "examples": rows[:50],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _load_rows(path: Path, *, symbol: str | None) -> list[dict[str, object]]:
    where = "WHERE t.symbol = ?" if symbol else ""
    params: tuple[object, ...] = (symbol,) if symbol else ()
    with connect_journal(path) as conn:
        rows = conn.execute(
            f"""
            SELECT t.decision_id, t.position_id, t.entry_time, t.exit_time,
                   t.action, t.symbol, t.net_pnl, t.outcome, t.exit_reason,
                   d.score, d.confidence, d.risk_level, d.source, d.payload_json
            FROM trade_outcomes t
            JOIN decisions d ON d.id = t.decision_id
            {where}
            ORDER BY t.entry_time ASC, t.id ASC
            """,
            params,
        ).fetchall()
    return [dict(row) for row in rows]


def _row_features(row: dict[str, object]) -> dict[str, object]:
    score = _float(row.get("score"))
    confidence = _float(row.get("confidence"))
    net_pnl = _float(row.get("net_pnl"))
    payload = _parse_payload(str(row.get("payload_json") or "{}"))
    entry_time = _parse_time(str(row.get("entry_time") or ""))
    return {
        "decision_id": int(row.get("decision_id") or 0),
        "position_id": row.get("position_id"),
        "entry_time": row.get("entry_time"),
        "exit_time": row.get("exit_time"),
        "action": str(row.get("action") or "UNKNOWN").upper(),
        "symbol": row.get("symbol"),
        "source": row.get("source"),
        "risk_level": row.get("risk_level"),
        "score": round(score, 4),
        "confidence": round(confidence, 4),
        "score_bucket": _score_bucket(abs(score)),
        "confidence_bucket": _score_bucket(confidence),
        "session": _session(entry_time),
        "hour_utc": entry_time.astimezone(timezone.utc).hour,
        "gold_regime": _gold_regime(payload),
        "gold_bias": _gold_bias(payload),
        "exit_reason": row.get("exit_reason") or "unknown",
        "net_pnl": round(net_pnl, 2),
        "outcome": "win" if net_pnl > 0 else "loss" if net_pnl < 0 else "breakeven",
    }


def _chronological_split(
    rows: list[dict[str, object]],
    *,
    train_fraction: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if not rows:
        return [], []
    fraction = max(0.1, min(0.9, train_fraction))
    split_at = max(1, min(len(rows) - 1, int(len(rows) * fraction))) if len(rows) > 1 else len(rows)
    return rows[:split_at], rows[split_at:]


def _combo_metrics(rows: list[dict[str, object]], *, dimensions: tuple[str, ...]) -> list[dict[str, object]]:
    groups: dict[tuple[str, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[_combo_key(row, dimensions=dimensions)].append(row)
    output: list[dict[str, object]] = []
    for key, items in groups.items():
        output.append(
            {
                "combo_key": _format_combo_key(key),
                "combo": dict(zip(dimensions, key)),
                "metrics": _metrics(items),
            }
        )
    output.sort(key=lambda item: (float(item["metrics"].get("net_pnl") or 0.0), -int(item["metrics"].get("sample_count") or 0)))
    return output


def _candidate_vetoes(
    train_combos: list[dict[str, object]],
    *,
    all_combos: list[dict[str, object]],
    forward_combos: list[dict[str, object]],
    min_combo_sample: int,
    bad_winrate_pct: float,
) -> list[dict[str, object]]:
    all_by_key = {str(row["combo_key"]): row for row in all_combos}
    forward_by_key = {str(row["combo_key"]): row for row in forward_combos}
    candidates: list[dict[str, object]] = []
    for combo in train_combos:
        metrics = combo["metrics"]
        sample = int(metrics.get("sample_count") or 0)
        winrate = metrics.get("winrate_pct")
        net_pnl = float(metrics.get("net_pnl") or 0.0)
        if sample < min_combo_sample:
            continue
        if winrate is None or float(winrate) > bad_winrate_pct:
            continue
        if net_pnl >= 0.0:
            continue
        key = str(combo["combo_key"])
        all_metrics = all_by_key.get(key, {}).get("metrics", _metrics([]))
        forward_metrics = forward_by_key.get(key, {}).get("metrics", _metrics([]))
        candidates.append(
            {
                "combo_key": key,
                "combo": combo["combo"],
                "train": metrics,
                "forward": forward_metrics,
                "all": all_metrics,
                "avoided_train_loss": round(abs(net_pnl), 2),
                "rationale": (
                    f"train sample {sample}, WR {winrate} <= {bad_winrate_pct}, "
                    f"net PnL {net_pnl} < 0"
                ),
            }
        )
    candidates.sort(key=lambda row: (float(row.get("avoided_train_loss") or 0.0), int(row["train"].get("sample_count") or 0)), reverse=True)
    return candidates


def _bad_combo_watchlist(
    combos: list[dict[str, object]],
    *,
    candidate_keys: set[str],
    min_combo_sample: int,
    bad_winrate_pct: float,
) -> list[dict[str, object]]:
    watchlist: list[dict[str, object]] = []
    for combo in combos:
        key = str(combo["combo_key"])
        if key in candidate_keys:
            continue
        metrics = combo["metrics"]
        sample = int(metrics.get("sample_count") or 0)
        winrate = metrics.get("winrate_pct")
        net_pnl = float(metrics.get("net_pnl") or 0.0)
        if sample < min_combo_sample:
            continue
        if winrate is None or float(winrate) > bad_winrate_pct:
            continue
        if net_pnl >= 0.0:
            continue
        watchlist.append(
            {
                "combo_key": key,
                "combo": combo["combo"],
                "all": metrics,
                "promotion_status": "watch_only",
                "reason": "bad on all closed trades, but not proven by chronological train split",
            }
        )
    watchlist.sort(key=lambda row: (abs(float(row["all"].get("net_pnl") or 0.0)), int(row["all"].get("sample_count") or 0)), reverse=True)
    return watchlist


def _simulate_veto(
    all_rows: list[dict[str, object]],
    train_rows: list[dict[str, object]],
    forward_rows: list[dict[str, object]],
    candidates: list[dict[str, object]],
    *,
    dimensions: tuple[str, ...],
) -> dict[str, object]:
    veto_keys = {str(candidate["combo_key"]) for candidate in candidates}
    return {
        "veto_count": len(veto_keys),
        "veto_keys": sorted(veto_keys),
        "all": _simulate_slice(all_rows, veto_keys=veto_keys, dimensions=dimensions),
        "train": _simulate_slice(train_rows, veto_keys=veto_keys, dimensions=dimensions),
        "forward": _simulate_slice(forward_rows, veto_keys=veto_keys, dimensions=dimensions),
    }


def _simulate_slice(
    rows: list[dict[str, object]],
    *,
    veto_keys: set[str],
    dimensions: tuple[str, ...],
) -> dict[str, object]:
    kept = [row for row in rows if _format_combo_key(_combo_key(row, dimensions=dimensions)) not in veto_keys]
    vetoed = [row for row in rows if _format_combo_key(_combo_key(row, dimensions=dimensions)) in veto_keys]
    baseline = _metrics(rows)
    after = _metrics(kept)
    vetoed_metrics = _metrics(vetoed)
    return {
        "baseline": baseline,
        "after_veto": after,
        "vetoed": vetoed_metrics,
        "uplift": _uplift(after, baseline),
    }


def _metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    wins = [row for row in rows if row.get("outcome") == "win"]
    losses = [row for row in rows if row.get("outcome") == "loss"]
    breakeven = [row for row in rows if row.get("outcome") == "breakeven"]
    net_values = [_float(row.get("net_pnl")) for row in rows]
    gross_profit = sum(value for value in net_values if value > 0)
    gross_loss = abs(sum(value for value in net_values if value < 0))
    return {
        "sample_count": len(rows),
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": len(breakeven),
        "winrate_pct": round(len(wins) / (len(wins) + len(losses)) * 100.0, 2) if wins or losses else None,
        "net_pnl": round(sum(net_values), 2) if net_values else 0.0,
        "avg_net_pnl": round(sum(net_values) / len(net_values), 5) if net_values else None,
        "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss else None,
    }


def _uplift(after: dict[str, object], baseline: dict[str, object]) -> dict[str, object]:
    return {
        "sample_delta": int(after.get("sample_count") or 0) - int(baseline.get("sample_count") or 0),
        "winrate_delta": _delta(after.get("winrate_pct"), baseline.get("winrate_pct")),
        "net_pnl_delta": _delta(after.get("net_pnl"), baseline.get("net_pnl")),
        "avg_net_pnl_delta": _delta(after.get("avg_net_pnl"), baseline.get("avg_net_pnl")),
        "profit_factor_delta": _delta(after.get("profit_factor"), baseline.get("profit_factor")),
    }


def _combo_key(row: dict[str, object], *, dimensions: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(str(row.get(dimension) or "unknown") for dimension in dimensions)


def _format_combo_key(key: tuple[str, ...]) -> str:
    return "|".join(key)


def _score_bucket(value: float) -> str:
    if value < 70:
        return "<70"
    if value < 80:
        return "70-79"
    if value < 90:
        return "80-89"
    return "90+"


def _session(value: datetime) -> str:
    hour = value.astimezone(timezone.utc).hour
    if 7 <= hour < 12:
        return "london"
    if 12 <= hour < 16:
        return "overlap"
    if 16 <= hour < 20:
        return "new_york"
    if hour >= 21 or hour < 1:
        return "rollover"
    if 1 <= hour < 7:
        return "night"
    return "off_session"


def _gold_regime(payload: dict[str, Any]) -> str:
    for vote in _agent_votes(payload):
        if str(vote.get("agent") or "") == "gold_regime":
            metadata = vote.get("metadata") if isinstance(vote.get("metadata"), dict) else {}
            return str(metadata.get("regime") or "unknown")
    return "unknown"


def _gold_bias(payload: dict[str, Any]) -> str:
    for vote in _agent_votes(payload):
        if str(vote.get("agent") or "") == "gold_regime":
            return str(vote.get("bias") or "UNKNOWN").upper()
    return "UNKNOWN"


def _agent_votes(payload: dict[str, Any]) -> list[dict[str, object]]:
    signal = payload.get("signal") if isinstance(payload.get("signal"), dict) else {}
    rows = signal.get("agent_decisions") if isinstance(signal, dict) else []
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _parse_payload(value: str) -> dict[str, Any]:
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _float(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _delta(left: object, right: object) -> float | None:
    if left is None or right is None:
        return None
    return round(float(left) - float(right), 5)
