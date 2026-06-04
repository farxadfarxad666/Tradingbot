from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.research.journal_db import connect_journal


def build_score_calibration_report(
    *,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    output_path: str | Path | None = "artifacts/score_calibration.json",
    symbol: str | None = "GOLD",
    min_isotonic_sample: int = 30,
) -> dict[str, Any]:
    """Calibrate journal score/confidence against realized closed PnL.

    Report-only. This does not change risk, lot sizing, or live execution.
    """

    rows = _load_rows(Path(journal_path), symbol=symbol)
    scored = [_row_features(row) for row in rows]
    labeled = [row for row in scored if row["label"] is not None]
    raw_score_brier = _brier(labeled, "score_probability")
    raw_confidence_brier = _brier(labeled, "confidence_probability")
    isotonic = _isotonic_report(labeled, min_sample=min_isotonic_sample)
    report = {
        "status": "score-calibration-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": {
            "mode": "realized_score_calibration_report_only",
            "source": "trade_outcomes joined to decisions",
            "probability_inputs": {
                "score_probability": "abs(decisions.score) / 100 clipped to [0, 1]",
                "confidence_probability": "decisions.confidence / 100 clipped to [0, 1]",
            },
            "breakeven_policy": "excluded from Brier/calibration labels; counted in bucket summaries",
            "isotonic": "optional sklearn IsotonicRegression, in-sample diagnostic only",
            "live_integration": "disabled",
        },
        "scope": {"symbol": symbol},
        "data_coverage": {
            "trade_outcomes": len(scored),
            "labeled_non_breakeven": len(labeled),
            "wins": sum(1 for row in labeled if row["label"] == 1),
            "losses": sum(1 for row in labeled if row["label"] == 0),
            "breakeven": sum(1 for row in scored if row["label"] is None),
        },
        "baseline": _metrics(scored),
        "brier": {
            "score_probability": raw_score_brier,
            "confidence_probability": raw_confidence_brier,
            "isotonic_score_probability": isotonic.get("brier"),
        },
        "isotonic": isotonic,
        "score_buckets": _bucket_summary(scored, "score_bucket"),
        "confidence_buckets": _bucket_summary(scored, "confidence_bucket"),
        "calibration_curve": _calibration_curve(labeled, "score_bucket", "score_probability"),
        "confidence_calibration_curve": _calibration_curve(labeled, "confidence_bucket", "confidence_probability"),
        "by_action": _bucket_summary(scored, "action"),
        "by_session": _bucket_summary(scored, "session"),
        "examples": scored[:50],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def write_calibration_mapping(
    *,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    output_path: str | Path = "artifacts/calibration_mapping.json",
    symbol: str | None = "GOLD",
    min_sample: int = 30,
) -> dict[str, Any] | None:
    """Generate the slim isotonic mapping artifact the aggregator consumes.

    The full score_calibration report is a multi-page diagnostic; the
    aggregator only needs the (raw_probability, calibrated_probability)
    pairs. This helper builds that subset so the live engine doesn't have
    to parse the larger report. Returns the written payload or None when
    the sample is too small / sklearn is missing.
    """
    rows = _load_rows(Path(journal_path), symbol=symbol)
    labeled = [row for row in (_row_features(row) for row in rows) if row["label"] is not None]
    isotonic = _isotonic_report(labeled, min_sample=min_sample)
    if not isotonic.get("available"):
        return None
    payload = {
        "status": "calibration-mapping-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "sample_count": isotonic["sample_count"],
        "in_sample_brier": isotonic["brier"],
        "warning": isotonic["warning"],
        "scope": {"symbol": symbol},
        "mapping_points": isotonic["mapping_points"],
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _load_rows(path: Path, *, symbol: str | None) -> list[dict[str, object]]:
    where = "WHERE t.symbol = ?" if symbol else ""
    params: tuple[object, ...] = (symbol,) if symbol else ()
    with connect_journal(path) as conn:
        rows = conn.execute(
            f"""
            SELECT t.decision_id, t.position_id, t.entry_time, t.exit_time,
                   t.action, t.symbol, t.net_pnl, t.outcome,
                   d.score, d.confidence, d.risk_level, d.source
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
    outcome = "win" if net_pnl > 0 else "loss" if net_pnl < 0 else "breakeven"
    return {
        "decision_id": int(row.get("decision_id") or 0),
        "position_id": row.get("position_id"),
        "entry_time": row.get("entry_time"),
        "exit_time": row.get("exit_time"),
        "action": str(row.get("action") or "UNKNOWN"),
        "symbol": row.get("symbol"),
        "source": row.get("source"),
        "risk_level": row.get("risk_level"),
        "score": round(score, 4),
        "confidence": round(confidence, 4),
        "score_probability": _probability(abs(score)),
        "confidence_probability": _probability(confidence),
        "score_bucket": _bucket(abs(score)),
        "confidence_bucket": _bucket(confidence),
        "session": _session(_parse_time(str(row.get("entry_time") or ""))),
        "net_pnl": round(net_pnl, 2),
        "outcome": outcome,
        "label": 1 if outcome == "win" else 0 if outcome == "loss" else None,
    }


def _metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    wins = [row for row in rows if row.get("label") == 1]
    losses = [row for row in rows if row.get("label") == 0]
    breakeven = [row for row in rows if row.get("label") is None]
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


def _bucket_summary(rows: list[dict[str, object]], key: str) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key) or "unknown")].append(row)
    return [
        {key: value, **_metrics(items)}
        for value, items in sorted(groups.items(), key=lambda item: item[0])
    ]


def _calibration_curve(rows: list[dict[str, object]], bucket_key: str, probability_key: str) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(bucket_key) or "unknown")].append(row)
    curve: list[dict[str, object]] = []
    for bucket, items in sorted(groups.items()):
        labels = [int(row["label"]) for row in items if row.get("label") is not None]
        probabilities = [_float(row.get(probability_key)) for row in items]
        if not labels:
            continue
        curve.append(
            {
                "bucket": bucket,
                "count": len(labels),
                "predicted_probability": round(sum(probabilities) / len(probabilities), 5) if probabilities else None,
                "empirical_probability": round(sum(labels) / len(labels), 5),
                "calibration_error": round((sum(probabilities) / len(probabilities)) - (sum(labels) / len(labels)), 5)
                if probabilities
                else None,
            }
        )
    return curve


def _brier(rows: list[dict[str, object]], probability_key: str) -> float | None:
    values = [
        (_float(row.get(probability_key)) - float(row["label"])) ** 2
        for row in rows
        if row.get("label") is not None
    ]
    return round(sum(values) / len(values), 6) if values else None


def _isotonic_report(rows: list[dict[str, object]], *, min_sample: int) -> dict[str, object]:
    if len(rows) < min_sample:
        return {
            "available": False,
            "reason": f"sample too small: {len(rows)} < {min_sample}",
        }
    try:
        from sklearn.isotonic import IsotonicRegression  # type: ignore[import-not-found]
    except ImportError:
        return {
            "available": False,
            "reason": "sklearn not installed",
        }
    x = [_float(row.get("score_probability")) for row in rows]
    y = [float(row["label"]) for row in rows]
    model = IsotonicRegression(out_of_bounds="clip")
    calibrated = [float(value) for value in model.fit_transform(x, y)]
    brier = round(sum((pred - label) ** 2 for pred, label in zip(calibrated, y)) / len(y), 6)
    points = [
        {"raw_probability": round(float(raw), 5), "calibrated_probability": round(float(cal), 5)}
        for raw, cal in zip(model.X_thresholds_, model.y_thresholds_)
    ]
    return {
        "available": True,
        "sample_count": len(rows),
        "brier": brier,
        "warning": "in-sample diagnostic only; do not use for live sizing before walk-forward validation",
        "mapping_points": points,
    }


def _bucket(value: float) -> str:
    if value < 50:
        return "<50"
    if value < 60:
        return "50-59"
    if value < 70:
        return "60-69"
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


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _probability(value: float) -> float:
    return round(max(0.0, min(1.0, value / 100.0)), 5)


def _float(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
