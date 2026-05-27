from __future__ import annotations

import json
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.models import Candle
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.journal_db import connect_journal
from xauusd_system.research.triple_barrier_replay import label_triple_barrier


def build_daily_replay_report(
    *,
    day: str,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    candles: list[Candle] | None = None,
    output_path: str | Path | None = None,
    horizon_bars: int = 16,
    tp_points: float = 100.0,
    sl_points: float = 100.0,
    min_confidence: float = 50.0,
    point: float = 0.01,
) -> dict[str, Any]:
    """Replay journal agent votes for one UTC day with triple-barrier labels."""

    price_rows = candles if candles is not None else load_price_csv(prices_path)
    day_candles = [candle for candle in price_rows if candle.time.date().isoformat() == day]
    decisions = _load_decisions(Path(journal_path), day)
    candle_times = [candle.time for candle in day_candles]

    dedup_seen: set[tuple[str, str, int]] = set()
    raw_counts: dict[str, Counter[str]] = defaultdict(Counter)
    dedup_counts: dict[str, Counter[str]] = defaultdict(Counter)
    examples: list[dict[str, object]] = []

    for decision in decisions:
        created_at = _parse_time(str(decision["created_at"]))
        candle_index = _candle_index(candle_times, created_at)
        if candle_index is None:
            continue
        payload = _parse_payload(str(decision.get("payload_json") or "{}"))
        agent_votes = _agent_votes(payload)
        for vote in agent_votes:
            agent = str(vote.get("agent") or "unknown")
            action = str(vote.get("bias") or "").upper()
            if action not in {"BUY", "SELL"}:
                continue
            confidence = _float(vote.get("confidence"))
            if confidence < min_confidence:
                continue
            entry_price = float(decision.get("price") or day_candles[candle_index].close)
            stop_loss, take_profit = _barriers(
                action=action,
                entry_price=entry_price,
                tp_points=tp_points,
                sl_points=sl_points,
                point=point,
            )
            label = label_triple_barrier(
                day_candles,
                entry_time=day_candles[candle_index].time,
                action=action,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                horizon_bars=horizon_bars,
                point=point,
            )
            raw_counts[agent][label.outcome] += 1
            key = (agent, action, candle_index)
            if key in dedup_seen:
                continue
            dedup_seen.add(key)
            dedup_counts[agent][label.outcome] += 1
            if len(examples) < 50:
                examples.append(
                    {
                        "decision_id": decision["id"],
                        "time": created_at.isoformat(),
                        "candle_time": day_candles[candle_index].time.isoformat(),
                        "agent": agent,
                        "action": action,
                        "confidence": confidence,
                        "outcome": label.outcome,
                        "reason": label.reason,
                        "entry_price": round(entry_price, 5),
                        "stop_loss": round(stop_loss, 5),
                        "take_profit": round(take_profit, 5),
                    }
                )

    report = {
        "status": "daily-replay-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "day": day,
        "method": {
            "horizon_bars": horizon_bars,
            "tp_points": tp_points,
            "sl_points": sl_points,
            "min_confidence": min_confidence,
            "point": point,
            "dedup_key": "agent + action + candle_index",
            "ambiguous_policy": "ambiguous is never counted as win",
        },
        "data_coverage": {
            "candles": len(day_candles),
            "price_start": day_candles[0].time.isoformat() if day_candles else None,
            "price_end": day_candles[-1].time.isoformat() if day_candles else None,
            "journal_decisions": len(decisions),
        },
        "agent_summary": _summary(dedup_counts),
        "raw_loop_summary": _summary(raw_counts),
        "examples": examples,
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _summary(counts: dict[str, Counter[str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for agent, counter in sorted(counts.items()):
        total = sum(counter.values())
        matured = total - counter.get("not_matured", 0)
        wins = counter.get("win", 0)
        losses = counter.get("loss", 0)
        ambiguous = counter.get("ambiguous", 0)
        rows.append(
            {
                "agent": agent,
                "total": total,
                "matured": matured,
                "wins": wins,
                "losses": losses,
                "timeouts": counter.get("timeout", 0),
                "ambiguous": ambiguous,
                "not_matured": counter.get("not_matured", 0),
                "winrate_ex_ambiguous_pct": round(wins / (wins + losses) * 100.0, 2)
                if wins + losses
                else None,
                "strict_winrate_pct": round(wins / matured * 100.0, 2) if matured else None,
            }
        )
    return rows


def _load_decisions(path: Path, day: str) -> list[dict[str, object]]:
    with connect_journal(path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, symbol, price, action, score, confidence, payload_json
            FROM decisions
            WHERE substr(created_at, 1, 10) = ?
            ORDER BY created_at ASC, id ASC
            """,
            (day,),
        ).fetchall()
    return [dict(row) for row in rows]


def _agent_votes(payload: dict[str, Any]) -> list[dict[str, object]]:
    signal = payload.get("signal") if isinstance(payload.get("signal"), dict) else {}
    rows = signal.get("agent_decisions") if isinstance(signal, dict) else []
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _barriers(
    *,
    action: str,
    entry_price: float,
    tp_points: float,
    sl_points: float,
    point: float,
) -> tuple[float, float]:
    if action == "BUY":
        return entry_price - sl_points * point, entry_price + tp_points * point
    return entry_price + sl_points * point, entry_price - tp_points * point


def _candle_index(times: list[datetime], value: datetime) -> int | None:
    index = bisect_left(times, value)
    if index >= len(times):
        return None
    return index


def _parse_payload(value: str) -> dict[str, Any]:
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _float(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
