from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from xauusd_system.journal import BOT_COMMENT_MARKER, BOT_MAGIC
from xauusd_system.models import Candle
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.journal_db import connect_journal, journal_source_name


@dataclass(frozen=True)
class TruthTrade:
    trade_id: str
    source_decision_id: int
    link_method: str
    position_id: str
    entry_ticket: str
    entry_order_id: str
    action: str
    symbol: str
    volume: float
    entry_time: str
    entry_price: float
    stop_loss: float | None
    take_profit: float | None
    exit_time: str | None
    exit_price: float | None
    exit_reason: str
    pnl: float
    commission: float
    swap: float
    net_pnl: float
    mfe_points: float | None
    mae_points: float | None
    regime: str
    session: str
    news_state: str
    agent_votes: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_truth_dataset(
    *,
    journal_path: str | Path = "data/journal/trades.sqlite3",
    prices_path: str | Path | None = "data/raw/xauusd_prices.csv",
    candles: list[Candle] | None = None,
    output_path: str | Path | None = "artifacts/truth_dataset.json",
    require_linked_decision: bool = True,
    max_decision_lag_minutes: int = 30,
    point: float = 0.01,
    bot_magic: int = BOT_MAGIC,
    comment_marker: str = BOT_COMMENT_MARKER,
) -> dict[str, Any]:
    """Build canonical training rows from strict bot MT5 deals.

    Manual and orphan trades are excluded by default. A trade is usable when
    its strict bot entry deal can be linked to a journal decision by order id
    or by a close pre-entry timestamp match.
    """

    path = Path(journal_path)
    price_rows = candles
    if price_rows is None and prices_path is not None and Path(prices_path).exists():
        price_rows = load_price_csv(prices_path)
    price_rows = price_rows or []

    decisions, deals = _load_journal(path)
    decision_by_order = {
        str(row.get("execution_order_id")): row
        for row in decisions
        if row.get("execution_order_id")
    }
    accepted_decisions = [row for row in decisions if _is_directional(row.get("action"))]
    by_position = _strict_bot_deals_by_position(deals, bot_magic=bot_magic, comment_marker=comment_marker)

    rows: list[TruthTrade] = []
    skipped = defaultdict(int)
    used_decision_ids: set[int] = set()
    for position_id, position_deals in sorted(by_position.items()):
        entries = [row for row in position_deals if str(row.get("entry") or "").upper() == "IN"]
        if not entries:
            skipped["missing_entry"] += 1
            continue
        entry = sorted(entries, key=lambda row: str(row.get("deal_time") or ""))[0]
        decision, link_method = _linked_decision(
            entry,
            decision_by_order=decision_by_order,
            accepted_decisions=accepted_decisions,
            max_lag=timedelta(minutes=max_decision_lag_minutes),
            used_decision_ids=used_decision_ids,
        )
        if decision is None:
            skipped["orphan_entry"] += 1
            if require_linked_decision:
                continue
        else:
            used_decision_ids.add(int(decision.get("id") or 0))
        trade = _truth_trade_from_position(
            position_id=position_id,
            entry=entry,
            deals=position_deals,
            decision=decision,
            link_method=link_method,
            candles=price_rows,
            point=point,
        )
        rows.append(trade)

    payload = {
        "status": "truth-dataset-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "journal_path": journal_source_name(path),
        "strict_identity": {"magic": bot_magic, "comment_marker": comment_marker},
        "method": {
            "require_linked_decision": require_linked_decision,
            "max_decision_lag_minutes": max_decision_lag_minutes,
            "manual_and_orphan_trades": "excluded from training",
        },
        "data_coverage": {
            "trade_count": len(rows),
            "price_rows": len(price_rows),
            "price_start": price_rows[0].time.isoformat() if price_rows else None,
            "price_end": price_rows[-1].time.isoformat() if price_rows else None,
        },
        "skipped_counts": dict(skipped),
        "rows": [row.to_dict() for row in rows],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _load_journal(path: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    with connect_journal(path) as conn:
        decisions = [
            dict(row)
            for row in conn.execute(
                """
                SELECT id, created_at, source, symbol, action, score, confidence,
                       risk_allowed, lot_size, stop_loss, take_profit,
                       execution_accepted, execution_order_id, payload_json
                FROM decisions
                WHERE execution_accepted = 1 AND action IN ('BUY', 'SELL')
                ORDER BY created_at ASC, id ASC
                """
            ).fetchall()
        ]
        deals = [
            dict(row)
            for row in conn.execute(
                """
                SELECT ticket, order_id, position_id, deal_time, symbol, action,
                       entry, volume, price, profit, commission, swap, magic, comment
                FROM deal_events
                ORDER BY deal_time ASC, id ASC
                """
            ).fetchall()
        ]
    return decisions, deals


def _strict_bot_deals_by_position(
    deals: list[dict[str, object]],
    *,
    bot_magic: int,
    comment_marker: str,
) -> dict[str, list[dict[str, object]]]:
    bot_positions = {
        str(row.get("position_id"))
        for row in deals
        if row.get("position_id") and _is_entry(row) and _has_strict_identity(row, bot_magic, comment_marker)
    }
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in deals:
        position_id = row.get("position_id")
        if not position_id or str(position_id) not in bot_positions:
            continue
        grouped[str(position_id)].append(row)
    return grouped


def _linked_decision(
    entry: dict[str, object],
    *,
    decision_by_order: dict[str, dict[str, object]],
    accepted_decisions: list[dict[str, object]],
    max_lag: timedelta,
    used_decision_ids: set[int],
) -> tuple[dict[str, object] | None, str]:
    order_id = str(entry.get("order_id") or "")
    if order_id and order_id in decision_by_order:
        decision = decision_by_order[order_id]
        if int(decision.get("id") or 0) not in used_decision_ids:
            return decision, "order_id"

    entry_time = _parse_time(str(entry.get("deal_time") or ""))
    entry_action = str(entry.get("action") or "").upper()
    entry_symbol = str(entry.get("symbol") or "")
    best: tuple[timedelta, dict[str, object]] | None = None
    for decision in accepted_decisions:
        if int(decision.get("id") or 0) in used_decision_ids:
            continue
        if str(decision.get("action") or "").upper() != entry_action:
            continue
        if entry_symbol and str(decision.get("symbol") or "") and str(decision.get("symbol")) != entry_symbol:
            continue
        created_at = _parse_time(str(decision.get("created_at") or ""))
        lag = entry_time - created_at
        if lag < timedelta(seconds=0) or lag > max_lag:
            continue
        if best is None or lag < best[0]:
            best = (lag, decision)
    if best is None:
        return None, "unlinked"
    return best[1], "nearest_pre_entry"


def _truth_trade_from_position(
    *,
    position_id: str,
    entry: dict[str, object],
    deals: list[dict[str, object]],
    decision: dict[str, object] | None,
    link_method: str,
    candles: list[Candle],
    point: float,
) -> TruthTrade:
    sorted_deals = sorted(deals, key=lambda row: str(row.get("deal_time") or ""))
    close_deals = [row for row in sorted_deals if str(row.get("entry") or "").upper() in {"OUT", "OUT_BY"}]
    final_close = close_deals[-1] if close_deals else None
    cashflows = [_cashflow(row) for row in sorted_deals]
    commissions = [float(row.get("commission") or 0.0) for row in sorted_deals]
    swaps = [float(row.get("swap") or 0.0) for row in sorted_deals]
    entry_time = _parse_time(str(entry.get("deal_time") or ""))
    exit_time = _parse_time(str(final_close.get("deal_time"))) if final_close else None
    entry_price = float(entry.get("price") or 0.0)
    action = str(entry.get("action") or "").upper()
    payload = _decision_payload(decision)
    agent_votes = _agent_votes(payload)
    mfe, mae = _excursions(
        candles=candles,
        action=action,
        entry_time=entry_time,
        exit_time=exit_time,
        entry_price=entry_price,
        point=point,
    )
    stop_loss = _float_or_none(decision.get("stop_loss")) if decision else None
    take_profit = _float_or_none(decision.get("take_profit")) if decision else None
    return TruthTrade(
        trade_id=str(position_id),
        source_decision_id=int(decision.get("id") or 0) if decision else 0,
        link_method=link_method,
        position_id=str(position_id),
        entry_ticket=str(entry.get("ticket") or ""),
        entry_order_id=str(entry.get("order_id") or ""),
        action=action,
        symbol=str(entry.get("symbol") or ""),
        volume=float(entry.get("volume") or 0.0),
        entry_time=entry_time.isoformat(),
        entry_price=round(entry_price, 5),
        stop_loss=stop_loss,
        take_profit=take_profit,
        exit_time=exit_time.isoformat() if exit_time else None,
        exit_price=round(float(final_close.get("price") or 0.0), 5) if final_close else None,
        exit_reason=_exit_reason(final_close),
        pnl=round(sum(float(row.get("profit") or 0.0) for row in sorted_deals), 2),
        commission=round(sum(commissions), 2),
        swap=round(sum(swaps), 2),
        net_pnl=round(sum(cashflows), 2),
        mfe_points=mfe,
        mae_points=mae,
        regime=_regime(agent_votes),
        session=_session(entry_time),
        news_state=_news_state(payload),
        agent_votes=agent_votes,
    )


def _excursions(
    *,
    candles: list[Candle],
    action: str,
    entry_time: datetime,
    exit_time: datetime | None,
    entry_price: float,
    point: float,
) -> tuple[float | None, float | None]:
    if not candles or point <= 0:
        return None, None
    end = exit_time or candles[-1].time
    window = [candle for candle in candles if entry_time <= candle.time <= end]
    if not window:
        return None, None
    if action == "BUY":
        mfe = max((candle.high - entry_price) / point for candle in window)
        mae = max((entry_price - candle.low) / point for candle in window)
    else:
        mfe = max((entry_price - candle.low) / point for candle in window)
        mae = max((candle.high - entry_price) / point for candle in window)
    return round(max(mfe, 0.0), 2), round(max(mae, 0.0), 2)


def _agent_votes(payload: dict[str, Any]) -> list[dict[str, object]]:
    signal = payload.get("signal") if isinstance(payload.get("signal"), dict) else {}
    rows = signal.get("agent_decisions") if isinstance(signal, dict) else []
    if not isinstance(rows, list):
        return []
    votes: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        votes.append(
            {
                "agent": row.get("agent"),
                "bias": row.get("bias"),
                "confidence": row.get("confidence"),
                "risk_level": row.get("risk_level"),
                "reason": row.get("reason"),
                "metadata": row.get("metadata") if isinstance(row.get("metadata"), dict) else {},
            }
        )
    return votes


def _decision_payload(decision: dict[str, object] | None) -> dict[str, Any]:
    if decision is None:
        return {}
    try:
        payload = json.loads(str(decision.get("payload_json") or "{}"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _regime(agent_votes: list[dict[str, object]]) -> str:
    for vote in agent_votes:
        if vote.get("agent") != "gold_regime":
            continue
        metadata = vote.get("metadata")
        if isinstance(metadata, dict) and metadata.get("regime"):
            return str(metadata["regime"])
    return "unknown"


def _news_state(payload: dict[str, Any]) -> str:
    risk = payload.get("risk") if isinstance(payload.get("risk"), dict) else {}
    reason = str(risk.get("reason") or "").lower()
    if "high-impact news active" in reason:
        return "active"
    if "high-impact news soon" in reason:
        return "soon"
    return "unknown"


def _exit_reason(row: dict[str, object] | None) -> str:
    if row is None:
        return "open"
    comment = str(row.get("comment") or "").lower()
    if "tp" in comment:
        return "take_profit"
    if "sl" in comment or "stop" in comment:
        return "stop_loss"
    return "closed"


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


def _is_entry(row: dict[str, object]) -> bool:
    return str(row.get("entry") or "").upper() == "IN"


def _has_strict_identity(row: dict[str, object], bot_magic: int, comment_marker: str) -> bool:
    try:
        magic = int(row.get("magic") or 0)
    except (TypeError, ValueError):
        magic = 0
    return magic == bot_magic and comment_marker.lower() in str(row.get("comment") or "").lower()


def _cashflow(row: dict[str, object]) -> float:
    return float(row.get("profit") or 0.0) + float(row.get("commission") or 0.0) + float(row.get("swap") or 0.0)


def _is_directional(value: object) -> bool:
    return str(value or "").upper() in {"BUY", "SELL"}


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), 5)
    except (TypeError, ValueError):
        return None


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
