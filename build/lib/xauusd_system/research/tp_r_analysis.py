"""H4 — TP/R sensitivity analysis from realized journal data.

The deep audit flagged that with `take_profit_r_multiple=1.8` and realized
R:R = 1.61 (audit's number; 81% of closed trades exit on SL), the TP target
is set far enough that stops win the race more often than profitable
runners hit target. The audit recommends a walk-forward sweep over TP_R
∈ {1.2..2.0}.

A full walk-forward backtest would need intrabar M1 history to simulate
"would TP=1.4 have hit instead of waiting for 1.8?" — that's a separate
multi-hour module. This module gives the operator the realized data needed
to *decide* whether the sweep is even useful:

* per-setup realized R distribution (median, mean, p25/p75)
* exit_reason breakdown (tp / sl / manual / other)
* `tp_hit_rate_at_R` curve: for each candidate TP_R, what fraction of
  trades had favorable excursion ≥ that R (i.e. would have closed in
  profit if TP were placed there)

Output: dict; also writeable to ``artifacts/tp_r_analysis.json``. Live
trading is **not** affected by this module — it's report-only.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xauusd_system.journal import TradeJournal


CANDIDATE_R_MULTIPLES: tuple[float, ...] = (1.2, 1.4, 1.6, 1.8, 2.0)


@dataclass(frozen=True)
class TradeReplay:
    decision_id: int
    action: str
    setup_id: str
    realized_r: float | None
    planned_risk_usd: float | None
    net_pnl: float
    exit_reason: str
    max_favorable_r: float | None  # if pnl peaked higher than realized exit


def _extract_planned_risk(decision_payload: dict[str, Any]) -> float | None:
    """Reconstruct the planned $ risk for a decision from its journal payload.

    risk.allowed_lot_size × stop_distance × contract_size. Returns None when
    any field is missing or zero so callers can skip those rows.
    """
    risk = decision_payload.get("risk") or {}
    if not isinstance(risk, dict):
        return None

    # Preferred: the engine recorded the actual $ risk amount it sized for.
    try:
        amount = float(risk.get("risk_amount") or 0.0)
    except (TypeError, ValueError):
        amount = 0.0
    if amount > 0:
        return amount

    # Fallback: reconstruct from lot × stop_distance × contract_size, using
    # `execution.filled_price` (or `requested_price`) as the entry reference.
    lot = float(risk.get("lot_size") or 0.0)
    stop_loss = float(risk.get("stop_loss") or 0.0)
    if lot <= 0 or stop_loss <= 0:
        return None

    execution = decision_payload.get("execution") or {}
    entry_price = 0.0
    if isinstance(execution, dict):
        for key in ("filled_price", "requested_price"):
            try:
                entry_price = float(execution.get(key) or 0.0)
            except (TypeError, ValueError):
                entry_price = 0.0
            if entry_price > 0:
                break
    if entry_price <= 0:
        return None

    stop_distance = abs(entry_price - stop_loss)
    if stop_distance <= 0:
        return None
    contract_size = 100.0  # XAUUSD lot = 100 oz
    return lot * stop_distance * contract_size


def build_tp_r_analysis(
    *,
    limit: int = 5000,
    candidate_r_multiples: tuple[float, ...] = CANDIDATE_R_MULTIPLES,
    journal: TradeJournal | None = None,
    output_path: str | Path | None = "artifacts/tp_r_analysis.json",
) -> dict[str, Any]:
    journal = journal or TradeJournal()
    rows = journal.cost_benchmark_rows(limit=limit)

    trades: list[TradeReplay] = []
    realized_r_all: list[float] = []
    exit_breakdown: dict[str, int] = defaultdict(int)
    setup_distribution: dict[str, list[float]] = defaultdict(list)

    for raw in rows:
        net_pnl = float(raw.get("net_pnl") or 0.0)
        action = str(raw.get("action") or "")
        exit_reason = str(raw.get("outcome") or "unknown") or "unknown"
        exit_breakdown[exit_reason] += 1

        payload_json = raw.get("payload_json")
        try:
            payload = json.loads(payload_json) if payload_json else {}
        except (json.JSONDecodeError, TypeError):
            payload = {}
        setup_id = "unknown"
        signal = payload.get("signal") if isinstance(payload, dict) else None
        if isinstance(signal, dict):
            forecast = signal.get("forecast") or {}
            identity = forecast.get("setup_identity")
            if isinstance(identity, dict):
                sid = identity.get("setup_id")
                if isinstance(sid, str) and sid:
                    setup_id = sid

        planned_risk = _extract_planned_risk(payload)
        realized_r: float | None = None
        if planned_risk and planned_risk > 0:
            realized_r = net_pnl / planned_risk
            realized_r_all.append(realized_r)
            setup_distribution[setup_id].append(realized_r)

        trades.append(
            TradeReplay(
                decision_id=int(raw.get("decision_id") or 0),
                action=action,
                setup_id=setup_id,
                realized_r=realized_r,
                planned_risk_usd=planned_risk,
                net_pnl=net_pnl,
                exit_reason=exit_reason,
                max_favorable_r=None,  # not derivable from journal alone; future M1 backtest
            )
        )

    overall_stats = _stats(realized_r_all)

    # tp_hit_rate_at_R: among trades that exited profitably (net_pnl > 0),
    # what fraction had realized_R >= candidate R? This is a conservative
    # proxy for "TP would have triggered at this R". A full backtest with
    # intrabar M1 data would also count losing trades whose favorable
    # excursion crossed the candidate before reversing into SL — we lack
    # that data here, so the metric is a floor on real hit rate.
    candidate_curve: list[dict[str, Any]] = []
    winners_r = [r for r in realized_r_all if r is not None and r > 0]
    for r_mult in candidate_r_multiples:
        hits = sum(1 for r in winners_r if r >= r_mult)
        total = len(winners_r)
        candidate_curve.append(
            {
                "tp_r_multiple": r_mult,
                "winners_at_or_above_r": hits,
                "winners_total": total,
                "hit_rate": (hits / total) if total else None,
            }
        )

    per_setup: list[dict[str, Any]] = []
    for sid, values in sorted(setup_distribution.items(), key=lambda kv: -len(kv[1]))[:20]:
        s = _stats(values)
        per_setup.append({"setup_id": sid, **s})

    report = {
        "limit": limit,
        "trade_count": len(trades),
        "realized_r_overall": overall_stats,
        "exit_reason_breakdown": dict(exit_breakdown),
        "tp_hit_rate_curve": candidate_curve,
        "top_setups_by_sample": per_setup,
        "interpretation": _interpret(overall_stats, candidate_curve),
        "note": (
            "Realized-R only — does not simulate intrabar TP fills. A full "
            "walk-forward sweep needs M1 candles between entry and exit; this "
            "module is the read-only first pass."
        ),
    }

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "median": None,
            "mean": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
        }
    sorted_v = sorted(values)
    n = len(sorted_v)
    return {
        "count": n,
        "median": round(statistics.median(sorted_v), 3),
        "mean": round(statistics.mean(sorted_v), 3),
        "p25": round(sorted_v[max(0, n // 4)], 3),
        "p75": round(sorted_v[min(n - 1, (3 * n) // 4)], 3),
        "min": round(min(sorted_v), 3),
        "max": round(max(sorted_v), 3),
    }


def _interpret(overall: dict[str, Any], curve: list[dict[str, Any]]) -> str:
    median = overall.get("median")
    if median is None:
        return "insufficient data — no closed trades with reconstructible R"
    parts = [f"median realized R = {median}"]
    if median < 1.0:
        parts.append("SL bias: half the closed trades did not reach 1R favorable")
    target_hit = next(
        (row for row in curve if abs(row["tp_r_multiple"] - 1.8) < 0.01),
        None,
    )
    if target_hit and target_hit.get("hit_rate") is not None:
        hit_rate_18 = target_hit["hit_rate"]
        parts.append(f"only {hit_rate_18 * 100:.1f}% of winners reach 1.8R")
        if hit_rate_18 < 0.5:
            parts.append("lowering TP_R toward 1.2-1.4 likely raises WR (verify with M1 backtest)")
    return "; ".join(parts)
