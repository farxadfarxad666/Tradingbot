from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.models import Candle
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.features import build_feature_cache
from xauusd_system.research.historical_replay import _candidate_rows
from xauusd_system.research.meta_filter import _filter_candles, _metrics, _uplift


def build_state_overlay_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    candles: list[Candle] | None = None,
    output_path: str | Path | None = "artifacts/state_overlay_report.json",
    day: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    warmup_bars: int = 220,
    stride_bars: int = 4,
    horizon_bars: int = 16,
    tp_points: float = 100.0,
    sl_points: float = 100.0,
    take_threshold: float = 0.60,
    min_state_sample: int = 120,
    target_winrate_pct: float = 60.0,
    point: float = 0.01,
) -> dict[str, Any]:
    """Report-only regime overlay for trend/mean-reversion/stand-down states.

    This is not a live gate. It classifies each candle with an ADX + ATR ratio
    regime rule, attaches the state to historical replay candidates, and reports
    whether any state deserves deeper validation.
    """

    price_rows = candles if candles is not None else load_price_csv(prices_path)
    price_rows = _filter_candles(price_rows, day=day, from_date=from_date, to_date=to_date)
    states = _state_series(price_rows)
    rows = _candidate_rows(
        price_rows,
        warmup_bars=warmup_bars,
        stride_bars=stride_bars,
        horizon_bars=horizon_bars,
        tp_points=tp_points,
        sl_points=sl_points,
        take_threshold=take_threshold,
        point=point,
    )
    enriched = [_with_state(row, states) for row in rows]
    baseline = _metrics(enriched)
    by_state = _by_state(enriched, baseline)
    verdict, rationale = _verdict(by_state, min_sample=min_state_sample, target_winrate_pct=target_winrate_pct)
    report = {
        "status": "state-overlay-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": {"day": day, "from_date": from_date, "to_date": to_date},
        "method": {
            "mode": "rule_based_state_overlay_report_only",
            "state_rules": {
                "TREND": "ADX14 > 25 and ATR10/ATR50 in [0.75, 1.25]",
                "MEAN_REVERT": "ADX14 <= 25 and ATR10/ATR50 < 1.25",
                "STAND_DOWN": "ADX14 <= 25 and ATR10/ATR50 >= 1.25, or ATR shock",
                "UNKNOWN": "insufficient warmup data",
            },
            "hmm": _hmm_availability(),
            "warmup_bars": warmup_bars,
            "stride_bars": stride_bars,
            "horizon_bars": horizon_bars,
            "tp_points": tp_points,
            "sl_points": sl_points,
            "take_threshold": take_threshold,
            "target_winrate_pct": target_winrate_pct,
            "min_state_sample": min_state_sample,
            "live_integration": "disabled",
        },
        "data_coverage": {
            "candles": len(price_rows),
            "price_start": price_rows[0].time.isoformat() if price_rows else None,
            "price_end": price_rows[-1].time.isoformat() if price_rows else None,
            "candidate_votes": len(enriched),
        },
        "promotion_verdict": verdict,
        "promotion_rationale": rationale,
        "baseline": baseline,
        "state_counts": dict(Counter(state["state"] for state in states)),
        "transition_matrix": _transition_matrix(states),
        "by_state": by_state,
        "examples": enriched[:50],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _state_series(candles: list[Candle]) -> list[dict[str, object]]:
    if not candles:
        return []
    cache = build_feature_cache(candles)
    atr10 = _rolling_atr(candles, 10)
    atr50 = _rolling_atr(candles, 50)
    output: list[dict[str, object]] = []
    for index, candle in enumerate(candles):
        ratio = atr10[index] / atr50[index] if atr50[index] > 0 else None
        adx = cache.adx14[index]
        if ratio is None or index < 60:
            state = "UNKNOWN"
        elif adx > 25.0 and 0.75 <= ratio <= 1.25:
            state = "TREND"
        elif adx <= 25.0 and ratio < 1.25:
            state = "MEAN_REVERT"
        else:
            state = "STAND_DOWN"
        output.append(
            {
                "index": index,
                "time": candle.time.isoformat(),
                "state": state,
                "adx14": round(adx, 4),
                "atr10": round(atr10[index], 6),
                "atr50": round(atr50[index], 6),
                "atr10_atr50_ratio": round(ratio, 6) if ratio is not None else None,
            }
        )
    return output


def _with_state(row: dict[str, Any], states: list[dict[str, object]]) -> dict[str, Any]:
    index = int(row.get("candle_index") or 0)
    state = states[index] if 0 <= index < len(states) else {"state": "UNKNOWN"}
    return {
        **row,
        "state": state.get("state"),
        "state_features": {
            "adx14": state.get("adx14"),
            "atr10_atr50_ratio": state.get("atr10_atr50_ratio"),
        },
    }


def _by_state(rows: list[dict[str, Any]], baseline: dict[str, object]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("state") or "UNKNOWN")].append(row)
    output: list[dict[str, object]] = []
    for state, items in sorted(groups.items()):
        filtered = _metrics([row for row in items if row["meta"]["decision"] == "TAKE"])
        state_baseline = _metrics(items)
        output.append(
            {
                "state": state,
                "baseline": state_baseline,
                "filtered": filtered,
                "uplift_vs_state_baseline": _uplift(filtered, state_baseline),
                "uplift_vs_global_baseline": _uplift(filtered, baseline),
            }
        )
    return output


def _transition_matrix(states: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    previous: str | None = None
    for item in states:
        current = str(item.get("state") or "UNKNOWN")
        if previous is not None:
            counts[previous][current] += 1
        previous = current
    matrix: dict[str, dict[str, float]] = {}
    for state, row in counts.items():
        total = sum(row.values())
        matrix[state] = {target: round(count / total, 4) for target, count in sorted(row.items())} if total else {}
    return matrix


def _verdict(
    by_state: list[dict[str, object]],
    *,
    min_sample: int,
    target_winrate_pct: float,
) -> tuple[str, str]:
    candidates: list[str] = []
    for row in by_state:
        filtered = row.get("filtered") if isinstance(row.get("filtered"), dict) else {}
        sample = int(filtered.get("matured_count") or 0)
        winrate = filtered.get("winrate_ex_ambiguous_pct")
        avg_points = filtered.get("avg_points_pessimistic")
        if sample >= min_sample and winrate is not None and float(winrate) >= target_winrate_pct and avg_points is not None and float(avg_points) > 0:
            candidates.append(str(row.get("state")))
    if not candidates:
        return "reject", "no state passed sample, winrate, and positive expectancy gates"
    return "shadow", "states passed report-only gate: " + ", ".join(candidates)


def _hmm_availability() -> dict[str, object]:
    try:
        import hmmlearn  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return {"available": False, "reason": "hmmlearn not installed; using deterministic ADX/ATR state rules"}
    return {"available": True, "note": "hmmlearn installed, but this report uses deterministic rules until walk-forward HMM spec is added"}


def _rolling_atr(candles: list[Candle], period: int) -> list[float]:
    values = [0.0] * len(candles)
    true_ranges = [0.0] * len(candles)
    for index in range(1, len(candles)):
        previous = candles[index - 1]
        current = candles[index]
        true_ranges[index] = max(
            current.high - current.low,
            abs(current.high - previous.close),
            abs(current.low - previous.close),
        )
    rolling_sum = 0.0
    for index, value in enumerate(true_ranges):
        rolling_sum += value
        if index > period:
            rolling_sum -= true_ranges[index - period]
        window = min(index, period)
        values[index] = rolling_sum / window if window else 0.0
    return values
