from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.models import Candle
from xauusd_system.research.dataset import load_price_csv
from xauusd_system.research.features import build_feature_cache, _rolling_atr
from xauusd_system.research.meta_filter import _filter_candles, _outcome_points, _session
from xauusd_system.research.triple_barrier_replay import label_triple_barrier


def build_mean_reversion_replay_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    candles: list[Candle] | None = None,
    output_path: str | Path | None = "artifacts/mean_reversion_replay.json",
    day: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    warmup_bars: int = 220,
    stride_bars: int = 1,
    cooldown_bars: int = 4,
    horizon_bars: int = 16,
    tp_points: float = 80.0,
    sl_points: float = 80.0,
    z_window: int = 60,
    entry_z: float = 2.0,
    vwap_sigma: float = 1.5,
    max_adx: float = 25.0,
    atr_ratio_min: float = 0.75,
    atr_ratio_max: float = 1.25,
    min_session_bars: int = 8,
    min_promotion_sample: int = 120,
    target_winrate_pct: float = 60.0,
    point: float = 0.01,
) -> dict[str, Any]:
    """Replay session-VWAP/z-score mean-reversion candidates on candles.

    Report-only. This is the validation harness for a future mean-reversion
    agent and must not be used as a live gate before walk-forward proof.
    """

    price_rows = candles if candles is not None else load_price_csv(prices_path)
    price_rows = _filter_candles(price_rows, day=day, from_date=from_date, to_date=to_date)
    rows = _candidate_rows(
        price_rows,
        warmup_bars=warmup_bars,
        stride_bars=stride_bars,
        cooldown_bars=cooldown_bars,
        horizon_bars=horizon_bars,
        tp_points=tp_points,
        sl_points=sl_points,
        z_window=z_window,
        entry_z=entry_z,
        vwap_sigma=vwap_sigma,
        max_adx=max_adx,
        atr_ratio_min=atr_ratio_min,
        atr_ratio_max=atr_ratio_max,
        min_session_bars=min_session_bars,
        point=point,
    )
    baseline = _metrics(rows)
    verdict, rationale = _promotion_verdict(
        baseline,
        min_sample=min_promotion_sample,
        target_winrate_pct=target_winrate_pct,
    )
    report = {
        "status": "mean-reversion-replay-ready",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": {"day": day, "from_date": from_date, "to_date": to_date},
        "method": {
            "mode": "session_vwap_zscore_replay_report_only",
            "candidate_source": "closed_candle_mean_reversion_proxy",
            "warmup_bars": warmup_bars,
            "stride_bars": stride_bars,
            "cooldown_bars": cooldown_bars,
            "horizon_bars": horizon_bars,
            "tp_points": tp_points,
            "sl_points": sl_points,
            "z_window": z_window,
            "entry_z": entry_z,
            "vwap_sigma": vwap_sigma,
            "max_adx": max_adx,
            "atr_ratio_band": [atr_ratio_min, atr_ratio_max],
            "min_session_bars": min_session_bars,
            "target_winrate_pct": target_winrate_pct,
            "min_promotion_sample": min_promotion_sample,
            "live_integration": "disabled",
        },
        "data_coverage": {
            "candles": len(price_rows),
            "price_start": price_rows[0].time.isoformat() if price_rows else None,
            "price_end": price_rows[-1].time.isoformat() if price_rows else None,
            "candidate_votes": len(rows),
        },
        "promotion_verdict": verdict,
        "promotion_rationale": rationale,
        "baseline": baseline,
        "by_action": _by_key(rows, "action"),
        "by_session": _by_key(rows, "session"),
        "by_setup": _by_key(rows, "setup"),
        "parameter_sweep": _parameter_sweep(
            price_rows,
            warmup_bars=warmup_bars,
            stride_bars=max(stride_bars, 4),
            cooldown_bars=cooldown_bars,
            horizon_bars=horizon_bars,
            tp_points=tp_points,
            sl_points=sl_points,
            z_window=z_window,
            max_adx=max_adx,
            atr_ratio_min=atr_ratio_min,
            atr_ratio_max=atr_ratio_max,
            min_session_bars=min_session_bars,
            point=point,
        ),
        "examples": rows[:50],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _candidate_rows(
    candles: list[Candle],
    *,
    warmup_bars: int,
    stride_bars: int,
    cooldown_bars: int,
    horizon_bars: int,
    tp_points: float,
    sl_points: float,
    z_window: int,
    entry_z: float,
    vwap_sigma: float,
    max_adx: float,
    atr_ratio_min: float,
    atr_ratio_max: float,
    min_session_bars: int,
    point: float,
) -> list[dict[str, Any]]:
    if len(candles) <= warmup_bars + horizon_bars:
        return []
    cache = build_feature_cache(candles)
    atr10 = _rolling_atr(candles, 10)
    atr50 = _rolling_atr(candles, 50)
    zscores = _rolling_zscore([candle.close for candle in candles], z_window)
    session_stats = _session_vwap_stats(candles)
    rows: list[dict[str, Any]] = []
    next_allowed_index = warmup_bars
    step = max(1, stride_bars)
    for index in range(warmup_bars, len(candles) - horizon_bars, step):
        if index < next_allowed_index:
            continue
        atr_ratio = atr10[index] / atr50[index] if atr50[index] else 0.0
        adx14 = cache.adx14[index]
        if adx14 > max_adx:
            continue
        if atr_ratio < atr_ratio_min or atr_ratio > atr_ratio_max:
            continue
        stats = session_stats[index]
        if stats["bars"] < min_session_bars or stats["std"] <= 0:
            continue
        candle = candles[index]
        zscore = zscores[index]
        upper = stats["vwap"] + vwap_sigma * stats["std"]
        lower = stats["vwap"] - vwap_sigma * stats["std"]
        action: str | None = None
        setup = "vwap_zscore"
        if zscore <= -entry_z and candle.close <= lower:
            action = "BUY"
        elif zscore >= entry_z and candle.close >= upper:
            action = "SELL"
        if action is None:
            continue
        stop_loss, take_profit = _barriers(action=action, entry_price=candle.close, tp_points=tp_points, sl_points=sl_points, point=point)
        label = label_triple_barrier(
            candles,
            entry_time=candle.time,
            action=action,
            entry_price=candle.close,
            stop_loss=stop_loss,
            take_profit=take_profit,
            horizon_bars=horizon_bars,
            point=point,
        )
        rows.append(
            {
                "time": candle.time.isoformat(),
                "index": index,
                "action": action,
                "session": _session(candle.time),
                "setup": setup,
                "entry_price": round(candle.close, 5),
                "zscore": round(zscore, 4),
                "session_vwap": round(stats["vwap"], 5),
                "session_std": round(stats["std"], 5),
                "distance_to_vwap_points": round((candle.close - stats["vwap"]) / point, 2),
                "adx14": round(adx14, 4),
                "atr_ratio_10_50": round(atr_ratio, 4),
                "label": label.to_dict(),
                "outcome": label.outcome,
                "outcome_points": _outcome_points(
                    label,
                    action=action,
                    entry_price=candle.close,
                    point=point,
                    sl_points=sl_points,
                ),
            }
        )
        next_allowed_index = index + max(0, cooldown_bars)
    return rows


def _parameter_sweep(candles: list[Candle], **kwargs: Any) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for entry_z in (1.5, 2.0, 2.5):
        for vwap_sigma in (1.0, 1.5, 2.0):
            rows = _candidate_rows(candles, entry_z=entry_z, vwap_sigma=vwap_sigma, **kwargs)
            output.append(
                {
                    "entry_z": entry_z,
                    "vwap_sigma": vwap_sigma,
                    "metrics": _metrics(rows),
                }
            )
    output.sort(
        key=lambda row: (
            float(row["metrics"].get("avg_points_pessimistic") or -9999.0),
            float(row["metrics"].get("winrate_ex_ambiguous_pct") or 0.0),
            int(row["metrics"].get("matured_count") or 0),
        ),
        reverse=True,
    )
    return output


def _session_vwap_stats(candles: list[Candle]) -> list[dict[str, float]]:
    output: list[dict[str, float]] = []
    current_key: tuple[str, str] | None = None
    total_weight = 0.0
    total_price = 0.0
    total_price_sq = 0.0
    bars = 0
    for candle in candles:
        key = (candle.time.astimezone(timezone.utc).date().isoformat(), _session(candle.time))
        if key != current_key:
            current_key = key
            total_weight = total_price = total_price_sq = 0.0
            bars = 0
        typical = (candle.high + candle.low + candle.close) / 3.0
        weight = float(candle.tick_volume or 1)
        total_weight += weight
        total_price += typical * weight
        total_price_sq += typical * typical * weight
        bars += 1
        vwap = total_price / total_weight if total_weight else typical
        variance = max(0.0, (total_price_sq / total_weight) - (vwap * vwap)) if total_weight else 0.0
        output.append({"vwap": vwap, "std": math.sqrt(variance), "bars": float(bars)})
    return output


def _rolling_zscore(values: list[float], window: int) -> list[float]:
    output = [0.0] * len(values)
    rolling_sum = 0.0
    rolling_sq = 0.0
    for index, value in enumerate(values):
        rolling_sum += value
        rolling_sq += value * value
        if index >= window:
            old = values[index - window]
            rolling_sum -= old
            rolling_sq -= old * old
        count = min(index + 1, window)
        if count < max(2, window // 2):
            continue
        mean = rolling_sum / count
        variance = max(0.0, (rolling_sq / count) - (mean * mean))
        std = math.sqrt(variance)
        output[index] = (value - mean) / std if std else 0.0
    return output


def _barriers(*, action: str, entry_price: float, tp_points: float, sl_points: float, point: float) -> tuple[float, float]:
    if action == "BUY":
        return entry_price - sl_points * point, entry_price + tp_points * point
    return entry_price + sl_points * point, entry_price - tp_points * point


def _metrics(rows: list[dict[str, Any]]) -> dict[str, object]:
    matured = [row for row in rows if row["outcome"] != "not_matured"]
    wins = [row for row in matured if row["outcome"] == "win"]
    losses = [row for row in matured if row["outcome"] == "loss"]
    timeouts = [row for row in matured if row["outcome"] == "timeout"]
    ambiguous = [row for row in matured if row["outcome"] == "ambiguous"]
    not_matured = [row for row in rows if row["outcome"] == "not_matured"]
    winrate_base = len(wins) + len(losses)
    points = [float(row.get("outcome_points") or 0.0) for row in matured]
    gross_profit = sum(value for value in points if value > 0)
    gross_loss = abs(sum(value for value in points if value < 0))
    return {
        "sample_count": len(rows),
        "matured_count": len(matured),
        "wins": len(wins),
        "losses": len(losses),
        "timeouts": len(timeouts),
        "ambiguous": len(ambiguous),
        "not_matured": len(not_matured),
        "winrate_ex_ambiguous_pct": round(len(wins) / winrate_base * 100.0, 2) if winrate_base else None,
        "strict_winrate_pct": round(len(wins) / len(matured) * 100.0, 2) if matured else None,
        "avg_points_pessimistic": round(sum(points) / len(points), 2) if points else None,
        "profit_factor_proxy": round(gross_profit / gross_loss, 3) if gross_loss else None,
    }


def _promotion_verdict(metrics: dict[str, object], *, min_sample: int, target_winrate_pct: float) -> tuple[str, str]:
    sample = int(metrics.get("matured_count") or 0)
    winrate = metrics.get("winrate_ex_ambiguous_pct")
    avg_points = metrics.get("avg_points_pessimistic")
    if sample < min_sample:
        return "reject", f"matured sample too small: {sample} < {min_sample}"
    if winrate is None or float(winrate) < target_winrate_pct:
        return "reject", f"winrate below target: {winrate} < {target_winrate_pct}"
    if avg_points is None or float(avg_points) <= 0.0:
        return "reject", f"expectancy not positive: {avg_points}"
    return "shadow", "mean-reversion candidate passed report-only gate; needs walk-forward/shadow"


def _by_key(rows: list[dict[str, Any]], key: str) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key) or "unknown")].append(row)
    return [
        {"key": value, "metrics": _metrics(items)}
        for value, items in sorted(groups.items())
    ]
