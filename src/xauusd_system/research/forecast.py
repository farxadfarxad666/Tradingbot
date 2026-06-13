"""Forecast layer: probability timeseries + Monte Carlo fan chart.

Two complementary read-only views the dashboard / operator can use to
interpret what the current signal expects from the next 15m / 1h / 4h /
1d window:

  - ``forecast_direction_probabilities`` aggregates the current agent
    biases weighted by each agent's *historical* hit rate at that horizon
    (joined from the journal's decisions+outcomes tables). The output
    is one P(price-up) number per horizon, plus per-agent contributions
    so the dashboard can show which agent moved the probability where.

  - ``forecast_fan_chart`` runs a Monte Carlo of N future price paths
    using GBM seeded from realised M15 returns, and returns
    {5,25,50,75,95}th percentile bands at hourly checkpoints. This does
    not predict direction; it shows the *range* a reasonable next 24h
    could span — useful for max-likely-move sizing checks.

NEITHER of these changes live action. They are interpretability only.
The aggregator decides; this module shows what the world looks like
through the same agents' eyes.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

from xauusd_system.journal import TradeJournal
from xauusd_system.models import CompositeSignal, MarketSnapshot


DEFAULT_HORIZONS_MINUTES = (15, 60, 240, 1440)
DEFAULT_LOOKBACK_DAYS = 30
DEFAULT_MIN_SAMPLES = 30

# Process-level cache so a busy /dashboard refresh doesn't re-scan 400k
# outcomes every 30s. Keyed by (sorted horizons, lookback_days). TTL is
# 10 minutes — well below the timescale on which the hit-rate distribution
# of a 30-day window can meaningfully shift.
_HIT_RATE_CACHE: dict[tuple[tuple[int, ...], int], tuple[float, dict[tuple[str, int], dict[str, Any]]]] = {}
_HIT_RATE_TTL_SECONDS = 600.0


def load_hit_rates_from_artifact(
    artifacts_dir: str | Path = "artifacts",
    horizons_minutes: Iterable[int] = DEFAULT_HORIZONS_MINUTES,
) -> dict[tuple[str, int], dict[str, Any]] | None:
    """Read per-(agent, horizon) hit rates from CLI-generated artifact files.

    The agent_performance CLI writes one report per horizon as
    ``artifacts/agent_performance_{horizon}.json`` (plus a default 60min
    file at ``artifacts/agent_performance.json``). Loading those files is
    O(milliseconds) compared to the multi-tens-of-seconds journal scan
    the dashboard cannot afford on every refresh.

    Returns None if no artifact is found so the caller can fall back to
    the live computation.
    """
    base = Path(artifacts_dir)
    result: dict[tuple[str, int], dict[str, Any]] = {}
    found_any = False
    for horizon in horizons_minutes:
        candidates = [
            base / f"agent_performance_{int(horizon)}.json",
        ]
        if int(horizon) == 60:
            candidates.append(base / "agent_performance.json")
        report = None
        for candidate in candidates:
            if not candidate.exists():
                continue
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get("status") == "agent-performance-ready":
                report = payload
                break
        if report is None:
            continue
        found_any = True
        agents = report.get("agents") or {}
        for name, row in agents.items():
            samples = int(row.get("samples") or 0)
            hit_rate_pct = row.get("hit_rate_pct")
            if samples <= 0 or hit_rate_pct is None:
                continue
            result[(str(name), int(horizon))] = {
                "samples": samples,
                "hits": int(round(samples * float(hit_rate_pct) / 100.0)),
                "hit_rate": float(hit_rate_pct) / 100.0,
            }
    return result if found_any else None


def forecast_direction_probabilities(
    *,
    signal: CompositeSignal,
    journal: TradeJournal | None = None,
    horizons_minutes: Iterable[int] = DEFAULT_HORIZONS_MINUTES,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    artifacts_dir: str | Path = "artifacts",
    prefer_artifact: bool = True,
) -> dict[str, Any]:
    """Multi-horizon P(up) probability for the current composite signal.

    For each agent in ``signal.agent_decisions`` we look up the agent's
    historical hit rate at the horizon from the journal. Agents with a
    hit rate above 50 % are *informative*; below 50 % they are *inverted
    information* (a strong NEUTRAL or SELL signal from a 44%-agent like
    ai_technical is weak evidence the realised direction is up).

    We map each agent's bias × (hit_rate − 0.5) × confidence into a
    log-odds contribution, sum, and sigmoid to a probability. NEUTRAL
    biases and low-sample agents contribute zero. The output is a small
    JSON-shaped dict suitable for /forecast.
    """
    horizons = tuple(int(h) for h in horizons_minutes)
    hit_rates: dict[tuple[str, int], dict[str, Any]] | None = None
    source = "live_journal"
    if prefer_artifact:
        hit_rates = load_hit_rates_from_artifact(artifacts_dir, horizons)
        if hit_rates is not None:
            source = "artifact"
    if hit_rates is None:
        journal = journal or TradeJournal()
        hit_rates = _load_per_agent_hit_rates(
            journal, horizons=horizons, lookback_days=lookback_days
        )
    timeseries: list[dict[str, Any]] = []
    for horizon in horizons:
        log_odds = 0.0
        contributions: list[dict[str, Any]] = []
        total_weight = 0.0
        for decision in signal.agent_decisions:
            name = decision.agent
            bias_value = _bias_value(decision)
            if bias_value not in {"BUY", "SELL"}:
                continue
            stats = hit_rates.get((name, horizon))
            if stats is None or stats["samples"] < min_samples:
                contributions.append(
                    {
                        "agent": name,
                        "bias": bias_value,
                        "skipped": True,
                        "reason": "low_sample" if stats else "no_history",
                        "samples": stats["samples"] if stats else 0,
                    }
                )
                continue
            hit_rate = stats["hit_rate"]
            # informativeness: 0 at 50%, ±1 at 0/100%.
            edge = (hit_rate - 0.5) * 2.0
            direction = 1.0 if bias_value == "BUY" else -1.0
            confidence_weight = float(getattr(decision, "confidence", 0) or 0) / 100.0
            contribution = direction * edge * confidence_weight
            log_odds += contribution
            total_weight += abs(edge * confidence_weight)
            contributions.append(
                {
                    "agent": name,
                    "bias": bias_value,
                    "hit_rate_pct": round(hit_rate * 100, 2),
                    "samples": stats["samples"],
                    "edge": round(edge, 4),
                    "confidence": int(getattr(decision, "confidence", 0) or 0),
                    "log_odds_contribution": round(contribution, 4),
                }
            )
        prob_up = _logistic(log_odds)
        timeseries.append(
            {
                "horizon_minutes": horizon,
                "probability_up": round(prob_up, 4),
                "probability_down": round(1.0 - prob_up, 4),
                "log_odds": round(log_odds, 4),
                "total_evidence_weight": round(total_weight, 4),
                "contributions": contributions,
            }
        )
    return {
        "status": "forecast-direction-ready",
        "generated_at": _now_iso(),
        "lookback_days": lookback_days,
        "min_samples": min_samples,
        "horizons": list(horizons),
        "signal_action": signal.action.value,
        "signal_score": signal.score,
        "hit_rate_source": source,
        "forecast": timeseries,
    }


def forecast_fan_chart(
    *,
    snapshot: MarketSnapshot,
    hours: int = 24,
    n_paths: int = 1000,
    bars_per_hour: int = 4,
    percentiles: Iterable[float] = (5, 25, 50, 75, 95),
    seed: int | None = None,
) -> dict[str, Any]:
    """Monte Carlo fan chart from realised M15 returns.

    Builds a GBM path of N steps using the empirical mu/sigma of the last
    200 M15 returns. Each step is 15 minutes; ``bars_per_hour`` controls
    the snapshot frequency. ``hours`` × 60 / 15 must fit in memory. Output
    is hourly checkpoints with the requested percentiles plus the starting
    price for reference.

    This does NOT carry directional bias from the current signal — it
    measures the empirical *range* the next ``hours`` hours could span if
    realised vol stays steady. Combine with the probability forecast for
    a directional view.
    """
    candles_m15 = list(snapshot.candles_m15 or [])
    if len(candles_m15) < 50:
        return {
            "status": "forecast-fan-insufficient-data",
            "generated_at": _now_iso(),
            "reason": f"need >= 50 M15 candles, have {len(candles_m15)}",
            "current_price": float(snapshot.tick.mid),
        }
    closes = [float(c.close) for c in candles_m15[-200:]]
    returns = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
    mu = mean(returns)
    sigma = pstdev(returns) or 1e-6
    total_steps = int(hours * 60 // 15)
    if total_steps < 1:
        total_steps = 1
    rng = random.Random(seed)
    start_price = float(snapshot.tick.mid)
    paths: list[list[float]] = []
    for _ in range(int(n_paths)):
        price = start_price
        path = [price]
        for _ in range(total_steps):
            shock = rng.gauss(mu, sigma)
            price = price * (1.0 + shock)
            path.append(price)
        paths.append(path)
    # Hourly checkpoints (step indices 0, 4, 8, ..., total_steps).
    checkpoint_step = max(1, 60 // 15)
    checkpoint_indices = list(range(0, total_steps + 1, checkpoint_step))
    if checkpoint_indices[-1] != total_steps:
        checkpoint_indices.append(total_steps)
    percentiles_sorted = sorted(p for p in percentiles)
    bands: list[dict[str, Any]] = []
    for step in checkpoint_indices:
        values = sorted(path[step] for path in paths)
        row: dict[str, Any] = {"hour": round(step * 15 / 60, 2)}
        for p in percentiles_sorted:
            idx = max(0, min(len(values) - 1, int(round(p / 100.0 * (len(values) - 1)))))
            row[f"p{int(p)}"] = round(values[idx], 2)
        row["mean"] = round(sum(values) / len(values), 2)
        bands.append(row)
    return {
        "status": "forecast-fan-ready",
        "generated_at": _now_iso(),
        "current_price": start_price,
        "model": "gbm_from_m15_returns",
        "n_paths": int(n_paths),
        "horizon_hours": int(hours),
        "step_minutes": 15,
        "mu_per_15m": round(mu, 8),
        "sigma_per_15m": round(sigma, 8),
        "annualised_vol_pct": round(sigma * math.sqrt(4 * 24 * 365) * 100.0, 2),
        "percentiles": list(percentiles_sorted),
        "bands": bands,
    }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _load_per_agent_hit_rates(
    journal: TradeJournal,
    *,
    horizons: tuple[int, ...],
    lookback_days: int,
    use_cache: bool = True,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Compute per-(agent, horizon) hit rate by joining decisions/outcomes.

    Process-level TTL cache makes the second-and-subsequent dashboard hit
    cheap. The journal scan can read ~400k rows on a 30-day window and
    parse payload_json for each — that's tens of seconds wall-clock on a
    busy box. Operators who want to bypass the cache can pass
    ``use_cache=False``.
    """
    cache_key = (tuple(sorted(horizons)), lookback_days)
    now_ts = datetime.now(timezone.utc).timestamp()
    if use_cache:
        cached = _HIT_RATE_CACHE.get(cache_key)
        if cached is not None and now_ts - cached[0] < _HIT_RATE_TTL_SECONDS:
            return cached[1]

    cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()
    aggregates: dict[tuple[str, int], dict[str, int]] = defaultdict(
        lambda: {"samples": 0, "hits": 0}
    )
    with journal._connect() as conn:
        # We deliberately load one horizon at a time so the payload_json
        # parse cost is amortised across multiple horizons. For the live
        # /forecast endpoint this query runs once per request.
        for horizon in horizons:
            cursor = conn.execute(
                """
                SELECT d.payload_json, o.move_points
                FROM decisions d
                JOIN outcomes o ON o.decision_id = d.id
                WHERE o.horizon_minutes = ?
                  AND d.created_at >= ?
                  AND o.direction_correct IS NOT NULL
                """,
                (horizon, cutoff),
            )
            for row in cursor.fetchall():
                payload_text = row[0] if not isinstance(row, dict) else row.get("payload_json")
                move_points = float(
                    row[1] if not isinstance(row, dict) else row.get("move_points") or 0.0
                )
                realized = 1 if move_points > 0 else (-1 if move_points < 0 else 0)
                if realized == 0 or payload_text is None:
                    continue
                if isinstance(payload_text, str):
                    try:
                        payload = json.loads(payload_text)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        continue
                else:
                    payload = payload_text
                agents = (payload.get("signal") or {}).get("agent_decisions") or []
                for agent_entry in agents:
                    name = agent_entry.get("agent")
                    bias_value = _bias_value_from_payload(agent_entry.get("bias"))
                    if not name or bias_value not in {"BUY", "SELL"}:
                        continue
                    agent_direction = 1 if bias_value == "BUY" else -1
                    stats = aggregates[(name, horizon)]
                    stats["samples"] += 1
                    if agent_direction == realized:
                        stats["hits"] += 1
    result = {
        key: {
            "samples": stats["samples"],
            "hits": stats["hits"],
            "hit_rate": (stats["hits"] / stats["samples"]) if stats["samples"] else 0.5,
        }
        for key, stats in aggregates.items()
    }
    if use_cache:
        _HIT_RATE_CACHE[cache_key] = (now_ts, result)
    return result


def _bias_value(decision: Any) -> str:
    bias = getattr(decision, "bias", None)
    if bias is None:
        return "NEUTRAL"
    value = getattr(bias, "value", None)
    if value is not None:
        return str(value).upper()
    return str(bias).upper().split(".")[-1]


def _bias_value_from_payload(raw: Any) -> str:
    if isinstance(raw, dict) and "value" in raw:
        return str(raw["value"]).upper()
    text = str(raw or "").upper()
    if "BIAS." in text:
        return text.split(".")[-1]
    return text


def _logistic(x: float) -> float:
    if x > 50:
        return 1.0
    if x < -50:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def serialise(payload: Any) -> Any:
    """Stable JSON-encoder helper for tests."""
    if is_dataclass(payload):
        return asdict(payload)
    return payload
