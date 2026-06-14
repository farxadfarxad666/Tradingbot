from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.core.setup_identity import build_setup_identity, cluster_for
from xauusd_system.config import AgentWeights
from xauusd_system.models import AgentDecision, Bias, CompositeSignal, RiskLevel, TradeAction, TradingHorizon


SIGNAL_CONTRACT_VERSION = "signal-contract.v1"
CALIBRATION_MAPPING_PATH = Path("artifacts/calibration_mapping.json")

# --- Dynamic agent weighting (Claude audit 0.1) -----------------------------
# The aggregator multiplies each agent's static weight by a factor derived
# from that agent's historical hit rate at the trade horizon. The multiplier
# is clamp((hit_rate - 0.5) * SLOPE, 0.0, CAP):
#   50.0%   -> 0.00  (a coin flip should not move the composite score)
#   52.5%   -> 1.00  (neutral: agent keeps its full static weight)
#   >=53.75%-> 1.50  (capped upside for a proven agent)
# Agents below 50% are zeroed on purpose — an agent that is directionally
# wrong more than half the time is anti-signal and must not pull the vote.
# Source data is the CLI-generated artifacts/agent_performance_{h}.json.
DEFAULT_ARTIFACTS_DIR = Path("artifacts")
HIT_RATE_WEIGHT_SLOPE = 40.0
DYNAMIC_WEIGHT_MULTIPLIER_CAP = 1.5
DEFAULT_DYNAMIC_WEIGHT_MIN_SAMPLES = 500
# Consensus scoring: a CONFIRMED consensus maps to a directional score with
# magnitude >= this floor (operator request: >= +70 for BUY, <= -70 for SELL),
# scaling up to 100 at unanimous agreement.
CONSENSUS_SCORE_FLOOR = 70.0
_DYNAMIC_WEIGHT_TTL_SECONDS = 600.0
_HORIZON_TO_PERF_MINUTES = {
    TradingHorizon.SHORT: 60,
    TradingHorizon.DAY: 240,
    TradingHorizon.LONG: 1440,
}
# Process-level cache keyed by (artifacts_dir, horizon_minutes) ->
# (loaded_ts, source_mtime, {agent: {"hit_rate": float, "samples": int}}).
# Refreshes when the artifact mtime changes or the TTL lapses, so a
# long-running trader process picks up a freshly regenerated artifact
# without paying the JSON parse on every 180s evaluation.
_DYNAMIC_WEIGHT_CACHE: dict[tuple[str, int], tuple[float, float, dict[str, dict[str, float]]]] = {}


def _hit_rate_weight_multiplier(hit_rate: float) -> float:
    """Map a 0..1 hit rate to a static-weight multiplier in [0, CAP]."""
    raw = (hit_rate - 0.5) * HIT_RATE_WEIGHT_SLOPE
    return max(0.0, min(raw, DYNAMIC_WEIGHT_MULTIPLIER_CAP))


def _load_agent_hit_rates(artifacts_dir: Path, horizon_minutes: int) -> dict[str, dict[str, float]]:
    """Read ``{agent: {"hit_rate": 0..1, "samples": int}}`` from the
    per-horizon agent-performance artifact.

    Looks for ``agent_performance_{h}.json`` first, falling back to the
    default ``agent_performance.json`` for the 60-minute horizon. Returns an
    empty dict if no artifact is present or it is malformed — the caller then
    leaves every weight at its static value. Cached per-process with a TTL +
    mtime guard so the hot path stays O(milliseconds).
    """
    candidates = [artifacts_dir / f"agent_performance_{int(horizon_minutes)}.json"]
    if int(horizon_minutes) == 60:
        candidates.append(artifacts_dir / "agent_performance.json")
    path = next((c for c in candidates if c.exists()), None)
    if path is None:
        return {}
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    key = (str(artifacts_dir), int(horizon_minutes))
    now_ts = datetime.now(timezone.utc).timestamp()
    cached = _DYNAMIC_WEIGHT_CACHE.get(key)
    if cached is not None and cached[1] == mtime and now_ts - cached[0] < _DYNAMIC_WEIGHT_TTL_SECONDS:
        return cached[2]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict) or payload.get("status") != "agent-performance-ready":
        return {}
    agents = payload.get("agents") or {}
    result: dict[str, dict[str, float]] = {}
    for name, row in agents.items():
        if not isinstance(row, dict):
            continue
        samples = row.get("samples")
        hit_rate_pct = row.get("hit_rate_pct")
        if samples is None or hit_rate_pct is None:
            continue
        try:
            result[str(name)] = {
                "hit_rate": float(hit_rate_pct) / 100.0,
                "samples": int(samples),
            }
        except (TypeError, ValueError):
            continue
    _DYNAMIC_WEIGHT_CACHE[key] = (now_ts, mtime, result)
    return result


def _load_calibration_mapping(path: Path = CALIBRATION_MAPPING_PATH) -> list[tuple[float, float]] | None:
    """Load isotonic mapping points from ``artifacts/calibration_mapping.json``.

    Returns a list of (raw_probability, calibrated_probability) tuples sorted
    by raw probability, or None if the artifact is absent / malformed / the
    sample size flag below an explicit safety threshold. The aggregator
    consumes this purely as an observability layer — calibrated_confidence
    appears in math_breakdown alongside final_confidence, but the engine
    still uses raw confidence for its threshold / action decision until a
    walk-forward validation justifies switching the source of truth.
    """
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("status") != "calibration-mapping-ready":
        return None
    raw_points = payload.get("mapping_points")
    if not isinstance(raw_points, list):
        return None
    points: list[tuple[float, float]] = []
    for entry in raw_points:
        if not isinstance(entry, dict):
            continue
        raw = entry.get("raw_probability")
        cal = entry.get("calibrated_probability")
        if raw is None or cal is None:
            continue
        try:
            points.append((float(raw), float(cal)))
        except (TypeError, ValueError):
            continue
    if len(points) < 2:
        return None
    points.sort(key=lambda x: x[0])
    return points


def _apply_calibration(raw_pct: float, points: list[tuple[float, float]]) -> float:
    """Linear interpolation between mapping points.

    raw_pct is on the 0-100 confidence scale used by the rest of the
    aggregator; the points are 0-1 probabilities, so we convert both ways.
    """
    raw_prob = max(0.0, min(1.0, raw_pct / 100.0))
    # Clip below / above the mapping domain.
    if raw_prob <= points[0][0]:
        return round(points[0][1] * 100.0, 2)
    if raw_prob >= points[-1][0]:
        return round(points[-1][1] * 100.0, 2)
    # Find the bracketing pair.
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= raw_prob <= x1:
            if x1 == x0:
                return round(y0 * 100.0, 2)
            frac = (raw_prob - x0) / (x1 - x0)
            calibrated_prob = y0 + frac * (y1 - y0)
            return round(calibrated_prob * 100.0, 2)
    return round(raw_pct, 2)


class SignalAggregator:
    def __init__(
        self,
        weights: AgentWeights,
        calibration_path: Path | str | None = None,
        *,
        dynamic_weighting: bool = False,
        dynamic_weight_min_samples: int = DEFAULT_DYNAMIC_WEIGHT_MIN_SAMPLES,
        artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
        use_calibrated_confidence: bool = False,
        consensus_mode: bool = False,
        consensus_min_agents: int = 5,
        consensus_min_fraction: float = 0.6,
    ) -> None:
        # Calibration is OBSERVABILITY-ONLY in this commit. The aggregator
        # records both raw and calibrated confidence in math_breakdown but
        # still uses raw confidence to decide action / threshold. Live use
        # requires walk-forward validation that the calibration generalises.
        path = Path(calibration_path) if calibration_path is not None else CALIBRATION_MAPPING_PATH
        self._calibration_points = _load_calibration_mapping(path)
        # Dynamic agent weighting (audit 0.1). Unlike calibration this DOES
        # change live behaviour: it scales each agent's static weight by the
        # agent's historical hit rate, so a sub-50% agent stops pulling the
        # composite score. The constructor default is OFF so unit tests and
        # any direct caller never silently pick up whatever agent_performance
        # artifact happens to be on disk; production opts in through the
        # engine via RiskConfig.dynamic_agent_weighting_enabled (default True).
        self._dynamic_weighting = bool(dynamic_weighting)
        self._dynamic_weight_min_samples = int(dynamic_weight_min_samples)
        self._artifacts_dir = Path(artifacts_dir)
        # Calibration was observability-only; when this flag is on AND a
        # mapping artifact is present, the aggregator uses the calibrated
        # confidence for the threshold/action decision (audit 3.3). Default
        # off — flip only after walk-forward confirms the mapping generalises.
        self._use_calibrated_confidence = bool(use_calibrated_confidence)
        # Consensus mode (operator request): democratic all-agent vote instead
        # of the technical-led forecast. See _consensus_forecast.
        self._consensus_mode = bool(consensus_mode)
        self._consensus_min_agents = int(consensus_min_agents)
        self._consensus_min_fraction = float(consensus_min_fraction)
        self._weights = {
            "technical": weights.technical,
            "trend_context": getattr(weights, "trend_context", 0.0),
            "candlestick": getattr(weights, "candlestick", 0.0),
            "gold_regime": weights.gold_regime,
            "model_ranked_indicator": weights.model_ranked_indicator,
            "structure_fibonacci": weights.structure_fibonacci,
            "rectangle_breakout": weights.rectangle_breakout,
            "fundamental": weights.fundamental,
            "political": weights.political,
            "ai_technical": weights.ai_technical,
            "ai_fundamental": weights.ai_fundamental,
            "ai_macro_political": weights.ai_macro_political,
            "correlation_veto": getattr(weights, "correlation_veto", 0.0),
            "volatility_regime": getattr(weights, "volatility_regime", 0.0),
            "mean_reversion": getattr(weights, "mean_reversion", 0.0),
        }

    def combine(
        self,
        symbol: str,
        decisions: list[AgentDecision],
        now: datetime,
        horizon: TradingHorizon | None = None,
    ) -> CompositeSignal:
        score = 0.0
        reasons: list[str] = []
        risk = RiskLevel.LOW
        valid_decisions: list[AgentDecision] = []

        horizon_for_weights = horizon or TradingHorizon.LONG
        perf_minutes = _HORIZON_TO_PERF_MINUTES.get(horizon_for_weights, 1440)
        hit_rates: dict[str, dict[str, float]] = {}
        if self._dynamic_weighting:
            hit_rates = _load_agent_hit_rates(self._artifacts_dir, perf_minutes)
        weight_audit: dict[str, dict[str, Any]] = {}
        # Per-agent hit-rate multiplier in [0, CAP], default 1.0. Reused for
        # both the weighted vote below and the peer agreement/conflict bonuses
        # in `_forecast` — so a coin-flip peer neither pulls the vote nor adds
        # spurious agreement/conflict to the technical-led SHORT/LONG forecast.
        multipliers: dict[str, float] = {}

        for decision in decisions:
            if decision.valid_until < now:
                reasons.append(f"{decision.agent}: expired")
                continue
            valid_decisions.append(decision)

            base_weight = self._weights.get(decision.agent, 0.0)
            provider_weight = self._effective_weight(decision, base_weight)
            multiplier = 1.0
            if self._dynamic_weighting:
                stats = hit_rates.get(decision.agent)
                if stats is not None and stats["samples"] >= self._dynamic_weight_min_samples:
                    multiplier = _hit_rate_weight_multiplier(stats["hit_rate"])
                    weight_audit[decision.agent] = {
                        "hit_rate_pct": round(stats["hit_rate"] * 100.0, 2),
                        "samples": int(stats["samples"]),
                        "multiplier": round(multiplier, 4),
                        "static_weight": round(provider_weight, 4),
                        "effective_weight": round(provider_weight * multiplier, 4),
                    }
            multipliers[decision.agent] = multiplier
            effective_weight = provider_weight * multiplier
            direction = self._direction(decision.bias)
            score += direction * effective_weight * (decision.confidence / 100.0)
            reasons.append(f"{decision.agent}: {decision.bias.value} {decision.confidence}% - {decision.reason}")
            risk = self._max_risk(risk, decision.risk_level)

        dynamic_breakdown = {
            "enabled": self._dynamic_weighting,
            "min_samples": self._dynamic_weight_min_samples,
            "horizon_minutes": perf_minutes if self._dynamic_weighting else None,
            "hit_rate_source": "artifact" if hit_rates else "unavailable",
            "agents": weight_audit,
        }
        if self._consensus_mode:
            forecast = self._consensus_forecast(valid_decisions, horizon)
        else:
            forecast = self._forecast(
                valid_decisions, round(score, 2), horizon, dynamic_breakdown, multipliers
            )
        action = TradeAction(str(forecast["action"]))
        forecast_score = float(forecast["score"])
        forecast["setup_identity"] = build_setup_identity(
            symbol=symbol,
            action=action,
            score=forecast_score,
            forecast=forecast,
            decisions=valid_decisions,
            observed_at=now,
        )
        return CompositeSignal(
            symbol=symbol,
            action=action,
            score=round(forecast_score, 2),
            confidence=int(min(abs(forecast_score), 100)),
            risk_level=risk,
            reasons=reasons,
            agent_decisions=decisions,
            forecast=forecast,
        )

    @staticmethod
    def _effective_weight(decision: AgentDecision, base_weight: float) -> float:
        """AI agents contribute to score ONLY when provider is the real LLM ('openai').

        mock / error / disabled / missing → weight = 0 (kept in journal as advisory).
        See bridge.md 14:50 — AI silent fallback may give fake confidence; tag-gating prevents that.
        """
        if not decision.agent.startswith("ai_"):
            return base_weight
        provider = (decision.metadata or {}).get("provider")
        if provider == "openai":
            return base_weight
        return 0.0

    @staticmethod
    def _direction(bias: Bias) -> int:
        if bias == Bias.BUY:
            return 1
        if bias == Bias.SELL:
            return -1
        return 0

    @staticmethod
    def _max_risk(left: RiskLevel, right: RiskLevel) -> RiskLevel:
        order = {
            RiskLevel.LOW: 0,
            RiskLevel.MEDIUM: 1,
            RiskLevel.HIGH: 2,
            RiskLevel.EXTREME: 3,
        }
        return left if order[left] >= order[right] else right

    def _forecast(
        self,
        decisions: list[AgentDecision],
        weighted_score: float,
        horizon: TradingHorizon | None,
        dynamic_breakdown: dict[str, Any] | None = None,
        multipliers: dict[str, float] | None = None,
    ) -> dict[str, object]:
        multipliers = multipliers or {}
        horizon = horizon or TradingHorizon.LONG
        technical = _find(decisions, "technical")
        gold_regime = _find(decisions, "gold_regime")
        model_ranked_indicator = _find(decisions, "model_ranked_indicator")
        structure_fibonacci = _find(decisions, "structure_fibonacci")
        rectangle_breakout = _find(decisions, "rectangle_breakout")
        fundamental = _find(decisions, "fundamental")
        correlation_veto = _find(decisions, "correlation_veto")
        political = _find(decisions, "political")
        threshold = {
            TradingHorizon.SHORT: 70.0,
            TradingHorizon.DAY: 60.0,
            TradingHorizon.LONG: 75.0,
        }[horizon]
        basis = "weighted-agent-vote"
        forecast_direction = 1 if weighted_score > 0 else -1 if weighted_score < 0 else 0
        confidence = min(abs(weighted_score), 100.0)
        components: list[str] = [f"weighted_score={weighted_score}"]

        # Machine-readable math breakdown for post-mortem reconstruction.
        # Mirrors the human-readable `components` list but as structured numeric fields.
        math: dict[str, Any] = {
            "raw_confidence_source": "weighted_vote",
            "raw_confidence": round(confidence, 2),
            "trend_bonus_total": 0.0,
            "agreement_bonus_total": 0.0,
            "conflict_penalty_total": 0.0,
            "agreement_cluster_cap_active": True,
            "rectangle_bonus": 0.0,
            "long_fundamental_penalty": 0.0,
            "weighted_score": weighted_score,
        }
        if dynamic_breakdown is not None:
            math["dynamic_weighting"] = dynamic_breakdown

        if horizon == TradingHorizon.SHORT and technical and technical.bias != Bias.NEUTRAL:
            forecast_direction = self._direction(technical.bias)
            # Audit 0.1: scale the lead agent's own conviction by its hit-rate
            # multiplier. A coin-flip lead (mult -> 0) collapses to ~0
            # confidence and falls below the action threshold instead of
            # opening trades on a sub-50% signal. Neutral (1.0) when dynamic
            # weighting is off or the agent lacks enough samples.
            lead_multiplier = multipliers.get("technical", 1.0)
            confidence = float(technical.confidence) * lead_multiplier
            basis = "short-technical-forecast"
            math["raw_confidence_source"] = "technical"
            math["raw_confidence"] = round(float(technical.confidence), 2)
            math["lead_multiplier"] = round(lead_multiplier, 4)
            adx = _metadata_float(technical, "adx_h1")
            rsi = _metadata_float(technical, "rsi_m15")
            if adx >= 25:
                confidence += 10.0
                components.append(f"trend_bonus_adx={adx:.1f}")
                math["trend_bonus_total"] += 10.0
            if technical.bias == Bias.SELL and rsi >= 55:
                confidence += 5.0
                components.append(f"sell_momentum_rsi={rsi:.1f}")
                math["trend_bonus_total"] += 5.0
            if technical.bias == Bias.BUY and rsi <= 45:
                confidence += 5.0
                components.append(f"buy_pullback_rsi={rsi:.1f}")
                math["trend_bonus_total"] += 5.0
            agreement, conflict = self._agreement_bonus(
                technical,
                [gold_regime, model_ranked_indicator, structure_fibonacci, fundamental, correlation_veto, political],
                components,
                multipliers,
            )
            confidence += agreement - conflict
            math["agreement_bonus_total"] += round(agreement, 2)
            math["conflict_penalty_total"] += round(conflict, 2)
            rect_bonus = self._critical_rectangle_bonus(technical, rectangle_breakout, components)
            confidence += rect_bonus
            math["rectangle_bonus"] = round(rect_bonus, 2)
        elif horizon == TradingHorizon.LONG and technical and technical.bias != Bias.NEUTRAL:
            forecast_direction = self._direction(technical.bias)
            # Audit 0.1: scale the lead agent's conviction by its hit-rate
            # multiplier (see SHORT branch).
            lead_multiplier = multipliers.get("technical", 1.0)
            confidence = float(technical.confidence) * lead_multiplier
            basis = "long-alignment-forecast"
            math["raw_confidence_source"] = "technical"
            math["raw_confidence"] = round(float(technical.confidence), 2)
            math["lead_multiplier"] = round(lead_multiplier, 4)
            adx = _metadata_float(technical, "adx_h1")
            if adx >= 30:
                confidence += 5.0
                components.append(f"long_trend_bonus_adx={adx:.1f}")
                math["trend_bonus_total"] += 5.0
            agreement, conflict = self._agreement_bonus(
                technical,
                [gold_regime, model_ranked_indicator, structure_fibonacci, fundamental, correlation_veto, political],
                components,
                multipliers,
            )
            confidence += agreement - conflict
            math["agreement_bonus_total"] += round(agreement, 2)
            math["conflict_penalty_total"] += round(conflict, 2)
            # LONG fundamental penalty — confidence-scaled (Claude audit P1 #4).
            # Old behavior: flat -12 whenever fundamental.bias disagreed, even at
            # low fundamental confidence. That killed valid LONG signals when a
            # weak macro factor whispered the wrong way. New: penalty only when
            # fundamental confidence is meaningful (>=50) AND directionally opposed,
            # and the magnitude is scaled to that confidence (× 0.20 per point of
            # confidence, capped at -20). Maintains protection against strong macro
            # conflict without nuking LONG signals on macro silence.
            if (
                fundamental
                and fundamental.bias != Bias.NEUTRAL
                and fundamental.bias != technical.bias
                and int(getattr(fundamental, "confidence", 0) or 0) >= 50
            ):
                fund_conf = float(fundamental.confidence)
                penalty = min(fund_conf * 0.20, 20.0)
                confidence -= penalty
                components.append(
                    f"long_penalty_fundamental_conflict_conf={fund_conf:.0f}_pen={penalty:.1f}"
                )
                math["long_fundamental_penalty"] = round(-penalty, 2)
        elif technical and technical.bias == Bias.NEUTRAL and gold_regime and gold_regime.bias != Bias.NEUTRAL:
            forecast_direction = self._direction(gold_regime.bias)
            # Audit 0.1: scale the lead agent's conviction by its hit-rate
            # multiplier (see SHORT branch).
            lead_multiplier = multipliers.get("gold_regime", 1.0)
            confidence = float(gold_regime.confidence) * lead_multiplier
            basis = "gold-regime-forecast"
            math["raw_confidence_source"] = "gold_regime"
            math["raw_confidence"] = round(float(gold_regime.confidence), 2)
            math["lead_multiplier"] = round(lead_multiplier, 4)
            components.append(f"gold_regime={gold_regime.metadata.get('regime', 'unknown')}")
            agreement, conflict = self._agreement_bonus(
                gold_regime,
                [model_ranked_indicator, structure_fibonacci, fundamental, correlation_veto, political],
                components,
                multipliers,
            )
            confidence += agreement - conflict
            math["agreement_bonus_total"] += round(agreement, 2)
            math["conflict_penalty_total"] += round(conflict, 2)

        confidence_pre_cap = confidence
        confidence = max(0.0, min(confidence, 100.0))
        math["confidence_pre_cap"] = round(confidence_pre_cap, 2)
        math["confidence_capped"] = confidence_pre_cap != confidence
        math["final_confidence"] = round(confidence, 2)
        # Observability-only score calibration. The mapping is loaded once
        # at SignalAggregator construction; if the artifact is absent we
        # surface that explicitly so post-mortem analysis can distinguish
        # "no mapping loaded" from "mapping says raw == calibrated".
        calibrated: float | None
        if self._calibration_points is not None:
            calibrated = _apply_calibration(confidence, self._calibration_points)
            math["calibrated_confidence"] = calibrated
            math["calibration_gap"] = round(calibrated - confidence, 2)
            math["calibration_source"] = "isotonic_mapping_artifact"
        else:
            calibrated = None
            math["calibrated_confidence"] = None
            math["calibration_source"] = "absent"
        # Decision confidence drives threshold + action. It is the raw
        # confidence unless calibration is enabled AND a mapping is present.
        if self._use_calibrated_confidence and calibrated is not None:
            decision_confidence = calibrated
            math["decision_confidence_source"] = "calibrated"
        else:
            decision_confidence = confidence
            math["decision_confidence_source"] = "raw"
        math["decision_confidence"] = round(decision_confidence, 2)
        score = decision_confidence * forecast_direction
        math["final_score"] = round(score, 2)
        math["direction"] = "BUY" if forecast_direction > 0 else "SELL" if forecast_direction < 0 else "NEUTRAL"
        math["threshold"] = threshold
        math["passes_threshold"] = decision_confidence >= threshold and forecast_direction != 0
        if decision_confidence < threshold or forecast_direction == 0:
            action = TradeAction.NO_TRADE
        elif forecast_direction > 0:
            action = TradeAction.BUY
        else:
            action = TradeAction.SELL
        return {
            "contract_version": SIGNAL_CONTRACT_VERSION,
            "basis": basis,
            "horizon": horizon.value,
            "direction": "BUY" if forecast_direction > 0 else "SELL" if forecast_direction < 0 else "NEUTRAL",
            "confidence": round(confidence, 2),
            "threshold": threshold,
            "score": round(score, 2),
            "action": action.value,
            "weighted_score": weighted_score,
            "components": components,
            "math_breakdown": math,
        }

    def _consensus_forecast(
        self,
        decisions: list[AgentDecision],
        horizon: TradingHorizon | None,
    ) -> dict[str, object]:
        """Democratic consensus across ALL agents (operator request).

        Every non-neutral agent votes in its own direction weighted by its
        confidence (no hit-rate gating, no inversion). A trade fires only when
        the majority side clears two gates: at least ``consensus_min_agents``
        agents agree AND the net agreement fraction (|buy_w - sell_w| /
        total_w) >= ``consensus_min_fraction``. Selectivity — not removing
        agents — is what makes it effective.
        """
        horizon = horizon or TradingHorizon.LONG
        buy_w = 0.0
        sell_w = 0.0
        buy_n = 0
        sell_n = 0
        contributions: list[dict[str, Any]] = []
        for decision in decisions:
            direction = self._direction(decision.bias)
            if direction == 0:
                continue
            weight = float(decision.confidence) / 100.0
            if direction > 0:
                buy_w += weight
                buy_n += 1
            else:
                sell_w += weight
                sell_n += 1
            contributions.append(
                {"agent": decision.agent, "bias": decision.bias.value, "weight": round(weight, 4)}
            )
        total_w = buy_w + sell_w
        net = buy_w - sell_w
        forecast_direction = 1 if net > 0 else -1 if net < 0 else 0
        strength = abs(net) / total_w if total_w > 0 else 0.0
        agreement_count = buy_n if forecast_direction > 0 else sell_n if forecast_direction < 0 else 0
        confidence = round(strength * 100.0, 2)
        passes = (
            forecast_direction != 0
            and agreement_count >= self._consensus_min_agents
            and strength >= self._consensus_min_fraction
        )
        if not passes:
            action = TradeAction.NO_TRADE
        elif forecast_direction > 0:
            action = TradeAction.BUY
        else:
            action = TradeAction.SELL
        # Directional score on the operator's scale (request): a CONFIRMED
        # consensus maps to >= +70 (BUY) / <= -70 (SELL), scaling to +/-100 at
        # unanimous agreement. Below the gate the score stays under the floor
        # and the action is NO_TRADE.
        if passes:
            denom = max(1e-9, 1.0 - self._consensus_min_fraction)
            norm = max(0.0, min(1.0, (strength - self._consensus_min_fraction) / denom))
            score_magnitude = CONSENSUS_SCORE_FLOOR + (100.0 - CONSENSUS_SCORE_FLOOR) * norm
        else:
            score_magnitude = confidence  # below the floor; observability only
        score = round(score_magnitude * forecast_direction, 2)
        direction_label = "BUY" if forecast_direction > 0 else "SELL" if forecast_direction < 0 else "NEUTRAL"
        math: dict[str, Any] = {
            "raw_confidence_source": "consensus",
            "consensus_buy_weight": round(buy_w, 4),
            "consensus_sell_weight": round(sell_w, 4),
            "consensus_buy_agents": buy_n,
            "consensus_sell_agents": sell_n,
            "consensus_agreement_count": agreement_count,
            "consensus_strength": round(strength, 4),
            "consensus_min_agents": self._consensus_min_agents,
            "consensus_min_fraction": self._consensus_min_fraction,
            "passes_consensus": passes,
            "final_confidence": confidence,
            "score_magnitude": round(score_magnitude, 2),
            "final_score": round(score, 2),
            "score_floor": CONSENSUS_SCORE_FLOOR,
            "direction": direction_label,
            "contributions": contributions,
        }
        return {
            "contract_version": SIGNAL_CONTRACT_VERSION,
            "basis": "consensus-vote",
            "horizon": horizon.value,
            "direction": direction_label,
            "confidence": confidence,
            "threshold": CONSENSUS_SCORE_FLOOR,
            "score": round(score, 2),
            "action": action.value,
            "weighted_score": round(net, 2),
            "components": [
                f"consensus {agreement_count} agents, strength={strength:.2f}, dir={direction_label}"
            ],
            "math_breakdown": math,
        }

    def _agreement_bonus(
        self,
        primary: AgentDecision,
        peers: list[AgentDecision | None],
        components: list[str],
        multipliers: dict[str, float] | None = None,
    ) -> tuple[float, float]:
        """Returns (agreement_bonus_total, conflict_penalty_total) — both positive.

        Caller subtracts conflict_penalty from confidence: `confidence += agreement - conflict`.
        Separate totals enable post-mortem `math_breakdown` in journal.

        ``multipliers`` is the per-agent dynamic hit-rate multiplier (audit
        0.1). Each peer's agreement/conflict contribution is scaled by its own
        multiplier, so a sub-50% peer adds neither agreement nor conflict — it
        stops being able to inflate (or veto) the technical-led forecast on the
        strength of a coin-flip opinion. Defaults to no-op (1.0) when absent.
        """
        multipliers = multipliers or {}
        agreement_by_cluster: dict[str, tuple[str, float]] = {}
        conflict_by_cluster: dict[str, tuple[str, float]] = {}
        primary_cluster = cluster_for(primary.agent)
        for peer in peers:
            if peer is None or peer.bias == Bias.NEUTRAL:
                continue
            peer_mult = multipliers.get(peer.agent, 1.0)
            if peer_mult <= 0.0:
                components.append(f"{peer.agent}_bonus_suppressed=low_hit_rate")
                continue
            peer_cluster = cluster_for(peer.agent)
            if peer.bias == primary.bias:
                if peer.agent == "correlation_veto":
                    components.append("correlation_veto_agreement_suppressed=macro_duplicate")
                    continue
                value = min(peer.confidence * 0.15, 8.0)
                if peer_cluster == primary_cluster:
                    value = min(value, 3.0)
                value *= peer_mult
                current = agreement_by_cluster.get(peer_cluster)
                if current is None or value > current[1]:
                    agreement_by_cluster[peer_cluster] = (peer.agent, value)
            else:
                value = min(peer.confidence * 0.20, 12.0) * peer_mult
                current = conflict_by_cluster.get(peer_cluster)
                if current is None or value > current[1]:
                    conflict_by_cluster[peer_cluster] = (peer.agent, value)
        for cluster, (agent, value) in sorted(agreement_by_cluster.items()):
            if cluster == primary_cluster:
                components.append(f"{agent}_agreement_bonus={value:.1f}_cluster={cluster}_same_cluster_cap")
            else:
                components.append(f"{agent}_agreement_bonus={value:.1f}_cluster={cluster}")
        for cluster, (agent, value) in sorted(conflict_by_cluster.items()):
            components.append(f"{agent}_conflict_penalty={value:.1f}_cluster={cluster}")
        return (
            sum(value for _, value in agreement_by_cluster.values()),
            sum(value for _, value in conflict_by_cluster.values()),
        )

    def _critical_rectangle_bonus(
        self,
        primary: AgentDecision,
        rectangle_breakout: AgentDecision | None,
        components: list[str],
    ) -> float:
        if rectangle_breakout is None or rectangle_breakout.bias == Bias.NEUTRAL:
            return 0.0
        if not bool(rectangle_breakout.metadata.get("critical_time")):
            return 0.0
        if rectangle_breakout.bias != primary.bias:
            components.append("critical_rectangle_conflict_penalty=10.0")
            return -10.0
        value = min(rectangle_breakout.confidence * 0.20, 16.0)
        components.append(f"critical_rectangle_breakout_bonus={value:.1f}")
        return value


def _find(decisions: list[AgentDecision], agent: str) -> AgentDecision | None:
    return next((decision for decision in decisions if decision.agent == agent), None)


def _metadata_float(decision: AgentDecision, key: str) -> float:
    try:
        return float(decision.metadata.get(key) or 0.0)
    except (TypeError, ValueError):
        return 0.0
