from __future__ import annotations

from datetime import datetime
from typing import Any

from xauusd_system.core.setup_identity import build_setup_identity, cluster_for
from xauusd_system.config import AgentWeights
from xauusd_system.models import AgentDecision, Bias, CompositeSignal, RiskLevel, TradeAction, TradingHorizon


SIGNAL_CONTRACT_VERSION = "signal-contract.v1"


class SignalAggregator:
    def __init__(self, weights: AgentWeights) -> None:
        self._weights = {
            "technical": weights.technical,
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

        for decision in decisions:
            if decision.valid_until < now:
                reasons.append(f"{decision.agent}: expired")
                continue
            valid_decisions.append(decision)

            base_weight = self._weights.get(decision.agent, 0.0)
            effective_weight = self._effective_weight(decision, base_weight)
            direction = self._direction(decision.bias)
            score += direction * effective_weight * (decision.confidence / 100.0)
            reasons.append(f"{decision.agent}: {decision.bias.value} {decision.confidence}% - {decision.reason}")
            risk = self._max_risk(risk, decision.risk_level)

        forecast = self._forecast(valid_decisions, round(score, 2), horizon)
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
    ) -> dict[str, object]:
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

        if horizon == TradingHorizon.SHORT and technical and technical.bias != Bias.NEUTRAL:
            forecast_direction = self._direction(technical.bias)
            confidence = float(technical.confidence)
            basis = "short-technical-forecast"
            math["raw_confidence_source"] = "technical"
            math["raw_confidence"] = round(confidence, 2)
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
            )
            confidence += agreement - conflict
            math["agreement_bonus_total"] += round(agreement, 2)
            math["conflict_penalty_total"] += round(conflict, 2)
            rect_bonus = self._critical_rectangle_bonus(technical, rectangle_breakout, components)
            confidence += rect_bonus
            math["rectangle_bonus"] = round(rect_bonus, 2)
        elif horizon == TradingHorizon.LONG and technical and technical.bias != Bias.NEUTRAL:
            forecast_direction = self._direction(technical.bias)
            confidence = float(technical.confidence)
            basis = "long-alignment-forecast"
            math["raw_confidence_source"] = "technical"
            math["raw_confidence"] = round(confidence, 2)
            adx = _metadata_float(technical, "adx_h1")
            if adx >= 30:
                confidence += 5.0
                components.append(f"long_trend_bonus_adx={adx:.1f}")
                math["trend_bonus_total"] += 5.0
            agreement, conflict = self._agreement_bonus(
                technical,
                [gold_regime, model_ranked_indicator, structure_fibonacci, fundamental, correlation_veto, political],
                components,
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
            confidence = float(gold_regime.confidence)
            basis = "gold-regime-forecast"
            math["raw_confidence_source"] = "gold_regime"
            math["raw_confidence"] = round(confidence, 2)
            components.append(f"gold_regime={gold_regime.metadata.get('regime', 'unknown')}")
            agreement, conflict = self._agreement_bonus(
                gold_regime,
                [model_ranked_indicator, structure_fibonacci, fundamental, correlation_veto, political],
                components,
            )
            confidence += agreement - conflict
            math["agreement_bonus_total"] += round(agreement, 2)
            math["conflict_penalty_total"] += round(conflict, 2)

        confidence_pre_cap = confidence
        confidence = max(0.0, min(confidence, 100.0))
        math["confidence_pre_cap"] = round(confidence_pre_cap, 2)
        math["confidence_capped"] = confidence_pre_cap != confidence
        math["final_confidence"] = round(confidence, 2)
        score = confidence * forecast_direction
        math["final_score"] = round(score, 2)
        math["direction"] = "BUY" if forecast_direction > 0 else "SELL" if forecast_direction < 0 else "NEUTRAL"
        math["threshold"] = threshold
        math["passes_threshold"] = confidence >= threshold and forecast_direction != 0
        if confidence < threshold or forecast_direction == 0:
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

    def _agreement_bonus(
        self,
        primary: AgentDecision,
        peers: list[AgentDecision | None],
        components: list[str],
    ) -> tuple[float, float]:
        """Returns (agreement_bonus_total, conflict_penalty_total) — both positive.

        Caller subtracts conflict_penalty from confidence: `confidence += agreement - conflict`.
        Separate totals enable post-mortem `math_breakdown` in journal.
        """
        agreement_by_cluster: dict[str, tuple[str, float]] = {}
        conflict_by_cluster: dict[str, tuple[str, float]] = {}
        primary_cluster = cluster_for(primary.agent)
        for peer in peers:
            if peer is None or peer.bias == Bias.NEUTRAL:
                continue
            peer_cluster = cluster_for(peer.agent)
            if peer.bias == primary.bias:
                if peer.agent == "correlation_veto":
                    components.append("correlation_veto_agreement_suppressed=macro_duplicate")
                    continue
                value = min(peer.confidence * 0.15, 8.0)
                if peer_cluster == primary_cluster:
                    value = min(value, 3.0)
                current = agreement_by_cluster.get(peer_cluster)
                if current is None or value > current[1]:
                    agreement_by_cluster[peer_cluster] = (peer.agent, value)
            else:
                value = min(peer.confidence * 0.20, 12.0)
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
