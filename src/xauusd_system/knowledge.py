from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from xauusd_system.config import SymbolConfig
from xauusd_system.models import AgentDecision, Bias, CompositeSignal, MarketSnapshot, RiskLevel, TradeAction
from xauusd_system.research.training import TrainingProfile, default_profile_path, load_training_profile


@dataclass(frozen=True)
class KnowledgeAssessment:
    passed: bool
    notes: list[str]
    warnings: list[str]


class TradingKnowledgeBase:
    """Book-derived trading discipline encoded as reusable checks.

    This is not ML training. It is persistent trading knowledge converted into
    deterministic rules and audit notes for agents and TraderBrain.
    """

    def __init__(self, symbol_config: SymbolConfig, profile_path: str | Path | None = None) -> None:
        self.symbol_config = symbol_config
        self.profile_path = Path(profile_path) if profile_path else default_profile_path()
        self.training_profile = load_training_profile(self.profile_path)

    def assess(
        self,
        snapshot: MarketSnapshot,
        signal: CompositeSignal,
        decisions: list[AgentDecision],
    ) -> KnowledgeAssessment:
        notes: list[str] = []
        warnings: list[str] = []

        notes.append("Execution costs are recorded; spread is observed but not used as an entry veto.")
        notes.append("Evidence discipline: signal should be trusted only after backtest and forward test.")
        notes.append("Risk discipline: prediction quality is secondary to loss control.")
        self._add_training_profile_notes(notes, warnings)

        if signal.action == TradeAction.NO_TRADE:
            notes.append("TraderBrain discipline: no trade is a valid decision.")

        if signal.risk_level == RiskLevel.HIGH:
            warnings.append("High risk regime: reduce size or require stronger confirmation.")
        elif signal.risk_level == RiskLevel.EXTREME:
            warnings.append("Extreme risk regime: no new trade should be opened.")

        ai_contradictions = self._ai_contradictions(signal, decisions)
        warnings.extend(ai_contradictions)

        if self._has_overconfident_ai(decisions):
            warnings.append("AI confidence is high; require deterministic confirmation and risk checks.")

        passed = not any("Extreme risk" in warning for warning in warnings)
        return KnowledgeAssessment(passed=passed, notes=notes, warnings=warnings)

    def _add_training_profile_notes(self, notes: list[str], warnings: list[str]) -> None:
        profile = self.training_profile
        if profile is None:
            warnings.append(
                f"No 5-year training profile found at {self.profile_path}. "
                "Agents are using rules/mock context, not historical training artifacts."
            )
            return
        notes.append(
            f"Loaded training profile {profile.symbol} {profile.start_date}->{profile.end_date} "
            f"with {profile.sample_count} samples."
        )
        if profile.sample_count < 1000:
            warnings.append("Training profile has few samples; do not trust learned regime statistics yet.")
        if not {"BUY", "SELL"}.issubset(set(profile.label_counts)):
            warnings.append("Training profile is missing BUY or SELL labels; labeling threshold may be wrong.")

    @staticmethod
    def _ai_contradictions(signal: CompositeSignal, decisions: list[AgentDecision]) -> list[str]:
        if signal.action == TradeAction.NO_TRADE:
            return []
        expected = Bias.BUY if signal.action == TradeAction.BUY else Bias.SELL
        warnings: list[str] = []
        for decision in decisions:
            if not decision.agent.startswith("ai_"):
                continue
            if decision.confidence >= 60 and decision.bias not in (expected, Bias.NEUTRAL):
                warnings.append(
                    f"{decision.agent} strongly contradicts final action: "
                    f"{decision.bias.value} {decision.confidence}%."
                )
        return warnings

    @staticmethod
    def _has_overconfident_ai(decisions: list[AgentDecision]) -> bool:
        return any(
            decision.agent.startswith("ai_") and decision.confidence >= 80
            for decision in decisions
        )
