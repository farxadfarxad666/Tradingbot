from __future__ import annotations

from dataclasses import dataclass

from xauusd_system.config import HORIZON_PROFILES, HorizonConfig
from xauusd_system.models import AgentDecision, Bias, TradingHorizon


@dataclass(frozen=True)
class HorizonAssessment:
    horizon: TradingHorizon
    profile: HorizonConfig
    notes: list[str]
    warnings: list[str]


class HorizonSelector:
    def assess(self, horizon: TradingHorizon, decisions: list[AgentDecision]) -> HorizonAssessment:
        profile = HORIZON_PROFILES[horizon.value]
        notes = [profile.description]
        warnings: list[str] = []

        if horizon == TradingHorizon.SHORT:
            notes.append("SHORT mode prioritizes technical confirmation; spread is observed but not used as an entry veto.")
            self._warn_if_ai_only(decisions, warnings)
        elif horizon == TradingHorizon.DAY:
            notes.append("DAY mode is research-only until it has separate approval.")
        elif horizon == TradingHorizon.LONG:
            notes.append("LONG mode needs stronger fundamental alignment and wider stops.")
            self._warn_if_fundamental_missing(decisions, warnings)

        return HorizonAssessment(horizon=horizon, profile=profile, notes=notes, warnings=warnings)

    @staticmethod
    def _warn_if_ai_only(decisions: list[AgentDecision], warnings: list[str]) -> None:
        technical = next((item for item in decisions if item.agent == "technical"), None)
        if technical is None or technical.bias == Bias.NEUTRAL or technical.confidence < 60:
            warnings.append("SHORT mode has weak deterministic technical confirmation.")

    @staticmethod
    def _warn_if_fundamental_missing(decisions: list[AgentDecision], warnings: list[str]) -> None:
        fundamental = next((item for item in decisions if item.agent == "fundamental"), None)
        if fundamental is None or fundamental.bias == Bias.NEUTRAL or fundamental.confidence < 50:
            warnings.append("LONG mode has weak fundamental confirmation.")
