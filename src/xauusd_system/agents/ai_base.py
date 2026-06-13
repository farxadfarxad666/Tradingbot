from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

from xauusd_system.agents.base import Agent
from xauusd_system.ai.provider import LLMProvider, MockLLMProvider
from xauusd_system.models import AgentDecision, Bias, MarketSnapshot, RiskLevel


class AIJsonAgent(Agent):
    name = "ai_base"

    def __init__(self, provider: LLMProvider | None = None, enabled: bool = False) -> None:
        self.provider = provider or MockLLMProvider()
        self.enabled = enabled

    def analyze(self, snapshot: MarketSnapshot, context: str = "") -> AgentDecision:
        now = snapshot.tick.time
        valid_until = now + timedelta(minutes=30)

        if not self.enabled:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.LOW,
                reason="AI agent disabled",
                valid_until=valid_until,
                metadata={"provider": "disabled"},
            )

        # Deterministic pre-check (subclass hook). Lets an agent abstain BEFORE
        # spending an LLM call on a setup where it is structurally unreliable
        # (e.g. choppy / multi-timeframe-conflicted). Returning a decision here
        # short-circuits the LLM; returning None proceeds to the model.
        precheck = self._precheck(snapshot)
        if precheck is not None:
            return precheck

        try:
            result = self.provider.complete_json(
                instructions=self.instructions(),
                input_text=self.build_input(snapshot, context),
            )
        except Exception as exc:
            return AgentDecision(
                agent=self.name,
                symbol=snapshot.symbol,
                bias=Bias.NEUTRAL,
                confidence=0,
                risk_level=RiskLevel.HIGH,
                reason=f"AI provider error: {type(exc).__name__}",
                valid_until=valid_until,
                metadata={
                    "provider": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
        payload = self._parse_payload(result.text)
        metadata = {
            "provider": result.provider,
            "model": result.model,
            "raw": payload,
        }
        if result.diagnostic:
            metadata["diagnostic"] = result.diagnostic
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=self._bias(payload.get("bias")),
            confidence=self._confidence(payload.get("confidence")),
            risk_level=self._risk(payload.get("risk_level")),
            reason=str(payload.get("reason") or "AI analysis returned no reason"),
            valid_until=valid_until,
            metadata=metadata,
        )

    def _precheck(self, snapshot: MarketSnapshot) -> AgentDecision | None:
        """Deterministic abstention hook. Override to return a NEUTRAL decision
        (via ``_abstain``) when the domain has no exploitable signal, so no LLM
        call is spent. Default: always consult the model."""
        return None

    def _abstain(self, snapshot: MarketSnapshot, reason: str) -> AgentDecision:
        """NEUTRAL decision that skips the LLM. provider='deterministic_abstain'
        so it contributes zero weight (same as any non-openai provider) and is
        auditable in the journal."""
        return AgentDecision(
            agent=self.name,
            symbol=snapshot.symbol,
            bias=Bias.NEUTRAL,
            confidence=0,
            risk_level=RiskLevel.LOW,
            reason=f"abstain: {reason}",
            valid_until=snapshot.tick.time + timedelta(minutes=30),
            metadata={"provider": "deterministic_abstain", "abstain_reason": reason},
        )

    def instructions(self) -> str:
        return (
            "Return only JSON with keys: bias, confidence, risk_level, reason. "
            "bias must be BUY, SELL, or NEUTRAL. confidence must be an integer from 0 to 100. "
            "risk_level must be LOW, MEDIUM, HIGH, or EXTREME. "
            "Do not recommend opening orders directly. If evidence is weak, return NEUTRAL."
        )

    def build_input(self, snapshot: MarketSnapshot, context: str) -> str:
        return f"Symbol: {snapshot.symbol}\nPrice: {snapshot.tick.mid:.2f}\nContext:\n{context}"

    @staticmethod
    def _parse_payload(text: str) -> dict[str, Any]:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    pass
        return {
            "bias": "NEUTRAL",
            "confidence": 0,
            "risk_level": "HIGH",
            "reason": "AI response was not valid JSON",
        }

    @staticmethod
    def _bias(value: Any) -> Bias:
        try:
            return Bias(str(value).upper())
        except ValueError:
            return Bias.NEUTRAL

    @staticmethod
    def _risk(value: Any) -> RiskLevel:
        try:
            return RiskLevel(str(value).upper())
        except ValueError:
            return RiskLevel.HIGH

    @staticmethod
    def _confidence(value: Any) -> int:
        try:
            return max(0, min(100, int(value)))
        except (TypeError, ValueError):
            return 0
