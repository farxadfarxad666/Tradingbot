from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResult:
    text: str
    provider: str
    model: str
    diagnostic: str = ""


class LLMProvider(Protocol):
    def complete_json(self, instructions: str, input_text: str) -> LLMResult:
        raise NotImplementedError


class MockLLMProvider:
    provider = "mock"
    model = "mock-local"

    def __init__(self, diagnostic: str = "") -> None:
        self.diagnostic = diagnostic

    def complete_json(self, instructions: str, input_text: str) -> LLMResult:
        lowered = input_text.lower()
        if "technical analysis agent" in instructions.lower():
            if "ema50" in lowered and "ema200" in lowered:
                payload = {
                    "bias": "BUY",
                    "confidence": 45,
                    "risk_level": "MEDIUM",
                    "reason": "mock AI technical review found a trend-following setup",
                }
            else:
                payload = {
                    "bias": "NEUTRAL",
                    "confidence": 0,
                    "risk_level": "LOW",
                    "reason": "mock AI technical review found insufficient data",
                }
        elif "fundamental analysis agent" in instructions.lower():
            if "real yield trend: -" in lowered or "dxy trend: -" in lowered:
                payload = {
                    "bias": "BUY",
                    "confidence": 55,
                    "risk_level": "MEDIUM",
                    "reason": "mock AI fundamental review found softer USD/yield pressure",
                }
            elif "real yield trend: 0." in lowered or "dxy trend: 0." in lowered:
                payload = {
                    "bias": "SELL",
                    "confidence": 40,
                    "risk_level": "MEDIUM",
                    "reason": "mock AI fundamental review found firmer USD/yield pressure",
                }
            else:
                payload = {
                    "bias": "NEUTRAL",
                    "confidence": 0,
                    "risk_level": "LOW",
                    "reason": "mock AI fundamental review found mixed macro evidence",
                }
        elif any(word in lowered for word in ("war", "attack", "sanction", "crisis", "escalation")):
            payload = {
                "bias": "BUY",
                "confidence": 65,
                "risk_level": "HIGH",
                "reason": "mock AI detected geopolitical safe-haven keywords",
                "safe_haven_pressure": 0.65,
            }
        elif any(word in lowered for word in ("ceasefire", "de-escalation", "risk-on")):
            payload = {
                "bias": "SELL",
                "confidence": 45,
                "risk_level": "MEDIUM",
                "reason": "mock AI detected risk-on/de-escalation keywords",
                "safe_haven_pressure": -0.35,
            }
        else:
            payload = {
                "bias": "NEUTRAL",
                "confidence": 0,
                "risk_level": "LOW",
                "reason": "mock AI found no strong macro-political signal",
                "safe_haven_pressure": 0.0,
            }
        return LLMResult(
            text=json.dumps(payload),
            provider=self.provider,
            model=self.model,
            diagnostic=self.diagnostic,
        )


class OpenAILLMProvider:
    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Install the OpenAI SDK with: pip install openai") from exc
        try:
            import httpx

            self._client = OpenAI(api_key=api_key, http_client=httpx.Client(trust_env=False))
        except Exception:
            self._client = OpenAI(api_key=api_key)

    def complete_json(self, instructions: str, input_text: str) -> LLMResult:
        response = self._client.responses.create(
            model=self.model,
            instructions=instructions,
            input=input_text,
            reasoning={"effort": "low"},
        )
        return LLMResult(text=response.output_text, provider="openai", model=self.model)


def build_llm_provider(use_openai: bool = False) -> LLMProvider:
    api_key = os.getenv("OPENAI_API_KEY")
    if use_openai or api_key:
        try:
            return OpenAILLMProvider()
        except Exception as exc:
            return MockLLMProvider(
                diagnostic=f"OpenAI provider unavailable: {type(exc).__name__}: {exc}"
            )
    return MockLLMProvider()
