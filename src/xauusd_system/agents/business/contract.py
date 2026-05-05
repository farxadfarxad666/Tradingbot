from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class BusinessAgentReport:
    agent: str
    key: str
    role: str
    status: str
    maturity: str
    owns: list[str]
    inputs: list[str]
    outputs: list[str]
    guardrails: list[str]
    next_actions: list[str]
    metrics: dict[str, str] = field(default_factory=dict)


class BusinessAgent(Protocol):
    name: str
    key: str

    def report(self) -> BusinessAgentReport:
        raise NotImplementedError


@dataclass(frozen=True)
class AgentSpec:
    name: str
    key: str
    role: str
    owns: list[str]
    inputs: list[str]
    outputs: list[str]
    guardrails: list[str]
    next_actions: list[str]
    metrics: dict[str, str]
    status: str = "scaffold"
    maturity: str = "key-ready"

    def report(self) -> BusinessAgentReport:
        return BusinessAgentReport(
            agent=self.name,
            key=self.key,
            role=self.role,
            status=self.status,
            maturity=self.maturity,
            owns=self.owns,
            inputs=self.inputs,
            outputs=self.outputs,
            guardrails=self.guardrails,
            next_actions=self.next_actions,
            metrics=self.metrics,
        )
