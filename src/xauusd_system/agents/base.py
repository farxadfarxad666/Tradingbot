from __future__ import annotations

from abc import ABC, abstractmethod

from xauusd_system.models import AgentDecision, MarketSnapshot


class Agent(ABC):
    name: str

    @abstractmethod
    def analyze(self, snapshot: MarketSnapshot) -> AgentDecision:
        raise NotImplementedError

