from abc import ABC, abstractmethod

from minisweagent.agents.default import DefaultAgent


class BasePhase(ABC, DefaultAgent):
    @abstractmethod
    def name(self) -> str: ...
