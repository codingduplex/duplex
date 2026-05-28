"""
Deprecated multi-stage phase.

`new_agent` now runs a single root phase plus subagent spawning. The old
SummarizeIssue phase and its associated config are intentionally kept as a stub
to avoid breaking any external imports, but it is not used by `new_agent/main.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

from minisweagent.agents.default import AgentConfig

from .base import BasePhase


@dataclass
class SummarizeIssueConfig(AgentConfig):
    system_template: str = ""
    instance_template: str = ""
    action_observation_template: str = ""
    format_error_template: str = ""
    step_limit: int = 0
    cost_limit: float = 0.0


class SummarizeIssue(BasePhase):
    def name(self) -> str:
        return "SummarizeIssue"

    def step(self) -> dict:
        raise RuntimeError(
            "Deprecated phase: SummarizeIssue is no longer supported in new_agent."
        )
