from pathlib import Path

import yaml
from dataclasses import dataclass
from typing import List

from minisweagent.agents.default import AgentConfig, ExecutionTimeoutError, FormatError, LimitsExceeded, Submitted
from .base import BasePhase


_ROOT = Path(__file__).resolve().parents[1]

with open(_ROOT / "configs" / "root.yaml", "r", encoding="utf-8") as f:
    config_data = yaml.safe_load(f)


@dataclass
class RootConfig(AgentConfig):
    system_template: str = config_data["agent"]["system_template"]
    instance_template: str = config_data["agent"]["instance_template"]
    action_observation_template: str = config_data["agent"]["action_observation_template"]
    format_error_template: str = config_data["agent"]["format_error_template"]
    step_limit: int = config_data["agent"]["step_limit"]
    cost_limit: float = config_data["agent"]["cost_limit"]

    preflight_command: List[str] | None = None


class Root(BasePhase):
    def __init__(self, case_id: str, *args, **kwargs):
        self.case_id = case_id
        super().__init__(*args, **kwargs)

    def name(self) -> str:
        return "Root"

