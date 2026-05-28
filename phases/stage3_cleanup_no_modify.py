from pathlib import Path

import yaml
from dataclasses import dataclass
from typing import Any, List

from minisweagent.agents.default import AgentConfig
from .base import BasePhase


_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_PATH = _ROOT / "configs" / "stage3_cleanup_no_modify.yaml"

with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
    config_data = yaml.safe_load(f)


@dataclass
class Stage3CleanupNoModifyConfig(AgentConfig):
    system_template: str = config_data["agent"]["system_template"]
    instance_template: str = config_data["agent"]["instance_template"]
    action_observation_template: str = config_data["agent"]["action_observation_template"]
    format_error_template: str = config_data["agent"]["format_error_template"]
    step_limit: int = config_data["agent"]["step_limit"]
    cost_limit: float = config_data["agent"]["cost_limit"]
    model_sampling_temperature: Any = (
        (config_data.get("model") or {}).get("sampling", {}) or {}
    ).get("temperature")
    model_sampling_top_p: Any = (
        (config_data.get("model") or {}).get("sampling", {}) or {}
    ).get("top_p")
    model_sampling_top_k: Any = (
        (config_data.get("model") or {}).get("sampling", {}) or {}
    ).get("top_k")
    model_sampling_repetition_penalty: Any = (
        (config_data.get("model") or {}).get("sampling", {}) or {}
    ).get("repetition_penalty")

    preflight_command: List[str] | None = None


class Stage3CleanupNoModify(BasePhase):
    CONFIG_PATH = _CONFIG_PATH

    def __init__(self, case_id: str, *args, **kwargs):
        self.case_id = case_id
        super().__init__(*args, **kwargs)

    def name(self) -> str:
        return "Stage3CleanupNoModify"
