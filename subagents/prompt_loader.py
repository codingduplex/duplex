from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PromptSpec:
    system_template: str
    instance_template: str
    action_observation_template: str
    format_error_template: str
    step_limit: int
    cost_limit: float
    model_sampling_temperature: Any | None = None
    model_sampling_top_p: Any | None = None
    model_sampling_top_k: Any | None = None
    model_sampling_repetition_penalty: Any | None = None


_AGENT_TYPE_TO_FILE = {
    "root": "root.yaml",
    "modify": "modify.yaml",
}


def load_prompt_spec(agent_type: str, variant: str | None = None) -> PromptSpec:
    """
    Load a prompt YAML from ./configs/.

    agent_type must be one of: root, modify
    """
    if agent_type not in _AGENT_TYPE_TO_FILE:
        raise ValueError(f"Unknown agent_type: {agent_type}")

    root = Path(__file__).resolve().parents[1]
    if variant is None:
        yaml_filename = _AGENT_TYPE_TO_FILE[agent_type]
    elif agent_type == "modify" and variant == "reasoning":
        yaml_filename = "modify_reasoning.yaml"
    else:
        raise ValueError(f"Unknown prompt variant for {agent_type}: {variant}")

    yaml_path = root / "configs" / yaml_filename
    raw: dict[str, Any]
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    agent = raw["agent"]
    model = raw.get("model") or {}
    if not isinstance(model, dict):
        raise ValueError(f"{yaml_path}: model must be a mapping")
    sampling = model.get("sampling") or {}
    if not isinstance(sampling, dict):
        raise ValueError(f"{yaml_path}: model.sampling must be a mapping")
    return PromptSpec(
        system_template=agent["system_template"],
        instance_template=agent["instance_template"],
        action_observation_template=agent["action_observation_template"],
        format_error_template=agent["format_error_template"],
        step_limit=int(agent.get("step_limit", 200)),
        cost_limit=float(agent.get("cost_limit", 0.0)),
        model_sampling_temperature=sampling.get("temperature"),
        model_sampling_top_p=sampling.get("top_p"),
        model_sampling_top_k=sampling.get("top_k"),
        model_sampling_repetition_penalty=sampling.get("repetition_penalty"),
    )
