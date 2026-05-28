from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from model_sampling import extract_sampling_overrides


@dataclass(frozen=True)
class BackoffModelConfig:
    model_name: str
    sampling_overrides: dict[str, float | int]
    max_retries: int
    assistant_excerpt_chars_on_query_error: int


@dataclass(frozen=True)
class BackoffPromptConfig:
    system_template: str
    user_template: str


@dataclass(frozen=True)
class BackoffScopeConfig:
    enabled: bool
    check_interval_steps: int
    window_steps: int
    rollback_on_terminating_exception_min_steps: int
    rollback_failure_policy: str


@dataclass(frozen=True)
class BackoffConfig:
    model: BackoffModelConfig
    prompt: BackoffPromptConfig
    root: BackoffScopeConfig
    modify: BackoffScopeConfig


def _as_mapping(value: Any, *, source: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{source} must be a mapping")
    return value


def _parse_scope(raw: Mapping[str, Any], *, source: str) -> BackoffScopeConfig:
    enabled = bool(raw.get("enabled", True))
    check_interval_steps = int(raw.get("check_interval_steps", 5))
    window_steps = int(raw.get("window_steps", 15))
    rollback_min = int(raw.get("rollback_on_terminating_exception_min_steps", 1))
    failure_policy = str(raw.get("rollback_failure_policy", "terminate_immediately")).strip()

    if check_interval_steps <= 0:
        raise ValueError(f"{source}.check_interval_steps must be > 0")
    if window_steps <= 0:
        raise ValueError(f"{source}.window_steps must be > 0")
    if rollback_min < 0:
        raise ValueError(f"{source}.rollback_on_terminating_exception_min_steps must be >= 0")
    if failure_policy != "terminate_immediately":
        raise ValueError(
            f"{source}.rollback_failure_policy must be 'terminate_immediately', got {failure_policy!r}"
        )

    return BackoffScopeConfig(
        enabled=enabled,
        check_interval_steps=check_interval_steps,
        window_steps=window_steps,
        rollback_on_terminating_exception_min_steps=rollback_min,
        rollback_failure_policy=failure_policy,
    )


def load_backoff_config(path: str | Path) -> BackoffConfig:
    yaml_path = Path(path)
    source = str(yaml_path)

    try:
        text = yaml_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{source}: failed to read file: {exc}") from exc

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{source}: invalid YAML: {exc}") from exc

    if raw is None:
        raw = {}
    raw = _as_mapping(raw, source=source)

    model_raw = _as_mapping(raw.get("model", {}), source=f"{source}.model")
    prompt_raw = _as_mapping(raw.get("prompt", {}), source=f"{source}.prompt")
    root_raw = _as_mapping(raw.get("root", {}), source=f"{source}.root")
    modify_raw = _as_mapping(raw.get("modify", {}), source=f"{source}.modify")

    sampling_overrides = extract_sampling_overrides(raw, source=source)
    model_name_raw = model_raw.get("model_name", "")
    if model_name_raw is None:
        model_name = ""
    else:
        model_name = str(model_name_raw).strip()
    # max_retries is the maximum number of dialogue rounds (including first attempt)
    # for backoff output format-repair retries.
    max_retries = int(model_raw.get("max_retries", 3))
    if max_retries <= 0:
        raise ValueError(f"{source}.model.max_retries must be > 0")
    assistant_excerpt_chars_on_query_error = int(
        model_raw.get("assistant_excerpt_chars_on_query_error", 8192)
    )
    if assistant_excerpt_chars_on_query_error <= 0:
        raise ValueError(f"{source}.model.assistant_excerpt_chars_on_query_error must be > 0")

    legacy_template = str(prompt_raw.get("template", "")).strip()
    system_template = str(prompt_raw.get("system_template", "")).strip()
    user_template = str(
        prompt_raw.get("user_template", prompt_raw.get("instance_template", ""))
    ).strip()

    # Backward-compatibility for previous single-template schema.
    if not user_template and legacy_template:
        user_template = legacy_template
    if not system_template and legacy_template:
        system_template = "You are a strict backoff evaluator."

    if not system_template:
        raise ValueError(f"{source}.prompt.system_template must be non-empty")
    if not user_template:
        raise ValueError(f"{source}.prompt.user_template must be non-empty")

    return BackoffConfig(
        model=BackoffModelConfig(
            model_name=model_name,
            sampling_overrides=sampling_overrides,
            max_retries=max_retries,
            assistant_excerpt_chars_on_query_error=assistant_excerpt_chars_on_query_error,
        ),
        prompt=BackoffPromptConfig(
            system_template=system_template,
            user_template=user_template,
        ),
        root=_parse_scope(root_raw, source=f"{source}.root"),
        modify=_parse_scope(modify_raw, source=f"{source}.modify"),
    )
