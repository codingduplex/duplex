from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

SAMPLING_KEYS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
)


def _is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def _parse_sampling_value(*, key: str, value: Any, source: str) -> float | int | None:
    if _is_empty(value):
        return None

    if isinstance(value, bool):
        raise ValueError(f"{source}.{key} must be numeric or empty, got bool")

    numeric_value: float
    if isinstance(value, (int, float)):
        numeric_value = float(value)
    elif isinstance(value, str):
        try:
            numeric_value = float(value.strip())
        except ValueError as exc:
            raise ValueError(
                f"{source}.{key} must be numeric or empty, got {value!r}"
            ) from exc
    else:
        raise ValueError(
            f"{source}.{key} must be numeric or empty, got {type(value).__name__}"
        )

    if key == "top_k":
        if not numeric_value.is_integer():
            raise ValueError(f"{source}.{key} must be an integer, got {value!r}")
        return int(numeric_value)
    return numeric_value


def extract_sampling_overrides(raw: Mapping[str, Any], *, source: str) -> dict[str, float | int]:
    model_block = raw.get("model")
    if model_block is None:
        model_block = {}
    if not isinstance(model_block, Mapping):
        raise ValueError(f"{source}.model must be a mapping")

    sampling_block = model_block.get("sampling")
    if sampling_block is None:
        sampling_block = {}
    if not isinstance(sampling_block, Mapping):
        raise ValueError(f"{source}.model.sampling must be a mapping")

    overrides: dict[str, float | int] = {}
    for key in SAMPLING_KEYS:
        parsed = _parse_sampling_value(
            key=key,
            value=sampling_block.get(key),
            source=f"{source}.model.sampling",
        )
        if parsed is not None:
            overrides[key] = parsed
    return overrides


def load_sampling_overrides_from_yaml(
    path: str | Path,
    *,
    source_label: str | None = None,
) -> dict[str, float | int]:
    yaml_path = Path(path)
    source = source_label or str(yaml_path)
    try:
        text = yaml_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{source}: failed to read file: {exc}") from exc

    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{source}: invalid YAML: {exc}") from exc

    if loaded is None:
        loaded = {}
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{source}: YAML top level must be a mapping")

    return extract_sampling_overrides(loaded, source=source)


def sampling_overrides_from_values(
    *,
    temperature: Any = None,
    top_p: Any = None,
    top_k: Any = None,
    repetition_penalty: Any = None,
    source: str,
) -> dict[str, float | int]:
    values = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
    }
    overrides: dict[str, float | int] = {}
    for key, value in values.items():
        parsed = _parse_sampling_value(key=key, value=value, source=source)
        if parsed is not None:
            overrides[key] = parsed
    return overrides


def _normalized_sampling_from_kwargs(
    model_kwargs: Mapping[str, Any], *, source: str
) -> dict[str, float | int]:
    normalized: dict[str, float | int] = {}
    for key in SAMPLING_KEYS:
        if key not in model_kwargs:
            continue
        parsed = _parse_sampling_value(
            key=key,
            value=model_kwargs[key],
            source=source,
        )
        if parsed is None:
            continue
        normalized[key] = parsed
    return normalized


def build_model_kwargs_with_sampling(
    model_kwargs: Mapping[str, Any],
    sampling_overrides: Mapping[str, Any] | None,
    *,
    source: str,
) -> dict[str, Any]:
    if not isinstance(model_kwargs, Mapping):
        raise ValueError(f"{source} must be a mapping")

    merged = dict(model_kwargs)
    for key in SAMPLING_KEYS:
        if key in merged and _is_empty(merged[key]):
            merged.pop(key, None)
    merged.update(_normalized_sampling_from_kwargs(model_kwargs, source=source))

    if sampling_overrides:
        for key in SAMPLING_KEYS:
            if key in sampling_overrides:
                merged[key] = sampling_overrides[key]
    return merged
