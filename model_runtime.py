from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from minisweagent.models.litellm_model import LitellmModel

from model_sampling import build_model_kwargs_with_sampling


@dataclass(frozen=True)
class ActiveModelConfig:
    model_name: str
    model_kwargs: dict[str, Any]
    litellm_model_registry: str | None


def _resolve_litellm_model_registry(raw_registry: Any) -> str | None:
    if not isinstance(raw_registry, str):
        return None
    trimmed = raw_registry.strip()
    if not trimmed:
        return None

    registry_path = Path(trimmed)
    if not registry_path.is_absolute():
        registry_path = (Path(__file__).resolve().parent / registry_path).resolve()
    return str(registry_path)


@lru_cache(maxsize=8)
def _load_litellm_model_registry(path: str) -> dict[str, Any]:
    registry_path = Path(path)
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return raw


def _coerce_positive_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = int(raw)
    except Exception:
        return None
    if value <= 0:
        return None
    return value


def _resolve_registry_max_input_tokens(
    *,
    model_name: str,
    litellm_model_registry: str | None,
) -> int | None:
    registry_path = _resolve_litellm_model_registry(litellm_model_registry)
    if registry_path is None:
        return None
    registry = _load_litellm_model_registry(registry_path)
    model_info = registry.get(str(model_name).strip())
    if not isinstance(model_info, Mapping):
        return None
    return _coerce_positive_int(model_info.get("max_input_tokens"))


def _resolve_litellm_builtin_model_info(model_name: str) -> Mapping[str, Any] | None:
    try:
        litellm = importlib.import_module("litellm")
    except Exception:
        return None

    get_model_info = getattr(litellm, "get_model_info", None)
    if callable(get_model_info):
        for args, kwargs in (
            ((model_name,), {}),
            ((), {"model": model_name}),
            ((), {"model_name": model_name}),
        ):
            try:
                info = get_model_info(*args, **kwargs)
            except TypeError:
                continue
            except Exception:
                info = None
            if isinstance(info, Mapping):
                return info

    for attr_name in ("model_cost", "model_cost_map"):
        raw = getattr(litellm, attr_name, None)
        if not isinstance(raw, Mapping):
            continue
        info = raw.get(str(model_name).strip())
        if isinstance(info, Mapping):
            return info
    return None


def _resolve_litellm_builtin_max_input_tokens(model_name: str) -> int | None:
    info = _resolve_litellm_builtin_model_info(model_name)
    if not isinstance(info, Mapping):
        return None
    for key in (
        "max_input_tokens",
        "max_input_token",
        "max_input_context_length",
        "input_context_window",
        "max_tokens",
        "context_window",
    ):
        value = _coerce_positive_int(info.get(key))
        if value is not None:
            return value
    return None


def _resolve_model_kwargs_max_input_tokens(model_kwargs: Mapping[str, Any] | None) -> int | None:
    if not isinstance(model_kwargs, Mapping):
        return None
    for key in ("max_input_tokens", "custom_model_max_tokens", "max_tokens"):
        value = _coerce_positive_int(model_kwargs.get(key))
        if value is not None:
            return value
    return None


def resolve_model_max_input_tokens(
    *,
    model_name: str,
    litellm_model_registry: str | None,
    model_kwargs: Mapping[str, Any] | None = None,
) -> int | None:
    value = _resolve_registry_max_input_tokens(
        model_name=model_name,
        litellm_model_registry=litellm_model_registry,
    )
    if value is not None:
        return value
    value = _resolve_litellm_builtin_max_input_tokens(model_name)
    if value is not None:
        return value
    return _resolve_model_kwargs_max_input_tokens(model_kwargs)


def resolve_active_model_config(
    meta_agent_config: Mapping[str, Any],
    *,
    sampling_overrides: Mapping[str, Any] | None = None,
    source: str = "meta_agent_config['model']['model_kwargs']",
    model_name_override: str | None = None,
) -> ActiveModelConfig:
    model_cfg = meta_agent_config.get("model") or {}
    if not isinstance(model_cfg, Mapping):
        raise ValueError("meta_agent_config['model'] must be a mapping")

    raw_model_name = model_name_override if model_name_override is not None else model_cfg.get("model_name", "")
    model_name = str(raw_model_name).strip()
    if not model_name:
        raise ValueError("meta_agent_config['model']['model_name'] must be non-empty")

    model_kwargs = model_cfg.get("model_kwargs")
    if not isinstance(model_kwargs, Mapping):
        raise ValueError("meta_agent_config['model']['model_kwargs'] must be a mapping")

    litellm_model_registry = _resolve_litellm_model_registry(model_cfg.get("litellm_model_registry"))
    merged_kwargs = build_model_kwargs_with_sampling(
        model_kwargs,
        sampling_overrides,
        source=source,
    )

    return ActiveModelConfig(
        model_name=model_name,
        model_kwargs=merged_kwargs,
        litellm_model_registry=litellm_model_registry,
    )


def build_litellm_model_from_active_config(
    meta_agent_config: Mapping[str, Any],
    api_key: str,
    *,
    sampling_overrides: Mapping[str, Any] | None = None,
    source: str = "meta_agent_config['model']['model_kwargs']",
    cost_tracking: str = "default",
    model_name_override: str | None = None,
    model_class: type[LitellmModel] = LitellmModel,
) -> Any:
    resolved = resolve_active_model_config(
        meta_agent_config,
        sampling_overrides=sampling_overrides,
        source=source,
        model_name_override=model_name_override,
    )
    return model_class(
        model_name=resolved.model_name,
        model_kwargs={**resolved.model_kwargs, "api_key": api_key},
        litellm_model_registry=resolved.litellm_model_registry,
        cost_tracking=cost_tracking,
    )
