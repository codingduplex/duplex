from __future__ import annotations

from dataclasses import dataclass
from typing import Any


EARLIER_CONTEXT_TRIMMED_MARKER = "[Earlier context was trimmed to stay within the context budget.]"
LATER_CONTENT_TRIMMED_MARKER = "[Later content was trimmed to stay within the context budget.]"
DEFAULT_CONTEXT_BUDGET_RATIO = 0.80


@dataclass
class ContextTrimState:
    max_input_tokens: int | None = None
    last_prompt_tokens: int | None = None
    last_prompt_chars: int | None = None


def clone_trim_state(state: ContextTrimState | None) -> ContextTrimState:
    if state is None:
        return ContextTrimState()
    return ContextTrimState(
        max_input_tokens=state.max_input_tokens,
        last_prompt_tokens=state.last_prompt_tokens,
        last_prompt_chars=state.last_prompt_chars,
    )


def count_message_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        total += len(str(message.get("content", "")))
    return total


def _coerce_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        coerced = int(value)
    except Exception:
        return None
    if coerced <= 0:
        return None
    return coerced


def _extract_prompt_tokens(response: dict[str, Any]) -> int | None:
    extra = response.get("extra")
    if isinstance(extra, dict):
        response_meta = extra.get("response")
        if isinstance(response_meta, dict):
            usage = response_meta.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = _coerce_positive_int(usage.get("prompt_tokens"))
                if prompt_tokens is not None:
                    return prompt_tokens

    usage = response.get("usage")
    if isinstance(usage, dict):
        return _coerce_positive_int(usage.get("prompt_tokens"))
    return None


def update_trim_state_from_response(
    state: ContextTrimState | None,
    *,
    response: dict[str, Any],
    sent_messages: list[dict[str, Any]],
) -> None:
    if state is None:
        return
    prompt_tokens = _extract_prompt_tokens(response)
    if prompt_tokens is None:
        return
    prompt_chars = count_message_chars(sent_messages)
    if prompt_chars <= 0:
        return
    state.last_prompt_tokens = prompt_tokens
    state.last_prompt_chars = prompt_chars


def _trim_tail_preserve_head(*, text: str, budget: int, marker: str) -> str:
    if budget <= 0:
        return ""
    if len(text) <= budget:
        return text

    suffix = "\n" + marker
    if budget <= len(suffix):
        return marker[:budget]
    kept = budget - len(suffix)
    return text[:kept] + suffix


def prepare_messages_for_query(
    messages: list[dict[str, Any]],
    *,
    state: ContextTrimState | None,
    budget_ratio: float = DEFAULT_CONTEXT_BUDGET_RATIO,
) -> list[dict[str, Any]]:
    if state is None:
        return [dict(message) for message in messages]

    max_input_tokens = _coerce_positive_int(state.max_input_tokens)
    last_prompt_tokens = _coerce_positive_int(state.last_prompt_tokens)
    last_prompt_chars = _coerce_positive_int(state.last_prompt_chars)
    cloned = [dict(message) for message in messages]

    if (
        max_input_tokens is None
        or last_prompt_tokens is None
        or last_prompt_chars is None
        or last_prompt_chars <= 0
    ):
        return cloned

    allowed_tokens = int(max_input_tokens * float(budget_ratio))
    if allowed_tokens <= 0:
        return cloned

    current_chars = count_message_chars(cloned)
    estimated_tokens = (last_prompt_tokens * current_chars) / last_prompt_chars
    if estimated_tokens <= allowed_tokens:
        return cloned

    allowed_chars = int((allowed_tokens * last_prompt_chars) / last_prompt_tokens)
    if allowed_chars <= 0:
        return cloned

    first_non_system_idx: int | None = None
    system_indices: set[int] = set()
    for idx, message in enumerate(cloned):
        role = str(message.get("role", ""))
        if role == "system":
            system_indices.add(idx)
            continue
        if first_non_system_idx is None:
            first_non_system_idx = idx
            break

    if first_non_system_idx is None:
        return cloned

    first_content = str(cloned[first_non_system_idx].get("content", ""))
    system_chars = sum(
        len(str(cloned[idx].get("content", "")))
        for idx in range(len(cloned))
        if idx in system_indices
    )
    removable_indices = [
        idx
        for idx, message in enumerate(cloned)
        if idx != first_non_system_idx and str(message.get("role", "")) != "system"
    ]

    preserved_chars = system_chars + len(first_content)
    if preserved_chars > allowed_chars:
        remaining_for_first = max(0, allowed_chars - system_chars)
        cloned[first_non_system_idx]["content"] = _trim_tail_preserve_head(
            text=first_content,
            budget=remaining_for_first,
            marker=LATER_CONTENT_TRIMMED_MARKER,
        )
        keep_indices = system_indices | {first_non_system_idx}
        return [message for idx, message in enumerate(cloned) if idx in keep_indices]

    total_chars = current_chars
    deleted_indices: set[int] = set()
    marker_attached = False

    for idx in removable_indices:
        if total_chars <= allowed_chars:
            break
        content = str(cloned[idx].get("content", ""))
        remaining_after_delete = total_chars - len(content)
        if remaining_after_delete >= allowed_chars:
            deleted_indices.add(idx)
            total_chars = remaining_after_delete
            continue

        need_to_remove = total_chars - allowed_chars
        if need_to_remove <= 0:
            break
        keep_tail = max(0, len(content) - need_to_remove - len(EARLIER_CONTEXT_TRIMMED_MARKER) - 1)
        if keep_tail > 0:
            cloned[idx]["content"] = EARLIER_CONTEXT_TRIMMED_MARKER + "\n" + content[-keep_tail:]
        else:
            cloned[idx]["content"] = EARLIER_CONTEXT_TRIMMED_MARKER
        total_chars = total_chars - len(content) + len(str(cloned[idx]["content"]))
        marker_attached = True
        break

    trimmed = [message for idx, message in enumerate(cloned) if idx not in deleted_indices]

    if deleted_indices and not marker_attached:
        first_trimmed_content = str(trimmed[first_non_system_idx].get("content", ""))
        remaining_for_first = max(
            0,
            allowed_chars - (count_message_chars(trimmed) - len(first_trimmed_content)),
        )
        trimmed[first_non_system_idx]["content"] = _trim_tail_preserve_head(
            text=first_trimmed_content,
            budget=remaining_for_first,
            marker=EARLIER_CONTEXT_TRIMMED_MARKER,
        )

    return trimmed
