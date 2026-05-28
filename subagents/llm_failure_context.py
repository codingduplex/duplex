from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from typing import Any


_MAX_RECURSION_DEPTH = 6
_CONTENT_LITERAL_RE = re.compile(
    r"""(['"])content\1\s*:\s*(?P<literal>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")""",
    re.DOTALL,
)


def _clean_nonempty_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    if not value.strip():
        return None
    return value


def extract_effective_response_text(response: dict[str, Any]) -> str:
    content = _clean_nonempty_text(response.get("content"))
    if content is not None:
        return content

    reasoning = _clean_nonempty_text(response.get("reasoning_content"))
    if reasoning is not None:
        return reasoning

    extra = response.get("extra")
    if isinstance(extra, Mapping):
        response_meta = extra.get("response")
        if isinstance(response_meta, Mapping):
            choices = response_meta.get("choices")
            if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes, bytearray)):
                for choice in choices:
                    if not isinstance(choice, Mapping):
                        continue
                    message = choice.get("message")
                    if not isinstance(message, Mapping):
                        continue

                    reasoning = _clean_nonempty_text(message.get("reasoning_content"))
                    if reasoning is not None:
                        return reasoning

                    provider_specific_fields = message.get("provider_specific_fields")
                    if isinstance(provider_specific_fields, Mapping):
                        reasoning = _clean_nonempty_text(provider_specific_fields.get("reasoning_content"))
                        if reasoning is not None:
                            return reasoning

    raw_content = response.get("content", "")
    if raw_content is None:
        return ""
    return str(raw_content)


def _extract_from_choices(choices: Any) -> str | None:
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes, bytearray)):
        return None
    for choice in choices:
        message: Any | None = None
        if isinstance(choice, Mapping):
            message = choice.get("message")
        else:
            message = getattr(choice, "message", None)
        if message is None:
            continue

        content: Any | None = None
        if isinstance(message, Mapping):
            content = message.get("content")
        else:
            content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content
    return None


def _extract_from_container(obj: Any) -> str | None:
    if isinstance(obj, Mapping):
        return _extract_from_choices(obj.get("choices"))
    return _extract_from_choices(getattr(obj, "choices", None))


def _extract_from_obj(obj: Any, *, depth: int, seen: set[int]) -> str | None:
    if depth > _MAX_RECURSION_DEPTH:
        return None
    if obj is None:
        return None
    if isinstance(obj, (str, bytes, bytearray, int, float, bool)):
        return None

    obj_id = id(obj)
    if obj_id in seen:
        return None
    seen.add(obj_id)

    direct = _extract_from_container(obj)
    if direct:
        return direct

    probe_names = (
        "response_object",
        "model_response_object",
        "received_args",
        "response",
        "data",
        "error",
        "args",
    )

    if isinstance(obj, Mapping):
        for name in probe_names:
            if name in obj:
                found = _extract_from_obj(obj[name], depth=depth + 1, seen=seen)
                if found:
                    return found
        for value in obj.values():
            found = _extract_from_obj(value, depth=depth + 1, seen=seen)
            if found:
                return found
        return None

    if isinstance(obj, Sequence):
        for item in obj:
            found = _extract_from_obj(item, depth=depth + 1, seen=seen)
            if found:
                return found
        return None

    for name in probe_names:
        value = getattr(obj, name, None)
        if value is None:
            continue
        found = _extract_from_obj(value, depth=depth + 1, seen=seen)
        if found:
            return found
    return None


def _extract_from_exception_text(text: str) -> str | None:
    matches: list[str] = []
    for match in _CONTENT_LITERAL_RE.finditer(text):
        literal = match.group("literal")
        try:
            parsed = ast.literal_eval(literal)
        except Exception:
            continue
        if isinstance(parsed, str) and parsed.strip():
            matches.append(parsed)
    if not matches:
        return None
    matches.sort(key=len, reverse=True)
    return matches[0]


def extract_assistant_content_from_exception(exc: Exception) -> str | None:
    for source in (exc, getattr(exc, "__dict__", None), getattr(exc, "args", None)):
        found = _extract_from_obj(source, depth=0, seen=set())
        if isinstance(found, str) and found.strip():
            return found

    text = str(exc)
    if text.strip():
        return _extract_from_exception_text(text)
    return None


def truncate_assistant_excerpt(text: str, limit: int) -> tuple[str, bool, int]:
    clean = str(text)
    original_len = len(clean)
    if limit <= 0 or original_len <= limit:
        return clean, False, original_len
    return clean[:limit], True, original_len


def format_truncation_notice(*, limit: int, original_len: int) -> str:
    return (
        "[Note: assistant content was truncated for backoff because it exceeded the configured limit "
        f"({limit} chars; original length {original_len} chars).]"
    )
