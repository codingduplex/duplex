from __future__ import annotations

import re
from typing import Iterable


def _normalize_outer_newlines(body: str) -> str:
    if body.startswith("\r\n"):
        body = body[2:]
    elif body.startswith("\n"):
        body = body[1:]

    if body.endswith("\r\n"):
        body = body[:-2]
    elif body.endswith("\n"):
        body = body[:-1]
    return body


def _tail_has_only_ignorable_closing_tags(tail: str, tag_pattern: str) -> bool:
    if not tail:
        return True
    ignorable_tail_re = re.compile(rf"(?:\s*</(?:{tag_pattern})>\s*)*")
    return ignorable_tail_re.fullmatch(tail) is not None


def extract_xml_tag_pair(
    text: str,
    allowed_tags: Iterable[str],
    *,
    prefer_last_open: bool = False,
    missing_open_error: str = "No action tag found",
    trailing_text_error: str = "Extra content after the closing tag",
    empty_body_error: str | None = None,
) -> tuple[str, str]:
    tags = tuple(dict.fromkeys(str(tag) for tag in allowed_tags))
    if not tags:
        raise ValueError("No allowed tags configured")

    tag_pattern = "|".join(re.escape(tag) for tag in tags)
    open_re = re.compile(rf"<({tag_pattern})>")
    token_re = re.compile(rf"</?({tag_pattern})>")

    open_matches = list(open_re.finditer(text))
    if not open_matches:
        raise ValueError(missing_open_error)

    open_m = open_matches[-1] if prefer_last_open else open_matches[0]
    tag = open_m.group(1)
    stack = [tag]
    body_end = len(text)
    outer_close_end: int | None = None

    for token_m in token_re.finditer(text, pos=open_m.end()):
        token_text = token_m.group(0)
        token_tag = token_m.group(1)
        is_close = token_text.startswith("</")

        if not is_close:
            stack.append(token_tag)
            continue

        if token_tag not in stack:
            continue

        while stack:
            popped = stack.pop()
            if popped == token_tag:
                break

        if not stack:
            body_end = token_m.start()
            outer_close_end = token_m.end()
            break

    if outer_close_end is not None and not _tail_has_only_ignorable_closing_tags(
        text[outer_close_end:], tag_pattern
    ):
        raise ValueError(trailing_text_error)

    body = _normalize_outer_newlines(text[open_m.end() : body_end]).strip()
    if empty_body_error is not None and not body:
        raise ValueError(empty_body_error)
    return tag, body
