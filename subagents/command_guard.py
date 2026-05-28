from __future__ import annotations

import re

HIGH_RISK_PARTIAL_EDIT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "in-place editing command (sed -i/perl -i)",
        re.compile(r"\b(?:sed|perl)\b(?=[^\n;&|]*\s-i(?:\b|\s))"),
    ),
    ("interactive editor command", re.compile(r"\b(?:vi|vim|nvim|nano|emacs|ed|ex)\b")),
)


def detect_high_risk_partial_edit(command: str) -> str | None:
    text = command.strip()
    if not text:
        return None

    lowered = text.lower()
    for reason, pattern in HIGH_RISK_PARTIAL_EDIT_RULES:
        if pattern.search(lowered):
            return reason
    return None
