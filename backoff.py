"""
Backoff logic was removed from `new_agent`.

This module is intentionally kept as a tiny stub to avoid breaking any external
imports, but it no longer performs any evaluation or rollback.
"""


def backoff(_raw_messages: list) -> int:
    return -1
