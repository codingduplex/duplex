#!/usr/bin/env python3
"""
Standalone API key checker for Dashscope OpenAI-compatible endpoint.

No dependency on minisweagent/litellm. Uses Python stdlib only.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request


# Copied from config.py
MODEL_NAME = "dashscope/qwen3-coder-plus"
MODEL_KWARGS = {
    "api_base": "",  # Configure your API base URL here
    "custom_model_max_tokens": 1000000,
    "max_input_tokens": 997952,
    "max_output_tokens": 65536,
    "temperature": 0.9,
}
API_KEYS = []  # Add your API keys here


def _mask_key(key: str) -> str:
    if len(key) <= 12:
        return key
    return f"{key[:6]}...{key[-4:]}"


def _model_for_openai_compatible(name: str) -> str:
    # litellm uses provider-prefixed name like "dashscope/xxx".
    # Direct OpenAI-compatible API should use the raw model id.
    if "/" in name:
        provider, raw_name = name.split("/", 1)
        if provider == "dashscope" and raw_name:
            return raw_name
    return name


def _check_key(api_key: str) -> tuple[bool, str]:
    api_base = MODEL_KWARGS["api_base"].rstrip("/")
    url = f"{api_base}/chat/completions"
    payload = {
        "model": _model_for_openai_compatible(MODEL_NAME),
        "messages": [{"role": "user", "content": "Reply with OK"}],
        "temperature": MODEL_KWARGS.get("temperature", 0.9),
        # Keep the request minimal to reduce cost.
        "max_tokens": 1,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            _ = resp.read()
            if 200 <= resp.status < 300:
                return True, f"HTTP {resp.status}"
            return False, f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            detail = str(exc)
        detail = " ".join(detail.split())
        return False, f"HTTP {exc.code}: {detail[:200]}"
    except Exception as exc:  # noqa: BLE001
        detail = " ".join(str(exc).split())
        return False, detail[:200]


def main() -> int:
    print(f"Checking {len(API_KEYS)} keys")
    print(f"Model (config): {MODEL_NAME}")
    print(f"Model (request): {_model_for_openai_compatible(MODEL_NAME)}")
    print(f"API base: {MODEL_KWARGS['api_base']}")

    valid_keys: list[str] = []
    for idx, key in enumerate(API_KEYS, start=1):
        ok, detail = _check_key(key)
        if ok:
            print(f"[{idx}] {_mask_key(key)} VALID ({detail})")
            valid_keys.append(key)
        else:
            print(f"[{idx}] {_mask_key(key)} INVALID ({detail})")

    print(f"\nSummary: {len(valid_keys)}/{len(API_KEYS)} valid")
    if valid_keys:
        print("Valid keys:")
        for key in valid_keys:
            print(key)
    return 0 if valid_keys else 1


if __name__ == "__main__":
    sys.exit(main())
