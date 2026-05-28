from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

from .global_budget import BudgetedModelProxy, GlobalBudgetExceeded
from .llm_failure_context import extract_effective_response_text


def _truncate(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit]


def _resolve_litellm_model_registry(raw_registry: Any) -> str | None:
    if not isinstance(raw_registry, str):
        return None
    trimmed = raw_registry.strip()
    if not trimmed:
        return None

    registry_path = Path(trimmed)
    if not registry_path.is_absolute():
        registry_path = (Path(__file__).resolve().parents[1] / registry_path).resolve()
    return str(registry_path)


def _build_excerpt(path: Path, anchors: list[str], *, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return f"[unavailable: {path}]"

    intervals: list[tuple[int, int]] = []
    radius = 24
    for anchor in anchors:
        idx = next((i for i, line in enumerate(lines) if anchor in line), None)
        if idx is None:
            continue
        start = max(0, idx - radius)
        end = min(len(lines), idx + radius + 1)
        intervals.append((start, end))

    if not intervals:
        excerpt = "\n".join(lines[: min(len(lines), 80)])
        return _truncate(excerpt, max_chars)

    intervals.sort()
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))

    out_lines: list[str] = [f"# Source: {path.name}"]
    for start, end in merged:
        out_lines.append(f"# --- lines {start + 1}-{end} ---")
        for line_no in range(start, end):
            out_lines.append(f"{line_no + 1:4d}: {lines[line_no]}")

    return _truncate("\n".join(out_lines), max_chars)


class FormatJudge:
    def __init__(
        self,
        *,
        model: Any,
        max_bad_output_chars: int = 3000,
        max_parser_context_chars: int = 4000,
        max_advice_chars: int = 800,
    ):
        self.model = model
        self.max_bad_output_chars = int(max_bad_output_chars)
        self.max_parser_context_chars = int(max_parser_context_chars)
        self.max_advice_chars = int(max_advice_chars)
        self._cache: dict[str, str] = {}

        root = Path(__file__).resolve().parents[1]
        root_ctx = _build_excerpt(
            root / "agent.py",
            anchors=[
                "_NON_FINAL_ACTION_TAGS",
                "_FINAL_ACTION_TAGS",
                "def _format_hint_for_stage",
                "def parse_action",
            ],
            max_chars=max(1, self.max_parser_context_chars // 2),
        )
        modify_ctx = _build_excerpt(
            root / "subagents" / "modify_runner.py",
            anchors=[
                "_TAG_ONLY_FORMAT_HINT",
                "def _extract_outer_tag_block",
                "def _parse_action_from_text",
            ],
            max_chars=max(1, self.max_parser_context_chars // 2),
        )
        self._parser_context: dict[str, str] = {
            "root": _truncate(root_ctx, self.max_parser_context_chars),
            "modify": _truncate(modify_ctx, self.max_parser_context_chars),
        }
        parser_version_blob = self._parser_context["root"] + "\n" + self._parser_context["modify"]
        self._parser_context_version = hashlib.sha256(
            parser_version_blob.encode("utf-8", errors="ignore")
        ).hexdigest()

    def _cache_key(self, *, agent_kind: str, deterministic_reason: str, bad_output_prefix: str) -> str:
        payload = (
            f"{agent_kind}\n{deterministic_reason}\n{bad_output_prefix}\n{self._parser_context_version}"
        )
        return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()

    def _normalize_advice(self, raw: str) -> str:
        text = (raw or "").strip()
        if not text:
            return ""
        if text.startswith("```"):
            stripped = text.strip("`").strip()
            if stripped:
                text = stripped
        text = _truncate(text, self.max_advice_chars).strip()
        return text

    def suggest(
        self,
        *,
        agent_kind: str,
        bad_output: str,
        deterministic_reason: str,
        base_hint: str,
    ) -> str:
        if not self.model:
            return ""

        kind = "modify" if agent_kind == "modify" else "root"
        bad_output_trimmed = _truncate((bad_output or "").strip(), self.max_bad_output_chars)
        deterministic_reason_trimmed = _truncate((deterministic_reason or "").strip(), 512)
        base_hint_trimmed = _truncate((base_hint or "").strip(), 1200)
        parser_context = self._parser_context.get(kind, "")

        key = self._cache_key(
            agent_kind=kind,
            deterministic_reason=deterministic_reason_trimmed,
            bad_output_prefix=bad_output_trimmed[:800],
        )
        if key in self._cache:
            return self._cache[key]

        system_prompt = (
            "You are a strict formatter judge. Analyze why an agent response failed a parser format check. "
            "Return concise, actionable advice in English as 2-4 short bullet points."
        )
        user_prompt = "\n".join(
            [
                f"Agent kind: {kind}",
                "Deterministic parser reason:",
                deterministic_reason_trimmed or "(none)",
                "",
                "Invalid agent output:",
                bad_output_trimmed or "(empty)",
                "",
                "Current base format hint:",
                base_hint_trimmed or "(empty)",
                "",
                "Parser code excerpt:",
                parser_context or "(unavailable)",
                "",
                "Requirements:",
                "- Explain why the format is rejected.",
                "- Tell exactly what to change in the next response format.",
                "- Keep advice short.",
            ]
        )
        try:
            response = self.model.query(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )
            content = ""
            if isinstance(response, dict):
                content = extract_effective_response_text(response)
            advice = self._normalize_advice(content)
        except GlobalBudgetExceeded:
            raise
        except Exception:
            return ""

        if not advice:
            return ""
        self._cache[key] = advice
        return advice


def build_format_judge_from_config(config: dict[str, Any] | None) -> FormatJudge | None:
    cfg = config or {}
    if not bool(cfg.get("enabled", False)):
        return None

    model_name = cfg.get("model_name")
    model_kwargs = cfg.get("model_kwargs")
    raw_keys = cfg.get("keys")
    litellm_model_registry = _resolve_litellm_model_registry(
        cfg.get("litellm_model_registry")
    )
    if not isinstance(model_name, str) or not model_name.strip():
        return None
    if not isinstance(model_kwargs, dict):
        return None
    if not isinstance(raw_keys, list):
        return None

    keys = [str(k).strip() for k in raw_keys if str(k).strip()]
    if not keys:
        return None

    try:
        from minisweagent.models.litellm_model import LitellmModel
    except Exception:
        return None

    try:
        api_key = random.choice(keys)
        inner_model = LitellmModel(
            model_name=model_name,
            model_kwargs={**model_kwargs, "api_key": api_key},
            litellm_model_registry=litellm_model_registry,
        )
        model = BudgetedModelProxy(
            inner_model,
            component="format_judge",
            count_towards_step=False,
        )
    except Exception:
        return None

    return FormatJudge(
        model=model,
        max_bad_output_chars=int(cfg.get("max_bad_output_chars", 3000)),
        max_parser_context_chars=int(cfg.get("max_parser_context_chars", 4000)),
        max_advice_chars=int(cfg.get("max_advice_chars", 800)),
    )
