from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import yaml
from jinja2 import Template

from .git_snapshot import GitSnapshot, restore_snapshot
from .context_trim import (
    ContextTrimState,
    prepare_messages_for_query,
    update_trim_state_from_response,
)
from .global_budget import GlobalBudgetExceeded
from .llm_failure_context import extract_effective_response_text
from .xml_tag_parser import extract_xml_tag_pair


ExecCommand = Callable[[str], tuple[int, bytes]]

_FORCED_ADVICE_SHOULD_NOT = "Do not repeat the same failing trajectory that just led to termination or looping."
_FORCED_ADVICE_SHOULD_DO = (
    "Use the latest failure evidence to choose a different strategy, then run a focused verification step."
)


class _BackoffFormatError(ValueError):
    """Raised for backoff judgement XML/YAML/field-format validation errors."""


@dataclass(frozen=True)
class BackoffCheckpoint:
    step: int
    snapshot: GitSnapshot
    message_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BackoffDecision:
    decision: Literal["keep", "rollback"]
    rollback_to_step: int | None
    reason: str
    raw_output: str
    advice_should_not: str = ""
    advice_should_do: str = ""
    forced: bool = False


def resolve_advice_texts(decision: BackoffDecision) -> tuple[str, str]:
    should_not = decision.advice_should_not.strip()
    should_do = decision.advice_should_do.strip()
    if not should_not:
        should_not = _FORCED_ADVICE_SHOULD_NOT
    if not should_do:
        should_do = _FORCED_ADVICE_SHOULD_DO
    return should_not, should_do


@dataclass(frozen=True)
class BackoffOutcome:
    decision: BackoffDecision
    rolled_back: bool
    target_step: int | None


class BackoffEvaluator:
    def __init__(
        self,
        *,
        model: Any,
        format_judge: Any | None = None,
        system_template: str = "",
        user_template: str = "",
        prompt_template: str | None = None,
        max_retries: int = 3,
        max_input_tokens: int | None = None,
    ):
        self.model = model
        self.format_judge = format_judge
        legacy_template = (prompt_template or "").strip()
        self.system_template = system_template.strip() or "You are a strict backoff evaluator."
        self.user_template = user_template.strip() or legacy_template
        if not self.user_template:
            raise ValueError("BackoffEvaluator user_template cannot be empty")
        self.max_retries = max(1, int(max_retries))
        self._trim_state = ContextTrimState(max_input_tokens=max_input_tokens)

    @staticmethod
    def _is_format_error(error: Exception) -> bool:
        return isinstance(error, _BackoffFormatError)

    def _format_retry_base_hint(self) -> str:
        return (
            "Reply with exactly one <backoff_judgement> block.\n"
            "Format requirements:\n"
            "- Include a THOUGHT section before the judgement block.\n"
            "- Preferred thought format is `THOUGHT: ...`; `<thought>...</thought>` is also accepted.\n"
            "- The parser reads the LAST <backoff_judgement> ... </backoff_judgement> block.\n"
            "- Do not output any text after the closing </backoff_judgement> of that last block.\n"
            "- decision must be keep or rollback.\n"
            "- decision must appear before reason.\n"
            "- If decision=rollback: rollback_to_step is required and must be in candidate steps.\n"
            "- If decision=rollback: agent_advice.should_not and agent_advice.should_do are required."
        )

    def _build_format_retry_feedback(
        self,
        *,
        bad_output: str,
        deterministic_reason: str,
    ) -> str:
        base_hint = self._format_retry_base_hint()
        if self.format_judge is None:
            return f"{base_hint}\nParser reason: {deterministic_reason}"

        try:
            advice = self.format_judge.suggest(
                agent_kind="root",
                bad_output=bad_output,
                deterministic_reason=f"backoff parse error: {deterministic_reason}",
                base_hint=base_hint,
            )
        except GlobalBudgetExceeded:
            raise
        except Exception:
            advice = ""

        if not advice:
            return f"{base_hint}\nParser reason: {deterministic_reason}"
        preface = "The following is an LLM judge analysis of why your previous response was rejected for formatting:"
        return f"{base_hint}\nParser reason: {deterministic_reason}\n{preface}\n{advice}"

    def _extract_block(self, text: str) -> str:
        try:
            _tag, body = extract_xml_tag_pair(
                text,
                ("backoff_judgement",),
                prefer_last_open=True,
                missing_open_error="missing <backoff_judgement> opening tag",
                trailing_text_error="unexpected content after </backoff_judgement>",
                empty_body_error="empty <backoff_judgement> body",
            )
        except ValueError as exc:
            raise _BackoffFormatError(str(exc)) from exc
        return body

    def _parse_decision(self, raw_output: str, candidate_steps: list[int]) -> BackoffDecision:
        body = self._extract_block(raw_output)
        decision_m = re.search(r"^[ \t]*decision\s*:", body, re.MULTILINE)
        if decision_m is None:
            raise _BackoffFormatError("field 'decision' is required")
        reason_m = re.search(r"^[ \t]*reason\s*:", body, re.MULTILINE)
        if reason_m is not None and decision_m.start() > reason_m.start():
            raise _BackoffFormatError("field 'decision' must appear before field 'reason'")

        try:
            parsed = yaml.safe_load(body)
        except yaml.YAMLError as exc:
            raise _BackoffFormatError(f"invalid YAML in <backoff_judgement>: {exc}") from exc
        if not isinstance(parsed, dict):
            raise _BackoffFormatError("backoff judgement YAML body must be a mapping")

        decision_raw = parsed.get("decision")
        if not isinstance(decision_raw, str):
            raise _BackoffFormatError("field 'decision' must be a string")
        decision = decision_raw.strip().lower()
        if decision not in ("keep", "rollback"):
            raise _BackoffFormatError("field 'decision' must be one of: keep, rollback")

        reason_raw = parsed.get("reason", "")
        if reason_raw is None:
            reason_raw = ""
        if not isinstance(reason_raw, str):
            raise _BackoffFormatError("field 'reason' must be a string")
        reason = reason_raw.strip()

        rollback_to_step: int | None = None
        advice_should_not = ""
        advice_should_do = ""
        if decision == "rollback":
            raw_step = parsed.get("rollback_to_step")
            if raw_step is None:
                raise _BackoffFormatError("field 'rollback_to_step' is required when decision=rollback")
            if isinstance(raw_step, bool):
                raise _BackoffFormatError("field 'rollback_to_step' must be an integer")
            try:
                rollback_to_step = int(raw_step)
            except Exception as exc:
                raise _BackoffFormatError("field 'rollback_to_step' must be an integer") from exc
            if rollback_to_step not in set(candidate_steps):
                raise _BackoffFormatError(
                    f"rollback_to_step={rollback_to_step} is not in allowed candidate steps: {candidate_steps}"
                )

            advice_raw = parsed.get("agent_advice")
            if not isinstance(advice_raw, dict):
                raise _BackoffFormatError(
                    "field 'agent_advice' is required when decision=rollback and must be a mapping"
                )

            should_not_raw = advice_raw.get("should_not")
            if not isinstance(should_not_raw, str):
                raise _BackoffFormatError("field 'agent_advice.should_not' must be a string")
            advice_should_not = should_not_raw.strip()
            if not advice_should_not:
                raise _BackoffFormatError("field 'agent_advice.should_not' must be non-empty")

            should_do_raw = advice_raw.get("should_do")
            if not isinstance(should_do_raw, str):
                raise _BackoffFormatError("field 'agent_advice.should_do' must be a string")
            advice_should_do = should_do_raw.strip()
            if not advice_should_do:
                raise _BackoffFormatError("field 'agent_advice.should_do' must be non-empty")

        return BackoffDecision(
            decision=decision,
            rollback_to_step=rollback_to_step,
            reason=reason,
            advice_should_not=advice_should_not,
            advice_should_do=advice_should_do,
            raw_output=raw_output,
        )

    def evaluate(self, *, log_messages: list[dict[str, Any]], candidate_steps: list[int]) -> BackoffDecision:
        if not candidate_steps:
            raise ValueError("candidate_steps cannot be empty")

        log_text = yaml.safe_dump(
            log_messages,
            allow_unicode=False,
            sort_keys=False,
            default_flow_style=False,
        )
        render_vars = {
            "interaction_log": log_text,
            "candidate_steps": candidate_steps,
        }
        system_prompt = Template(self.system_template).render(**render_vars).strip()
        user_prompt = Template(self.user_template).render(**render_vars).strip()
        if not system_prompt:
            raise ValueError("backoff evaluator system prompt rendered empty")
        if not user_prompt:
            raise ValueError("backoff evaluator user prompt rendered empty")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        last_error: Exception | None = None
        last_raw_output: str = ""
        format_error_count = 0
        saw_non_format_error = False
        for _ in range(self.max_retries):
            raw_output = ""
            sent_messages = prepare_messages_for_query(
                messages,
                state=self._trim_state,
            )
            try:
                response = self.model.query(sent_messages)
                if not isinstance(response, dict):
                    raise RuntimeError("model response must be a dict")
                update_trim_state_from_response(
                    self._trim_state,
                    response=response,
                    sent_messages=sent_messages,
                )
                raw_output = extract_effective_response_text(response).strip()
                if not raw_output:
                    raise RuntimeError("model response content is empty")
                last_raw_output = raw_output
                return self._parse_decision(raw_output, candidate_steps)
            except GlobalBudgetExceeded:
                raise
            except Exception as e:
                last_error = e
                if not self._is_format_error(e):
                    saw_non_format_error = True
                    continue
                format_error_count += 1
                feedback = self._build_format_retry_feedback(
                    bad_output=raw_output,
                    deterministic_reason=str(getattr(e, "__cause__", None) or e),
                )
                if raw_output:
                    messages.append({"role": "assistant", "content": raw_output})
                messages.append({"role": "user", "content": feedback})
        if format_error_count > 0 and not saw_non_format_error:
            return BackoffDecision(
                decision="keep",
                rollback_to_step=None,
                reason=(
                    "format-retries-exhausted fallback keep: "
                    f"unable to parse backoff judgement after {self.max_retries} rounds"
                ),
                raw_output=last_raw_output,
            )
        details = f"backoff evaluation failed after {self.max_retries} retries: {last_error}"
        if last_raw_output:
            trimmed = last_raw_output
            if len(trimmed) > 3000:
                trimmed = trimmed[:3000] + "\n... [truncated]"
            details += f"\nlast_raw_output:\n{trimmed}"
        raise RuntimeError(details)


class BackoffController:
    def __init__(
        self,
        *,
        name: str,
        evaluator: BackoffEvaluator | None,
        check_interval_steps: int,
        window_steps: int,
        rollback_on_terminating_exception_min_steps: int,
    ):
        self.name = name
        self.evaluator = evaluator
        self.check_interval_steps = max(1, int(check_interval_steps))
        self.window_steps = max(1, int(window_steps))
        self.rollback_on_terminating_exception_min_steps = max(
            0, int(rollback_on_terminating_exception_min_steps)
        )
        self._checkpoints: list[BackoffCheckpoint] = []

    def reset(self) -> None:
        self._checkpoints = []

    def export_checkpoints(self) -> list[dict[str, Any]]:
        return [
            {
                "step": cp.step,
                "tree": cp.snapshot.tree,
                "message_count": cp.message_count,
                "metadata": dict(cp.metadata),
            }
            for cp in self._checkpoints
        ]

    def import_checkpoints(self, raw: list[dict[str, Any]]) -> None:
        restored: list[BackoffCheckpoint] = []
        for item in raw:
            step = int(item["step"])
            tree = str(item["tree"])
            message_count = int(item["message_count"])
            metadata = item.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise ValueError("checkpoint.metadata must be a mapping")
            restored.append(
                BackoffCheckpoint(
                    step=step,
                    snapshot=GitSnapshot(tree=tree),
                    message_count=message_count,
                    metadata=dict(metadata),
                )
            )
        self._checkpoints = sorted(restored, key=lambda x: x.step)

    def record_checkpoint(self, checkpoint: BackoffCheckpoint) -> None:
        self._checkpoints = [cp for cp in self._checkpoints if cp.step != checkpoint.step]
        self._checkpoints.append(checkpoint)
        self._checkpoints.sort(key=lambda x: x.step)

    def prune_after(self, step: int) -> None:
        self._checkpoints = [cp for cp in self._checkpoints if cp.step <= step]

    def get_checkpoint(self, step: int) -> BackoffCheckpoint:
        for cp in self._checkpoints:
            if cp.step == step:
                return cp
        raise ValueError(f"checkpoint step={step} not found in scope={self.name}")

    def checkpoint_steps(
        self, *, min_step: int | None = None, max_step: int | None = None
    ) -> list[int]:
        out: list[int] = []
        for cp in self._checkpoints:
            if min_step is not None and cp.step < min_step:
                continue
            if max_step is not None and cp.step > max_step:
                continue
            out.append(cp.step)
        return out

    def latest_step(self) -> int | None:
        if not self._checkpoints:
            return None
        return self._checkpoints[-1].step

    def should_run_periodic(self, current_step: int) -> bool:
        return current_step > 0 and current_step % self.check_interval_steps == 0

    def _slice_window_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        current_step: int,
        step_field: str,
    ) -> list[dict[str, Any]]:
        left = max(0, current_step - self.window_steps + 1)
        filtered = []
        for msg in messages:
            step_raw = msg.get(step_field)
            if step_raw is None:
                continue
            try:
                msg_step = int(step_raw)
            except Exception:
                continue
            if left <= msg_step <= current_step:
                filtered.append(msg)
        return filtered if filtered else messages

    def _apply_forced_min_rollback(
        self,
        *,
        decision: BackoffDecision,
        candidate_steps: list[int],
        current_step: int,
        min_step: int,
        force_min_rollback_steps: int,
    ) -> BackoffDecision:
        if force_min_rollback_steps <= 0:
            return decision

        required_max_step = current_step - force_min_rollback_steps
        if required_max_step < min_step:
            required_max_step = min_step

        eligible = [s for s in candidate_steps if min_step <= s <= required_max_step]
        if not eligible:
            raise ValueError(
                f"cannot satisfy forced min rollback in scope={self.name}; "
                f"candidate_steps={candidate_steps}, current_step={current_step}, "
                f"min_step={min_step}, force_min_rollback_steps={force_min_rollback_steps}"
            )
        forced_target = max(eligible)

        if decision.decision == "keep":
            reason = decision.reason.strip()
            if reason:
                reason += "\n"
            reason += "Forced rollback was applied due to terminating-exception policy."
            return BackoffDecision(
                decision="rollback",
                rollback_to_step=forced_target,
                reason=reason,
                advice_should_not=_FORCED_ADVICE_SHOULD_NOT,
                advice_should_do=_FORCED_ADVICE_SHOULD_DO,
                raw_output=decision.raw_output,
                forced=True,
            )

        target = decision.rollback_to_step
        if target is None:
            raise ValueError("rollback decision missing rollback_to_step")
        if target <= required_max_step:
            return decision

        reason = decision.reason.strip()
        if reason:
            reason += "\n"
        reason += (
            f"Rollback target was adjusted from {target} to {forced_target} "
            "to satisfy forced minimum rollback."
        )
        return BackoffDecision(
            decision="rollback",
            rollback_to_step=forced_target,
            reason=reason,
            advice_should_not=decision.advice_should_not,
            advice_should_do=decision.advice_should_do,
            raw_output=decision.raw_output,
            forced=True,
        )

    def decide(
        self,
        *,
        messages: list[dict[str, Any]],
        current_step: int,
        step_field: str,
        min_step: int,
        max_step: int | None = None,
        force_min_rollback_steps: int = 0,
        use_evaluator: bool = True,
        synthetic_keep_reason: str | None = None,
        synthetic_raw_output: str | None = None,
    ) -> BackoffDecision:
        candidate_steps = self.checkpoint_steps(min_step=min_step, max_step=max_step)
        if not candidate_steps:
            raise ValueError(
                f"no candidate checkpoints in scope={self.name}; min_step={min_step}, max_step={max_step}"
            )

        window_messages = self._slice_window_messages(
            messages=messages,
            current_step=current_step,
            step_field=step_field,
        )
        if not use_evaluator:
            reason = (synthetic_keep_reason or "").strip()
            if not reason:
                reason = "Backoff evaluator disabled by config; synthetic keep."
            raw_output = (synthetic_raw_output or "").strip()
            if not raw_output:
                reason_yaml = reason.replace("\n", "\n  ")
                raw_output = (
                    "<backoff_judgement>\n"
                    "decision: keep\n"
                    "reason: |\n"
                    f"  {reason_yaml}\n"
                    "</backoff_judgement>"
                )
            base_decision = BackoffDecision(
                decision="keep",
                rollback_to_step=None,
                reason=reason,
                raw_output=raw_output,
            )
        elif self.evaluator is None:
            base_decision = BackoffDecision(
                decision="keep",
                rollback_to_step=None,
                reason="Evaluator is not configured; default keep.",
                raw_output="",
            )
        else:
            base_decision = self.evaluator.evaluate(
                log_messages=window_messages,
                candidate_steps=candidate_steps,
            )

        return self._apply_forced_min_rollback(
            decision=base_decision,
            candidate_steps=candidate_steps,
            current_step=current_step,
            min_step=min_step,
            force_min_rollback_steps=force_min_rollback_steps,
        )

    def rollback(
        self,
        *,
        exec_command: ExecCommand,
        target_step: int,
        truncate_callback: Callable[[BackoffCheckpoint], None],
        restore_state_callback: Callable[[BackoffCheckpoint], None] | None = None,
    ) -> BackoffOutcome:
        checkpoint = self.get_checkpoint(target_step)
        restore_snapshot(exec_command, checkpoint.snapshot)
        truncate_callback(checkpoint)
        if restore_state_callback is not None:
            restore_state_callback(checkpoint)
        self.prune_after(target_step)
        return BackoffOutcome(
            decision=BackoffDecision(
                decision="rollback",
                rollback_to_step=target_step,
                reason="Rollback applied.",
                advice_should_not="",
                advice_should_do="",
                raw_output="",
            ),
            rolled_back=True,
            target_step=target_step,
        )
