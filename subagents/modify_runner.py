from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Literal

from jinja2 import Template

from .backoff_loader import BackoffScopeConfig
from .global_budget import GlobalBudgetExceeded
from .backoff_runtime import (
    BackoffCheckpoint,
    BackoffController,
    BackoffDecision,
    BackoffEvaluator,
    resolve_advice_texts,
)
from .format_judge import FormatJudge
from .git_snapshot import GitSnapshotError, capture_snapshot
from .command_guard import detect_high_risk_partial_edit
from .context_trim import (
    ContextTrimState,
    prepare_messages_for_query,
    update_trim_state_from_response,
)
from .llm_failure_context import (
    extract_effective_response_text,
    extract_assistant_content_from_exception,
    format_truncation_notice,
    truncate_assistant_excerpt,
)
from .prompt_loader import load_prompt_spec
from .xml_tag_parser import extract_xml_tag_pair

try:
    from minisweagent.agents.default import (  # type: ignore
        NonTerminatingException,
        TerminatingException,
        ExecutionTimeoutError,
    )
except Exception:  # pragma: no cover
    class NonTerminatingException(Exception):
        pass

    class TerminatingException(Exception):
        pass

    class ExecutionTimeoutError(NonTerminatingException):
        pass

ActionType = Literal["exec_bash_cmd", "report", "ask_parent", "argue_parent"]
EventType = Literal["report", "ask_parent", "argue_parent"]


_TAG_ONLY_FORMAT_HINT = (
    "Reply with EXACTLY ONE of the following tag pairs: "
    "- <exec_bash_cmd> ... </exec_bash_cmd>\n"
    "- <report> ... </report>\n"
    "- <ask_parent> ... </ask_parent>\n"
    "- <argue_parent> ... </argue_parent>\n"
    "Allowed block types are: <exec_bash_cmd>, <report>, <ask_parent>, <argue_parent>.\n"
    "with the opening/closing tags on their own lines and no text after the closing tag."
)

_FORMAT_REFLECTION_HINT = (
    "Think about why your previous response was rejected due to formatting, "
    "then respond again with a strictly format-compliant tag pair."
)
_FORCED_ROLLBACK_NEXT_STEP_CONSTRAINT = (
    "Mandatory next-step constraint: Do not repeat or paraphrase the previous failed reasoning pattern; "
    "choose a materially different strategy and start with one concrete verification action."
)
_MODIFY_SYNTHETIC_PERIODIC_KEEP_REASON = (
    "Modify periodic backoff check is disabled by config; synthetic keep decision was used."
)
_MODIFY_SYNTHETIC_TE_KEEP_REASON = (
    "Modify terminating-exception backoff check is disabled by config; synthetic keep decision was used."
)
_MODIFY_SYNTHETIC_PERIODIC_KEEP_RAW_OUTPUT = (
    "<backoff_judgement>\n"
    "decision: keep\n"
    "reason: |\n"
    "  Modify periodic backoff check is disabled by config; synthetic keep decision was used.\n"
    "</backoff_judgement>"
)
_MODIFY_SYNTHETIC_TE_KEEP_RAW_OUTPUT = (
    "<backoff_judgement>\n"
    "decision: keep\n"
    "reason: |\n"
    "  Modify terminating-exception backoff check is disabled by config; synthetic keep decision was used.\n"
    "</backoff_judgement>"
)


def _build_child_dangerous_command_feedback(*, reason: str, command: str) -> str:
    return (
        "DANGEROUS OPERATION DETECTED. THIS IS STRICTLY FORBIDDEN.\n"
        "FORBIDDEN HIGH-RISK OPERATIONS:\n"
        "- sed -i / perl -i\n"
        "- interactive editors (vi/vim/nvim/nano/emacs/ed/ex)\n"
        "These operations can cause context and line-number drift, which leads to unstable edits.\n"
        "Please use ALLOWED editing operations (e.g., python scripts).\n"
        f"Blocked command reason: {reason}\n"
        f"Blocked command: {command}"
    )


@dataclass
class ParsedAction:
    action_type: ActionType
    exec_bash_cmd: str | None = None
    report: str | None = None
    ask_parent: str | None = None
    argue_parent: str | None = None


@dataclass(frozen=True)
class ChildEvent:
    event_type: EventType
    content: str


@dataclass
class ModifyRunnerState:
    messages: list[dict[str, str]]
    backoff_messages: list[dict[str, Any]]
    step_count: int
    started: bool
    depth: int
    agent_id: str
    parent_agent_id: str | None
    turn_index: int
    turn_floor_step: int
    checkpoints: list[dict[str, Any]]


def _render_template(tpl: str, **kwargs: Any) -> str:
    return Template(tpl).render(**kwargs)


def _extract_outer_tag_block(text: str) -> tuple[str, str]:
    return extract_xml_tag_pair(
        text,
        ("exec_bash_cmd", "report", "ask_parent", "argue_parent"),
        missing_open_error="No action tag found",
        trailing_text_error="Extra content after the closing tag",
    )


def _parse_action_from_text(text: str) -> ParsedAction:
    try:
        lang, body = _extract_outer_tag_block(text)
    except Exception as e:
        raise ValueError(_TAG_ONLY_FORMAT_HINT) from e

    if lang == "exec_bash_cmd":
        return ParsedAction(action_type="exec_bash_cmd", exec_bash_cmd=body)
    if lang == "report":
        return ParsedAction(action_type="report", report=body)
    if lang == "ask_parent":
        return ParsedAction(action_type="ask_parent", ask_parent=body)
    if lang == "argue_parent":
        return ParsedAction(action_type="argue_parent", argue_parent=body)
    raise ValueError(_TAG_ONLY_FORMAT_HINT)


class ModifyRunner:
    """
    Runs the modify child agent until it reports back to root.
    """

    def __init__(
        self,
        *,
        env: Any,
        model: Any,
        format_judge: FormatJudge | None = None,
        exec_command: Callable[[str], tuple[int, bytes]] | None = None,
        backoff_evaluator: BackoffEvaluator | None = None,
        backoff_scope_config: BackoffScopeConfig | None = None,
        assistant_excerpt_chars_on_query_error: int = 8192,
        enable_periodic_backoff_check: bool = True,
        enable_terminating_exception_backoff_check: bool = True,
        prompt_variant: str | None = None,
        max_input_tokens: int | None = None,
    ):
        self.env = env
        self.model = model
        self.format_judge = format_judge
        self.exec_command = exec_command
        self.spec = load_prompt_spec("modify", variant=prompt_variant)

        self.messages: list[dict[str, str]] = []
        self.backoff_messages: list[dict[str, Any]] = []
        self.step_count = 0
        self._started = False
        self._depth = 1
        self._agent_id = "modify-1"
        self._parent_agent_id = "root"
        self._log_sink: Callable[..., None] | None = None
        self.assistant_excerpt_chars_on_query_error = max(
            1, int(assistant_excerpt_chars_on_query_error)
        )
        self.enable_periodic_backoff_check = bool(enable_periodic_backoff_check)
        self.enable_terminating_exception_backoff_check = bool(
            enable_terminating_exception_backoff_check
        )
        self._trim_state = ContextTrimState(max_input_tokens=max_input_tokens)

        self.turn_index = 0
        self.turn_floor_step = 1

        scope_cfg = backoff_scope_config or BackoffScopeConfig(
            enabled=False,
            check_interval_steps=5,
            window_steps=15,
            rollback_on_terminating_exception_min_steps=1,
            rollback_failure_policy="terminate_immediately",
        )
        self.backoff_scope_config = scope_cfg

        if scope_cfg.enabled and exec_command is not None and backoff_evaluator is not None:
            self.backoff_controller: BackoffController | None = BackoffController(
                name="modify",
                evaluator=backoff_evaluator,
                check_interval_steps=scope_cfg.check_interval_steps,
                window_steps=scope_cfg.window_steps,
                rollback_on_terminating_exception_min_steps=(
                    scope_cfg.rollback_on_terminating_exception_min_steps
                ),
            )
        else:
            self.backoff_controller = None

    def _display_step_for_current_boundary(self) -> int:
        # Boundary-style step index exposed to backoff evaluator.
        # step_count=0 -> boundary step 1 (session start)
        return self.step_count + 1

    def _display_step_for_next_attempt(self) -> int:
        # Attempt step label is one step after current boundary.
        return self.step_count + 2

    def _append_backoff_message(self, *, role: str, content: str, step: int) -> None:
        self.backoff_messages.append({"role": role, "content": content, "step": step})

    def _log(
        self,
        *,
        role: str,
        content: str,
        message_kind: str,
        agent_local_step: int | None,
        **kwargs: Any,
    ) -> None:
        if self._log_sink is None:
            return
        self._log_sink(
            depth=self._depth,
            agent_id=self._agent_id,
            parent_agent_id=self._parent_agent_id,
            agent_type="modify",
            role=role,
            content=content,
            agent_local_step=agent_local_step,
            message_kind=message_kind,
            **kwargs,
        )

    def _capture_checkpoint(self, *, step: int) -> None:
        if self.backoff_controller is None:
            return
        if self.exec_command is None:
            raise TerminatingException("Internal error: modify backoff enabled without exec_command.")

        try:
            snapshot = capture_snapshot(self.exec_command, repo_path="/testbed")
        except GitSnapshotError as e:
            raise TerminatingException(
                "Internal infrastructure error: modify checkpoint snapshot failed.\n"
                f"{e}"
            )

        self.backoff_controller.record_checkpoint(
            BackoffCheckpoint(
                step=step,
                snapshot=snapshot,
                message_count=len(self.messages),
                metadata={
                    "backoff_message_count": len(self.backoff_messages),
                    "turn_index": self.turn_index,
                    "turn_floor_step": self.turn_floor_step,
                },
            )
        )

    def _restore_from_checkpoint(self, checkpoint: BackoffCheckpoint) -> None:
        self.messages = self.messages[: checkpoint.message_count]
        self.step_count = max(0, int(checkpoint.step) - 1)
        meta = checkpoint.metadata or {}
        backoff_count_raw = meta.get("backoff_message_count", checkpoint.message_count)
        try:
            backoff_count = int(backoff_count_raw)
        except Exception:
            backoff_count = checkpoint.message_count
        self.backoff_messages = self.backoff_messages[:backoff_count]
        try:
            self.turn_index = int(meta.get("turn_index", self.turn_index))
        except Exception:
            pass
        try:
            self.turn_floor_step = int(meta.get("turn_floor_step", self.turn_floor_step))
        except Exception:
            pass

    def _apply_rollback(self, *, target_step: int) -> None:
        if self.backoff_controller is None or self.exec_command is None:
            raise TerminatingException("Internal error: modify rollback requested but backoff is not configured.")
        self.backoff_controller.rollback(
            exec_command=self.exec_command,
            target_step=target_step,
            truncate_callback=self._restore_from_checkpoint,
        )

    def _append_modify_backoff_advice(self, *, decision: BackoffDecision, target_step: int) -> None:
        should_not, should_do = resolve_advice_texts(decision)
        reason = decision.reason.strip() or "Backoff evaluator requested rollback."
        forced_constraint = ""
        if decision.forced:
            forced_constraint = (
                "\nMandatory next-step constraint:\n"
                f"{_FORCED_ROLLBACK_NEXT_STEP_CONSTRAINT}"
            )
        content = (
            "[Backoff Guidance]\n"
            f"Rollback target step: {target_step}\n"
            "Reason:\n"
            f"{reason}\n"
            "Do NOT:\n"
            f"{should_not}\n"
            "Recommended:\n"
            f"{should_do}"
            f"{forced_constraint}"
        )
        current_step = self._display_step_for_current_boundary()
        self.messages.append({"role": "user", "content": content})
        self._append_backoff_message(role="user", content=content, step=current_step)
        self._log(
            role="user",
            content=content,
            agent_local_step=self.step_count,
            message_kind="backoff_advice",
        )

    def _log_modify_backoff_decision(
        self,
        *,
        scope: str,
        current_step: int,
        decision: BackoffDecision,
    ) -> None:
        content = (
            f"<backoff_llm_output scope=\"{scope}\" current_step=\"{current_step}\" status=\"success\">\n"
            "<raw_output>\n"
            f"{decision.raw_output.strip() or '(empty)'}\n"
            "</raw_output>\n"
            "<parsed_decision>\n"
            f"decision: {decision.decision}\n"
            f"rollback_to_step: {decision.rollback_to_step}\n"
            f"forced: {decision.forced}\n"
            "reason: |\n"
            f"  {(decision.reason or '').replace(chr(10), chr(10) + '  ')}\n"
            "advice_should_not: |\n"
            f"  {(decision.advice_should_not or '').replace(chr(10), chr(10) + '  ')}\n"
            "advice_should_do: |\n"
            f"  {(decision.advice_should_do or '').replace(chr(10), chr(10) + '  ')}\n"
            "</parsed_decision>\n"
            "</backoff_llm_output>"
        )
        self._log(
            role="assistant",
            content=content,
            agent_local_step=self.step_count,
            message_kind="backoff_llm_output",
        )

    def _log_modify_backoff_failure(self, *, scope: str, current_step: int, error: Exception) -> None:
        content = (
            f"<backoff_llm_output scope=\"{scope}\" current_step=\"{current_step}\" status=\"failure\">\n"
            f"{type(error).__name__}: {error}\n"
            "</backoff_llm_output>"
        )
        self._log(
            role="assistant",
            content=content,
            agent_local_step=self.step_count,
            message_kind="backoff_llm_output",
        )

    def _maybe_periodic_backoff(self) -> bool:
        if self.backoff_controller is None:
            return False

        current_step = self._display_step_for_current_boundary()
        if not self.backoff_controller.should_run_periodic(current_step):
            return False

        latest_step = self.backoff_controller.latest_step()
        max_step = latest_step if latest_step is not None else current_step
        try:
            decision = self.backoff_controller.decide(
                messages=self.backoff_messages,
                current_step=current_step,
                step_field="step",
                min_step=self.turn_floor_step,
                max_step=max_step,
                force_min_rollback_steps=0,
                use_evaluator=self.enable_periodic_backoff_check,
                synthetic_keep_reason=_MODIFY_SYNTHETIC_PERIODIC_KEEP_REASON,
                synthetic_raw_output=_MODIFY_SYNTHETIC_PERIODIC_KEEP_RAW_OUTPUT,
            )
        except GlobalBudgetExceeded:
            raise
        except Exception as e:
            self._log_modify_backoff_failure(
                scope="modify.periodic",
                current_step=current_step,
                error=e,
            )
            raise TerminatingException(
                "Modify periodic backoff decision failed.\n"
                f"{type(e).__name__}: {e}"
            )
        self._log_modify_backoff_decision(
            scope="modify.periodic",
            current_step=current_step,
            decision=decision,
        )

        if decision.decision == "keep":
            return False
        if decision.rollback_to_step is None:
            raise TerminatingException("Modify periodic backoff returned rollback without a target step.")

        self._apply_rollback(target_step=decision.rollback_to_step)
        self._append_modify_backoff_advice(
            decision=decision,
            target_step=decision.rollback_to_step,
        )
        return True

    def _handle_terminating_exception_backoff(
        self,
        *,
        current_step: int,
        exception_message: str,
    ) -> None:
        if self.backoff_controller is None:
            raise TerminatingException(exception_message)

        latest_step = self.backoff_controller.latest_step()
        if latest_step is None:
            raise TerminatingException(
                "Modify terminating exception encountered, but no checkpoint exists for rollback.\n"
                f"Original error: {exception_message}"
            )

        max_step = min(latest_step, current_step - 1)
        try:
            decision = self.backoff_controller.decide(
                messages=self.backoff_messages,
                current_step=current_step,
                step_field="step",
                min_step=self.turn_floor_step,
                max_step=max_step,
                force_min_rollback_steps=max(
                    1,
                    self.backoff_scope_config.rollback_on_terminating_exception_min_steps,
                ),
                use_evaluator=self.enable_terminating_exception_backoff_check,
                synthetic_keep_reason=_MODIFY_SYNTHETIC_TE_KEEP_REASON,
                synthetic_raw_output=_MODIFY_SYNTHETIC_TE_KEEP_RAW_OUTPUT,
            )
        except GlobalBudgetExceeded:
            raise
        except Exception as e:
            self._log_modify_backoff_failure(
                scope="modify.terminating_exception",
                current_step=current_step,
                error=e,
            )
            raise TerminatingException(
                "Modify terminating exception encountered, but rollback decision failed.\n"
                f"{type(e).__name__}: {e}\n"
                f"Original error: {exception_message}"
            )
        self._log_modify_backoff_decision(
            scope="modify.terminating_exception",
            current_step=current_step,
            decision=decision,
        )

        if decision.decision != "rollback" or decision.rollback_to_step is None:
            raise TerminatingException(
                "Modify terminating exception encountered, but no valid rollback decision was produced.\n"
                f"Original error: {exception_message}"
            )

        self._apply_rollback(target_step=decision.rollback_to_step)
        self._append_modify_backoff_advice(
            decision=decision,
            target_step=decision.rollback_to_step,
        )

    def export_state(self) -> ModifyRunnerState:
        checkpoints: list[dict[str, Any]] = []
        if self.backoff_controller is not None:
            checkpoints = self.backoff_controller.export_checkpoints()

        return ModifyRunnerState(
            messages=[dict(m) for m in self.messages],
            backoff_messages=[dict(m) for m in self.backoff_messages],
            step_count=self.step_count,
            started=self._started,
            depth=self._depth,
            agent_id=self._agent_id,
            parent_agent_id=self._parent_agent_id,
            turn_index=self.turn_index,
            turn_floor_step=self.turn_floor_step,
            checkpoints=checkpoints,
        )

    def import_state(
        self,
        state: ModifyRunnerState,
        *,
        log_sink: Callable[..., None] | None,
    ) -> None:
        self.messages = [dict(m) for m in state.messages]
        self.backoff_messages = [dict(m) for m in state.backoff_messages]
        self.step_count = int(state.step_count)
        self._started = bool(state.started)
        self._depth = int(state.depth)
        self._agent_id = str(state.agent_id)
        self._parent_agent_id = state.parent_agent_id
        self.turn_index = int(state.turn_index)
        self.turn_floor_step = int(state.turn_floor_step)
        self._log_sink = log_sink

        if self.backoff_controller is not None:
            self.backoff_controller.import_checkpoints(list(state.checkpoints))

    def start_session(
        self,
        *,
        packaged_task: str,
        depth: int,
        agent_id: str = "modify-1",
        parent_agent_id: str | None = "root",
        log_sink: Callable[..., None] | None = None,
    ) -> None:
        if self._started:
            raise RuntimeError("ModifyRunner session already started.")

        self._depth = depth
        self._agent_id = agent_id
        self._parent_agent_id = parent_agent_id
        self._log_sink = log_sink
        self.step_count = 0
        self._started = True
        self.turn_index = 0
        self.turn_floor_step = self._display_step_for_current_boundary()

        self.messages = [
            {"role": "system", "content": _render_template(self.spec.system_template)},
            {"role": "user", "content": _render_template(self.spec.instance_template, task=packaged_task)},
        ]
        self.backoff_messages = []
        init_step = self._display_step_for_current_boundary()
        self._append_backoff_message(role="system", content=self.messages[0]["content"], step=init_step)
        self._append_backoff_message(role="user", content=self.messages[1]["content"], step=init_step)

        if self.backoff_controller is not None:
            self.backoff_controller.reset()
        self._capture_checkpoint(step=init_step)

        self._log(
            role="system",
            content=self.messages[0]["content"],
            agent_local_step=0,
            message_kind="message",
        )
        self._log(
            role="user",
            content=self.messages[1]["content"],
            agent_local_step=0,
            message_kind="message",
        )

    def _append_parent_message(
        self,
        *,
        parent_message: str,
        parent_message_type: Literal["reply", "rework"],
    ) -> None:
        message = (parent_message or "").strip()
        if not message:
            return

        if parent_message_type == "reply":
            wrapped = f"<parent_reply>\n{message}\n</parent_reply>"
            kind = "child_reply"
        else:
            wrapped = f"<parent_rework_task>\n{message}\n</parent_rework_task>"
            kind = "child_rework"

        self.messages.append({"role": "user", "content": wrapped})
        parent_step = self._display_step_for_current_boundary()
        self._append_backoff_message(role="user", content=wrapped, step=parent_step)
        self._log(
            role="user",
            content=wrapped,
            agent_local_step=self.step_count,
            message_kind=kind,
        )

    def continue_until_event(
        self,
        *,
        parent_message: str | None = None,
        parent_message_type: Literal["reply", "rework"] | None = None,
    ) -> ChildEvent:
        if not self._started:
            raise RuntimeError("ModifyRunner session not started.")
        if parent_message is not None and parent_message_type is None:
            raise ValueError("parent_message_type is required when parent_message is provided.")

        self.turn_index += 1
        self.turn_floor_step = self._display_step_for_current_boundary()

        if parent_message is not None and parent_message_type is not None:
            self._append_parent_message(
                parent_message=parent_message,
                parent_message_type=parent_message_type,
            )

        while self.step_count < self.spec.step_limit:
            attempt_step = self._display_step_for_next_attempt()
            emitted_event: ChildEvent | None = None

            try:
                try:
                    sent_messages = prepare_messages_for_query(
                        self.messages,
                        state=self._trim_state,
                    )
                    response = self.model.query(sent_messages)
                except GlobalBudgetExceeded:
                    raise
                except Exception as e:
                    partial = extract_assistant_content_from_exception(e)
                    if partial:
                        excerpt, was_truncated, original_len = truncate_assistant_excerpt(
                            partial, self.assistant_excerpt_chars_on_query_error
                        )
                        if was_truncated:
                            excerpt = (
                                f"{excerpt}\n\n"
                                f"{format_truncation_notice(limit=self.assistant_excerpt_chars_on_query_error, original_len=original_len)}"
                            )
                        self.messages.append({"role": "assistant", "content": excerpt})
                        self._append_backoff_message(role="assistant", content=excerpt, step=attempt_step)
                        self._log(
                            role="assistant",
                            content=excerpt,
                            agent_local_step=self.step_count + 1,
                            message_kind="assistant_partial_error",
                        )
                    raise TerminatingException(
                        "Model query failed before assistant response was fully accepted.\n"
                        f"{type(e).__name__}: {e}"
                    ) from e
                update_trim_state_from_response(
                    self._trim_state,
                    response=response,
                    sent_messages=sent_messages,
                )
                content = extract_effective_response_text(response)
                self.messages.append({"role": "assistant", "content": content})
                self._append_backoff_message(role="assistant", content=content, step=attempt_step)
                self._log(
                    role="assistant",
                    content=content,
                    agent_local_step=self.step_count + 1,
                    message_kind="message",
                    extra=response.get("extra"),
                )

                try:
                    action = _parse_action_from_text(content)
                except Exception as e:
                    combined_hint = _TAG_ONLY_FORMAT_HINT
                    combined_hint += "\n" + _FORMAT_REFLECTION_HINT
                    yaml_hint = (self.spec.format_error_template or "").strip()
                    if yaml_hint:
                        combined_hint += "\n" + yaml_hint
                    if self.format_judge is not None:
                        deterministic_reason = str(getattr(e, "__cause__", None) or e)
                        try:
                            advice = self.format_judge.suggest(
                                agent_kind="modify",
                                bad_output=content,
                                deterministic_reason=f"modify parse error: {deterministic_reason}",
                                base_hint=combined_hint,
                            )
                        except Exception:
                            advice = ""
                        if advice:
                            preface = (
                                "The following is an LLM judge analysis of why your previous response was rejected for formatting:"
                            )
                            combined_hint += "\n" + preface + "\n" + advice
                    self.messages.append({"role": "user", "content": combined_hint})
                    self._append_backoff_message(role="user", content=combined_hint, step=attempt_step)
                    self._log(
                        role="user",
                        content=combined_hint,
                        agent_local_step=self.step_count + 1,
                        message_kind="message",
                    )
                else:
                    if action.action_type == "report":
                        report = action.report or ""
                        self._log(
                            role="assistant",
                            content=report,
                            agent_local_step=self.step_count + 1,
                            message_kind="report",
                        )
                        emitted_event = ChildEvent(event_type="report", content=report)
                    elif action.action_type == "ask_parent":
                        ask = action.ask_parent or ""
                        self._log(
                            role="assistant",
                            content=ask,
                            agent_local_step=self.step_count + 1,
                            message_kind="child_ask",
                        )
                        emitted_event = ChildEvent(event_type="ask_parent", content=ask)
                    elif action.action_type == "argue_parent":
                        argue = action.argue_parent or ""
                        self._log(
                            role="assistant",
                            content=argue,
                            agent_local_step=self.step_count + 1,
                            message_kind="child_argue",
                        )
                        emitted_event = ChildEvent(event_type="argue_parent", content=argue)
                    else:
                        command = action.exec_bash_cmd or ""
                        violation_reason = detect_high_risk_partial_edit(command)
                        if violation_reason is not None:
                            out = {
                                "returncode": 1,
                                "output": _build_child_dangerous_command_feedback(
                                    reason=violation_reason,
                                    command=command,
                                ),
                            }
                        else:
                            try:
                                out = self.env.execute(command)
                            except subprocess.TimeoutExpired as e:
                                out_text = (
                                    f"Command timed out after {getattr(e, 'timeout', 'unknown')} seconds.\n"
                                    f"cmd={getattr(e, 'cmd', '')}\n"
                                )
                                if getattr(e, "stdout", None):
                                    out_text += f"\n[partial stdout]\n{e.stdout}\n"
                                if getattr(e, "stderr", None):
                                    out_text += f"\n[partial stderr]\n{e.stderr}\n"
                                out = {"returncode": 124, "output": out_text}
                                observation = _render_template(self.spec.action_observation_template, output=out)
                                raise ExecutionTimeoutError(observation)
                            except TimeoutError:
                                out = {"returncode": 124, "output": "Command timed out (TimeoutError)."}
                                observation = _render_template(self.spec.action_observation_template, output=out)
                                raise ExecutionTimeoutError(observation)

                        observation = _render_template(self.spec.action_observation_template, output=out)
                        self.messages.append({"role": "user", "content": observation})
                        self._append_backoff_message(role="user", content=observation, step=attempt_step)
                        self._log(
                            role="user",
                            content=observation,
                            agent_local_step=self.step_count + 1,
                            message_kind="observation",
                        )

            except NonTerminatingException as e:
                text = str(e)
                self.messages.append({"role": "user", "content": text})
                self._append_backoff_message(role="user", content=text, step=attempt_step)
                self._log(
                    role="user",
                    content=text,
                    agent_local_step=self.step_count + 1,
                    message_kind="message",
                )
            except TerminatingException as e:
                text = str(e)
                self.messages.append({"role": "user", "content": text})
                self._append_backoff_message(role="user", content=text, step=attempt_step)
                self._log(
                    role="user",
                    content=text,
                    agent_local_step=self.step_count + 1,
                    message_kind="message",
                )
                self._handle_terminating_exception_backoff(
                    current_step=attempt_step,
                    exception_message=f"{type(e).__name__}: {e}",
                )
                continue

            self.step_count += 1
            completed_step = self._display_step_for_current_boundary()
            self._capture_checkpoint(step=completed_step)

            if emitted_event is not None:
                return emitted_event

            if self._maybe_periodic_backoff():
                continue

        return ChildEvent(
            event_type="report",
            content=(
                "# Report\n"
                "## Summary\n"
                "Stopped because step_limit was reached.\n"
                "## Steps Taken\n"
                "Partial progress only.\n"
                "## Findings / Evidence\n"
                "(insufficient)\n"
                "## Proposed Next Actions for Parent\n"
                "- Refine modify task scope or raise step_limit.\n"
            ),
        )

    def run(
        self,
        *,
        packaged_task: str,
        depth: int,
        agent_id: str = "modify-1",
        parent_agent_id: str | None = "root",
        log_sink: Callable[..., None] | None = None,
    ) -> str:
        """
        Backward-compatible one-shot execution.

        If the child asks/argues and the parent does not provide a follow-up reply,
        return a report that asks root to restart via interactive flow.
        """
        self.start_session(
            packaged_task=packaged_task,
            depth=depth,
            agent_id=agent_id,
            parent_agent_id=parent_agent_id,
            log_sink=log_sink,
        )
        event = self.continue_until_event()
        if event.event_type == "report":
            return event.content
        return (
            "# Report\n"
            "## Summary\n"
            "Child requires parent interaction before proceeding.\n"
            "## Details\n"
            f"{event.event_type}:\n{event.content}\n"
        )
