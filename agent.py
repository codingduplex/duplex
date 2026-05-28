import re
import subprocess
from enum import Enum
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Any, Literal

import docker
import yaml
from minisweagent import Environment
from minisweagent.agents.default import (
    DefaultAgent,
    FormatError,
    ExecutionTimeoutError,
    NonTerminatingException,
    TerminatingException,
    Submitted,
)
from minisweagent.models import get_model

from model_runtime import (
    build_litellm_model_from_active_config,
    resolve_active_model_config,
    resolve_model_max_input_tokens,
)
from model_sampling import (
    load_sampling_overrides_from_yaml,
    sampling_overrides_from_values,
)
from subagents.backoff_loader import BackoffConfig
from subagents.backoff_runtime import (
    BackoffCheckpoint,
    BackoffController,
    BackoffEvaluator,
    BackoffDecision,
    resolve_advice_texts,
)
from subagents.global_budget import (
    BudgetedModelProxy,
    GlobalBudgetExceeded,
    snapshot_global_budget,
)
from subagents.prompt_loader import load_prompt_spec
from subagents.command_guard import detect_high_risk_partial_edit
from subagents.context_trim import (
    ContextTrimState,
    clone_trim_state,
    prepare_messages_for_query,
    update_trim_state_from_response,
)
from subagents.git_snapshot import (
    GitSnapshot,
    GitSnapshotError,
    capture_snapshot,
    diff_snapshots,
    list_snapshot_changes_name_status,
    restore_snapshot,
)
from subagents.format_judge import FormatJudge
from subagents.modify_runner import ChildEvent, ModifyRunner, ModifyRunnerState
from subagents.llm_failure_context import (
    extract_effective_response_text,
    extract_assistant_content_from_exception,
    format_truncation_notice,
    truncate_assistant_excerpt,
)
from subagents.xml_tag_parser import extract_xml_tag_pair
from trajectory_writer import TrajectoryWriter


_CHILD_ENABLED_NON_FINAL_ACTION_TAGS: tuple[str, ...] = (
    "exec_bash_cmd",
    "spawn_child_agent",
    "review_modify_result",
    "reply_query",
    "state_update_report",
    "submit_stage",
)

_CHILD_ENABLED_FINAL_ACTION_TAGS: tuple[str, ...] = (
    "exec_bash_cmd",
    "spawn_child_agent",
    "review_modify_result",
    "reply_query",
    "state_update_report",
    "submit",
)

_INTER_STAGE_QUERY_ACTION_TAGS: tuple[str, ...] = (
    "ask_previous_stage",
    "argue_previous_stage",
)

_PREVIOUS_STAGE_QUERY_MAX_RETRIES = 3

_DIRECT_EDIT_NON_FINAL_ACTION_TAGS: tuple[str, ...] = (
    "exec_bash_cmd",
    "submit_stage",
)

_DIRECT_EDIT_FINAL_ACTION_TAGS: tuple[str, ...] = (
    "exec_bash_cmd",
    "submit",
)

_VALID_AGENT_MODES: tuple[str, ...] = (
    "standard",
    "no_modify_agent",
    "no_multi_stages",
)
_FORCED_ROLLBACK_NEXT_STEP_CONSTRAINT = (
    "Mandatory next-step constraint: Do not repeat or paraphrase the previous failed reasoning pattern; "
    "choose a materially different strategy and start with one concrete verification action."
)
_EMPTY_PATCH_SUBMIT_BLOCK_MSG = (
    "Submit blocked: patch is empty. No accepted code modification has been produced yet."
)
_ROOT_SYNTHETIC_PERIODIC_KEEP_REASON = (
    "Root periodic backoff check is disabled by config; synthetic keep decision was used."
)
_ROOT_SYNTHETIC_TE_KEEP_REASON = (
    "Root terminating-exception backoff check is disabled by config; synthetic keep decision was used."
)
_ROOT_SYNTHETIC_PERIODIC_KEEP_RAW_OUTPUT = (
    "<backoff_judgement>\n"
    "decision: keep\n"
    "reason: |\n"
    "  Root periodic backoff check is disabled by config; synthetic keep decision was used.\n"
    "</backoff_judgement>"
)
_ROOT_SYNTHETIC_TE_KEEP_RAW_OUTPUT = (
    "<backoff_judgement>\n"
    "decision: keep\n"
    "reason: |\n"
    "  Root terminating-exception backoff check is disabled by config; synthetic keep decision was used.\n"
    "</backoff_judgement>"
)

_INITIAL_REVIEW_DECISIONS = ("accept", "rework")
_LATER_REVIEW_DECISIONS = ("accept", "rework", "discard")


def _root_write_guard_prefix(*, mode: str) -> str:
    if mode == "no_modify_agent":
        return (
            "Direct-edit mode is active. Root file-edit commands are allowed in this mode."
        )
    return "Root cannot modify files directly. Delegate modification via <spawn_child_agent> with agent_type: modify."


class RootControlState(str, Enum):
    IDLE = "idle"
    WAITING_CHILD_REPLY = "waiting_child_reply"
    WAITING_REVIEW = "waiting_review"


@dataclass
class ModifySession:
    runner: ModifyRunner
    agent_type: str
    baseline_snapshot: GitSnapshot
    attempts: int = 0
    latest_report: str = ""
    latest_patch: str = ""


@dataclass
class ParkedStageSession:
    stage_index: int
    stage_name: str
    base_messages: list[dict[str, Any]]
    model: Any
    trim_state: ContextTrimState | None = None


class StageSubmitted(NonTerminatingException):
    def __init__(self, payload: str):
        super().__init__("stage submitted")
        self.payload = payload


def _root_write_violation_reason(*, command: str, mode: str) -> str | None:
    """
    Guardrail for root agent:
    - in child-enabled modes: block high-risk partial-edit shell commands before execution
    - in no_modify_agent mode: allow direct edits without high-risk command blocking
    - allow remaining commands to run normally
    """
    if mode == "no_modify_agent":
        return None
    return detect_high_risk_partial_edit(command)


class MyAgent(DefaultAgent):
    def __init__(
        self,
        case_id: str,
        global_config: dict,
        model_api_key: str,
        env: Environment,
        phases: list,
        format_judge: FormatJudge | None = None,
        backoff_config: BackoffConfig | None = None,
        traj_writer: TrajectoryWriter | None = None,
        *args,
    ):
        self.case_id = case_id
        self.global_config = global_config
        self.model_api_key = model_api_key

        resolved_model_cfg = resolve_active_model_config(global_config)
        self.model_name = resolved_model_cfg.model_name
        self.base_model_kwargs = dict(resolved_model_cfg.model_kwargs)
        self.litellm_model_registry = resolved_model_cfg.litellm_model_registry
        self.model_kwargs_with_defaults = dict(resolved_model_cfg.model_kwargs)
        self.model = get_model(
            config={
                "model_name": self.model_name,
                "model_kwargs": {
                    **self.model_kwargs_with_defaults,
                    "api_key": self.model_api_key,
                },
            }
        )

        self.phases = []
        self.curr_phase_idx = 0

        self.steps = 0
        self.steps_curr_phase = 0
        self.traj_seq = 0

        agent_cfg = global_config.get("agent", {})
        if not isinstance(agent_cfg, dict):
            raise ValueError("meta_agent_config['agent'] must be a mapping")
        if "enable_modify_agent" in agent_cfg:
            raise ValueError(
                "meta_agent_config['agent']['enable_modify_agent'] is no longer supported. "
                "Use meta_agent_config['agent']['mode'] with one of: standard, no_modify_agent, no_multi_stages."
            )
        mode = str(agent_cfg.get("mode", "standard")).strip() or "standard"
        if mode not in _VALID_AGENT_MODES:
            valid = ", ".join(_VALID_AGENT_MODES)
            raise ValueError(f"meta_agent_config['agent']['mode'] must be one of: {valid}")
        self.mode = mode
        self.allow_empty_submission = bool(agent_cfg.get("allow_empty_submission", False))
        self.enable_periodic_backoff_check = bool(
            agent_cfg.get("enable_periodic_backoff_check", True)
        )
        self.enable_terminating_exception_backoff_check = bool(
            agent_cfg.get("enable_terminating_exception_backoff_check", True)
        )
        self.use_reasoning_standard_prompts = bool(
            agent_cfg.get("use_reasoning_standard_prompts", False)
        )
        self.control_state = RootControlState.IDLE
        self.modify_session: ModifySession | None = None
        self.format_judge = format_judge
        self.backoff_config = backoff_config

        # Prompt context vs persisted trajectory:
        # - prompt_* are used for model.query (do NOT include child-agent internals)
        # - traj_* are what we persist to disk (include all agents)
        self.prompt_messages: list[dict[str, Any]] = []
        self.prompt_phase_messages: list[dict[str, Any]] = []
        self.traj_messages: list[dict[str, Any]] = []
        # mini-swe-agent's saver reads agent.messages; keep this as the trajectory stream.
        self.messages = self.traj_messages
        self.phase_messages = self.prompt_phase_messages

        self.traj_writer = traj_writer
        self.root_backoff: BackoffController | None = None
        self._backoff_evaluator: BackoffEvaluator | None = None
        self._assistant_excerpt_chars_on_query_error = 8192
        self._root_trim_state = ContextTrimState(
            max_input_tokens=resolve_model_max_input_tokens(
                model_name=self.model_name,
                litellm_model_registry=self.litellm_model_registry,
                model_kwargs=self.base_model_kwargs,
            )
        )

        for phase_class, config in phases:
            cfg_path = getattr(phase_class, "CONFIG_PATH", None)
            sampling_overrides: dict[str, float | int] = {}
            if cfg_path is not None:
                sampling_overrides = load_sampling_overrides_from_yaml(
                    Path(cfg_path),
                    source_label=str(cfg_path),
                )
            phase_inner_model = build_litellm_model_from_active_config(
                global_config,
                self.model_api_key,
                sampling_overrides=sampling_overrides,
                source=f"{phase_class.__name__}.model_kwargs",
            )
            phase_model = BudgetedModelProxy(
                phase_inner_model,
                component=f"root_phase:{phase_class.__name__}",
                count_towards_step=True,
            )
            phase = phase_class(
                case_id,
                phase_model,
                env,
                config_class=config,
                *args,
            )
            self.phases.append(phase)
        if not self.phases:
            raise ValueError("At least one phase is required.")

        self.config = [asdict(config()) for (_, config) in phases]
        self.env = env
        self.extra_template_vars = {
            "previous_stage_output": "",
            "project_modifications": "",
        }
        self.parked_stage_sessions: dict[int, ParkedStageSession] = {}
        self.base_commit: str = ""
        self.initial_snapshot: GitSnapshot | None = None

        self.container_id = None
        if hasattr(env, "__class__") and env.__class__.__name__ == "DockerEnvironment":
            container_id = getattr(env, "container_id", None)
            if container_id:
                self.container_id = container_id

        if self.backoff_config is not None:
            raw_excerpt_limit = getattr(
                self.backoff_config.model,
                "assistant_excerpt_chars_on_query_error",
                8192,
            )
            try:
                self._assistant_excerpt_chars_on_query_error = max(1, int(raw_excerpt_limit))
            except Exception:
                self._assistant_excerpt_chars_on_query_error = 8192

            backoff_model_name = self.backoff_config.model.model_name or self.model_name
            backoff_inner_model = build_litellm_model_from_active_config(
                global_config,
                self.model_api_key,
                sampling_overrides=self.backoff_config.model.sampling_overrides,
                source="configs/backoff.yaml:model.sampling",
                model_name_override=backoff_model_name,
            )
            backoff_model = BudgetedModelProxy(
                backoff_inner_model,
                component="backoff",
                count_towards_step=False,
            )
            self._backoff_evaluator = BackoffEvaluator(
                model=backoff_model,
                format_judge=self.format_judge,
                system_template=self.backoff_config.prompt.system_template,
                user_template=self.backoff_config.prompt.user_template,
                max_retries=self.backoff_config.model.max_retries,
                max_input_tokens=resolve_model_max_input_tokens(
                    model_name=backoff_model_name,
                    litellm_model_registry=self.litellm_model_registry,
                    model_kwargs=self.base_model_kwargs,
                ),
            )
            if self.backoff_config.root.enabled:
                self.root_backoff = BackoffController(
                    name="root",
                    evaluator=self._backoff_evaluator,
                    check_interval_steps=self.backoff_config.root.check_interval_steps,
                    window_steps=self.backoff_config.root.window_steps,
                    rollback_on_terminating_exception_min_steps=(
                        self.backoff_config.root.rollback_on_terminating_exception_min_steps
                    ),
                )

    def exec_command(self, command):
        c = docker.from_env().containers.get(self.container_id)  # type: ignore
        # Run through a shell so callers can safely use shell syntax
        # (variable assignments, heredoc, command substitution, etc.).
        exit_code, output = c.exec_run(["/bin/sh", "-lc", command])
        return exit_code, output

    def _use_reasoning_standard_prompts(self) -> bool:
        return self.mode == "standard" and bool(
            getattr(self, "use_reasoning_standard_prompts", False)
        )

    def _capture_repo_snapshot_or_raise(self, *, op_name: str) -> GitSnapshot:
        try:
            return capture_snapshot(self.exec_command, repo_path="/testbed")
        except GitSnapshotError as e:
            raise TerminatingException(
                f"Internal infrastructure error: {op_name} failed to capture snapshot.\n{e}"
            )

    def _sanitize_future_git_metadata_or_raise(self) -> None:
        """
        Remove future-leaking git metadata by recreating a fresh local repository
        from the current working tree.

        This is intentionally destructive and non-recoverable for evaluation isolation.
        """
        script = "\n".join(
            [
                "set -e",
                "repo=/testbed",
                "if [ -d \"$repo/.git\" ]; then rm -rf \"$repo/.git\"; fi",
                "git -C \"$repo\" init -q",
                "git -C \"$repo\" config user.name \"argue-agent\"",
                "git -C \"$repo\" config user.email \"argue-agent@local\"",
                "git -C \"$repo\" add -A",
                "git -C \"$repo\" commit --allow-empty -q -m \"ARGUE_AGENT_SANITIZED_BASELINE\"",
            ]
        )
        rc, out = self.exec_command(script)
        if rc != 0:
            raise TerminatingException(
                "Internal infrastructure error: failed to sanitize future git metadata.\n"
                f"{out.decode('utf-8', errors='replace')}"
            )

    def _build_modify_runner(self, *, agent_type: str) -> ModifyRunner:
        prompt_variant = "reasoning" if self._use_reasoning_standard_prompts() else None
        modify_spec = load_prompt_spec("modify", variant=prompt_variant)
        modify_sampling_overrides = sampling_overrides_from_values(
            temperature=modify_spec.model_sampling_temperature,
            top_p=modify_spec.model_sampling_top_p,
            top_k=modify_spec.model_sampling_top_k,
            repetition_penalty=modify_spec.model_sampling_repetition_penalty,
            source="configs/modify.yaml:model.sampling",
        )
        modify_inner_model = build_litellm_model_from_active_config(
            self.global_config,
            self.model_api_key,
            sampling_overrides=modify_sampling_overrides,
            source="configs/modify.yaml:model.sampling",
        )
        modify_model = BudgetedModelProxy(
            modify_inner_model,
            component="modify",
            count_towards_step=True,
        )
        modify_scope = None
        if self.backoff_config is not None:
            modify_scope = self.backoff_config.modify
        return ModifyRunner(
            env=self.env,
            model=modify_model,
            format_judge=self.format_judge,
            exec_command=self.exec_command,
            backoff_evaluator=self._backoff_evaluator,
            backoff_scope_config=modify_scope,
            assistant_excerpt_chars_on_query_error=self._assistant_excerpt_chars_on_query_error,
            enable_periodic_backoff_check=bool(
                getattr(self, "enable_periodic_backoff_check", True)
            ),
            enable_terminating_exception_backoff_check=bool(
                getattr(self, "enable_terminating_exception_backoff_check", True)
            ),
            prompt_variant=prompt_variant,
            max_input_tokens=resolve_model_max_input_tokens(
                model_name=self.model_name,
                litellm_model_registry=self.litellm_model_registry,
                model_kwargs=self.base_model_kwargs,
            ),
        )

    def _export_modify_session_state(self) -> dict[str, Any] | None:
        session = self.modify_session
        if session is None:
            return None
        return {
            "agent_type": session.agent_type,
            "baseline_snapshot_tree": session.baseline_snapshot.tree,
            "attempts": session.attempts,
            "latest_report": session.latest_report,
            "latest_patch": session.latest_patch,
            "runner_state": session.runner.export_state(),
        }

    def _coerce_modify_runner_state(self, raw: Any) -> ModifyRunnerState:
        if isinstance(raw, ModifyRunnerState):
            return raw
        if not isinstance(raw, dict):
            raise ValueError("modify runner state must be ModifyRunnerState or mapping")
        return ModifyRunnerState(
            messages=[dict(m) for m in raw.get("messages", [])],
            backoff_messages=[dict(m) for m in raw.get("backoff_messages", [])],
            step_count=int(raw.get("step_count", 0)),
            started=bool(raw.get("started", True)),
            depth=int(raw.get("depth", 1)),
            agent_id=str(raw.get("agent_id", "modify-1")),
            parent_agent_id=raw.get("parent_agent_id"),
            turn_index=int(raw.get("turn_index", 0)),
            turn_floor_step=int(raw.get("turn_floor_step", 1)),
            checkpoints=[dict(c) for c in raw.get("checkpoints", [])],
        )

    def _restore_modify_session_state(self, raw_state: dict[str, Any] | None) -> None:
        if not raw_state:
            self.modify_session = None
            return

        agent_type = str(raw_state.get("agent_type", "modify"))
        baseline_tree = str(raw_state.get("baseline_snapshot_tree", "")).strip()
        if not baseline_tree:
            raise TerminatingException("Invalid modify session restore state: missing baseline snapshot tree.")
        attempts = int(raw_state.get("attempts", 0))
        latest_report = str(raw_state.get("latest_report", ""))
        latest_patch = str(raw_state.get("latest_patch", ""))
        runner_state = self._coerce_modify_runner_state(raw_state.get("runner_state"))

        runner = self._build_modify_runner(agent_type=agent_type)
        runner.import_state(runner_state, log_sink=self.log_child_agent_message)
        self.modify_session = ModifySession(
            runner=runner,
            agent_type=agent_type,
            baseline_snapshot=GitSnapshot(tree=baseline_tree),
            attempts=attempts,
            latest_report=latest_report,
            latest_patch=latest_patch,
        )

    def _record_root_checkpoint(self) -> None:
        if self.root_backoff is None:
            return
        snapshot = self._capture_repo_snapshot_or_raise(op_name="root checkpoint")
        checkpoint = BackoffCheckpoint(
            step=self.steps_curr_phase,
            snapshot=snapshot,
            message_count=len(self.prompt_messages),
            metadata={
                "global_step": self.steps,
                "phase_step": self.steps_curr_phase,
                "prompt_phase_count": len(self.prompt_phase_messages),
                "control_state": self.control_state.value,
                "modify_session_state": self._export_modify_session_state(),
            },
        )
        self.root_backoff.record_checkpoint(checkpoint)

    def _truncate_root_to_checkpoint(self, checkpoint: BackoffCheckpoint) -> None:
        self.prompt_messages = self.prompt_messages[: checkpoint.message_count]
        phase_count = int(checkpoint.metadata.get("prompt_phase_count", checkpoint.message_count))
        self.prompt_phase_messages = self.prompt_phase_messages[:phase_count]
        self.phase_messages = self.prompt_phase_messages

    def _restore_root_state_from_checkpoint(self, checkpoint: BackoffCheckpoint) -> None:
        self.steps = int(checkpoint.metadata.get("global_step", self.steps))
        self.steps_curr_phase = int(checkpoint.metadata.get("phase_step", checkpoint.step))

        control_state_raw = str(checkpoint.metadata.get("control_state", RootControlState.IDLE.value))
        try:
            self.control_state = RootControlState(control_state_raw)
        except Exception:
            self.control_state = RootControlState.IDLE

        modify_state = checkpoint.metadata.get("modify_session_state")
        if modify_state is None:
            self.modify_session = None
            if self.control_state != RootControlState.IDLE:
                self.control_state = RootControlState.IDLE
            return

        self._restore_modify_session_state(modify_state)

    def _apply_root_rollback(self, *, target_step: int) -> None:
        if self.root_backoff is None:
            raise TerminatingException("Internal error: root rollback requested but controller is missing.")
        self.root_backoff.rollback(
            exec_command=self.exec_command,
            target_step=target_step,
            truncate_callback=self._truncate_root_to_checkpoint,
            restore_state_callback=self._restore_root_state_from_checkpoint,
        )

    def _append_root_backoff_advice(self, *, decision: BackoffDecision, target_step: int) -> None:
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
            f"Rollback target phase step: {target_step}\n"
            "Reason:\n"
            f"{reason}\n"
            "Do NOT:\n"
            f"{should_not}\n"
            "Recommended:\n"
            f"{should_do}"
            f"{forced_constraint}"
        )
        self.add_message("user", content, message_kind="backoff_advice")

    def _append_root_backoff_traj_only(self, *, content: str, message_kind: str) -> None:
        if not hasattr(self, "traj_messages"):
            return
        self.traj_seq = int(getattr(self, "traj_seq", 0)) + 1
        try:
            agent_name = self._current_stage_name()
        except Exception:
            agent_name = "unknown_stage"
        self.traj_messages.append(
            {
                "role": "assistant",
                "content": content,
                "step": int(getattr(self, "steps", 0)),
                "traj_seq": self.traj_seq,
                "agent_name": agent_name,
                "agent_local_step": int(getattr(self, "steps_curr_phase", 0)),
                "message_kind": message_kind,
            }
        )
        traj_writer = getattr(self, "traj_writer", None)
        if traj_writer is not None:
            traj_writer.flush(self)

    def _log_root_backoff_decision(
        self,
        *,
        scope: str,
        current_step: int,
        decision: BackoffDecision,
    ) -> None:
        content = (
            f"<backoff_llm_output scope=\"{scope}\" current_phase_step=\"{current_step}\" status=\"success\">\n"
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
        self._append_root_backoff_traj_only(content=content, message_kind="backoff_llm_output")

    def _log_root_backoff_failure(self, *, scope: str, current_step: int, error: Exception) -> None:
        content = (
            f"<backoff_llm_output scope=\"{scope}\" current_phase_step=\"{current_step}\" status=\"failure\">\n"
            f"{type(error).__name__}: {error}\n"
            "</backoff_llm_output>"
        )
        self._append_root_backoff_traj_only(content=content, message_kind="backoff_llm_output")

    def _maybe_root_periodic_backoff(self) -> bool:
        if self.root_backoff is None:
            return False
        current_step = self.steps_curr_phase
        if not self.root_backoff.should_run_periodic(current_step):
            return False
        latest_step = self.root_backoff.latest_step()
        if latest_step is None:
            return False
        max_step = min(latest_step, current_step)
        periodic_enabled = bool(getattr(self, "enable_periodic_backoff_check", True))
        try:
            decision = self.root_backoff.decide(
                messages=self.prompt_phase_messages,
                current_step=current_step,
                step_field="phase_step",
                min_step=0,
                max_step=max_step,
                force_min_rollback_steps=0,
                use_evaluator=periodic_enabled,
                synthetic_keep_reason=_ROOT_SYNTHETIC_PERIODIC_KEEP_REASON,
                synthetic_raw_output=_ROOT_SYNTHETIC_PERIODIC_KEEP_RAW_OUTPUT,
            )
        except GlobalBudgetExceeded:
            raise
        except Exception as e:
            self._log_root_backoff_failure(
                scope="root.periodic",
                current_step=current_step,
                error=e,
            )
            raise TerminatingException(
                "Root periodic backoff decision failed.\n"
                f"{type(e).__name__}: {e}"
            )
        self._log_root_backoff_decision(
            scope="root.periodic",
            current_step=current_step,
            decision=decision,
        )
        if decision.decision == "keep":
            return False
        if decision.rollback_to_step is None:
            raise TerminatingException("Root periodic backoff requested rollback but no target step was provided.")
        try:
            self._apply_root_rollback(target_step=decision.rollback_to_step)
        except Exception as e:
            self._log_root_backoff_failure(
                scope="root.periodic.rollback",
                current_step=current_step,
                error=e,
            )
            raise TerminatingException(
                "Root periodic backoff rollback failed.\n"
                f"{type(e).__name__}: {e}"
            )
        self._append_root_backoff_advice(
            decision=decision,
            target_step=decision.rollback_to_step,
        )
        return True

    def _handle_root_terminating_exception_backoff(self, *, exception_message: str) -> bool:
        if self.root_backoff is None:
            return False

        current_step = self.steps_curr_phase
        latest_step = self.root_backoff.latest_step()
        if latest_step is None:
            raise TerminatingException(
                "Terminating exception encountered, but no root checkpoint exists for rollback.\n"
                f"Original error: {exception_message}"
            )
        max_step = min(latest_step, current_step - 1)
        force_min = 1
        if self.backoff_config is not None:
            force_min = max(
                1,
                self.backoff_config.root.rollback_on_terminating_exception_min_steps,
            )
        te_enabled = bool(getattr(self, "enable_terminating_exception_backoff_check", True))
        try:
            decision = self.root_backoff.decide(
                messages=self.prompt_phase_messages,
                current_step=current_step,
                step_field="phase_step",
                min_step=0,
                max_step=max_step,
                force_min_rollback_steps=force_min,
                use_evaluator=te_enabled,
                synthetic_keep_reason=_ROOT_SYNTHETIC_TE_KEEP_REASON,
                synthetic_raw_output=_ROOT_SYNTHETIC_TE_KEEP_RAW_OUTPUT,
            )
        except GlobalBudgetExceeded:
            raise
        except Exception as e:
            self._log_root_backoff_failure(
                scope="root.terminating_exception",
                current_step=current_step,
                error=e,
            )
            raise TerminatingException(
                "Terminating exception encountered, but root backoff decision failed.\n"
                f"{type(e).__name__}: {e}\n"
                f"Original error: {exception_message}"
            )
        self._log_root_backoff_decision(
            scope="root.terminating_exception",
            current_step=current_step,
            decision=decision,
        )
        if decision.decision != "rollback" or decision.rollback_to_step is None:
            raise TerminatingException(
                "Terminating exception encountered, but rollback could not be resolved.\n"
                f"Original error: {exception_message}"
            )
        try:
            self._apply_root_rollback(target_step=decision.rollback_to_step)
        except Exception as e:
            self._log_root_backoff_failure(
                scope="root.terminating_exception.rollback",
                current_step=current_step,
                error=e,
            )
            raise TerminatingException(
                "Terminating exception encountered, but root rollback application failed.\n"
                f"{type(e).__name__}: {e}\n"
                f"Original error: {exception_message}"
            )
        self._append_root_backoff_advice(
            decision=decision,
            target_step=decision.rollback_to_step,
        )
        return True

    def _should_bypass_terminating_backoff(self, exc: TerminatingException) -> bool:
        return str(exc).startswith("Submit blocked: patch is empty.")

    def _submission_patch_path(self) -> Path | None:
        if self.traj_writer is None:
            return None
        return Path(self.traj_writer.target_path).parent / f"{self.case_id}.patch"

    def _build_submission_patch_text(self) -> str:
        snapshot_error: GitSnapshotError | None = None
        if self.initial_snapshot is not None:
            try:
                current_snapshot = capture_snapshot(self.exec_command, repo_path="/testbed")
                return diff_snapshots(
                    self.exec_command,
                    before=self.initial_snapshot,
                    after=current_snapshot,
                    repo_path="/testbed",
                )
            except GitSnapshotError as e:
                snapshot_error = e

        if self.base_commit:
            diff_rc, diff_out = self.exec_command(
                f"git -C /testbed diff --no-color {self.base_commit}"
            )
            text = diff_out.decode("utf-8", errors="replace")
            if diff_rc == 0:
                return text
            reason = (
                "Submit patch generation failed from initial baseline.\n"
                f"Fallback git diff against base commit failed (rc={diff_rc}).\n{text}"
            )
            if snapshot_error is not None:
                reason = (
                    "Submit patch generation failed from initial baseline.\n"
                    f"Snapshot diff error: {snapshot_error}\n"
                    f"Fallback git diff against base commit failed (rc={diff_rc}).\n{text}"
                )
            raise TerminatingException(reason)

        if snapshot_error is not None:
            raise TerminatingException(
                "Submit patch generation failed from initial baseline.\n"
                f"Snapshot diff error: {snapshot_error}"
            )

        raise TerminatingException(
            "Submit patch generation failed from initial baseline.\n"
            "No initial snapshot or base commit is available."
        )

    def _finalize_and_submit(self) -> None:
        if self.container_id is None:
            raise TerminatingException("Cannot submit: container_id is None.")

        diff_text = self._build_submission_patch_text()
        if not self.allow_empty_submission and not diff_text.strip():
            raise TerminatingException(_EMPTY_PATCH_SUBMIT_BLOCK_MSG)
        patch_path = self._submission_patch_path()
        if patch_path is not None:
            try:
                patch_path.write_text(diff_text, encoding="utf-8")
            except OSError as e:
                raise TerminatingException(f"Submit failed: could not write patch file {patch_path}: {e}")

        print(diff_text)
        raise Submitted(diff_text)

    def _compute_project_modifications(self) -> str:
        """
        Build prompt context showing codebase changes from run-start to "now".
        - Stage 1 gets empty string.
        - Stage >= 2 gets a file-level name-status list.
        """
        if self.curr_phase_idx == 0:
            return ""

        snapshot_error: GitSnapshotError | None = None
        if self.initial_snapshot is not None:
            try:
                current_snapshot = capture_snapshot(self.exec_command, repo_path="/testbed")
                change_list = list_snapshot_changes_name_status(
                    self.exec_command,
                    before=self.initial_snapshot,
                    after=current_snapshot,
                    repo_path="/testbed",
                )
                return change_list
            except GitSnapshotError as e:
                snapshot_error = e

        if self.base_commit:
            diff_rc, diff_out = self.exec_command(
                "git -C /testbed diff --name-status --find-renames=50% "
                f"--no-color {self.base_commit}"
            )
            text = diff_out.decode("utf-8", errors="replace")
            if diff_rc == 0:
                return text
            return (
                "[project_modifications unavailable: fallback git diff failed]\n"
                f"rc={diff_rc}\n{text}"
            )

        if snapshot_error is not None:
            return (
                "[project_modifications unavailable: failed to diff snapshot from initial state]\n"
                f"{snapshot_error}"
            )

        return ""

    def _current_stage_name(self) -> str:
        if not self.phases:
            return "unknown_stage"
        phase = self.phases[self.curr_phase_idx]
        try:
            name = phase.name()
        except Exception:
            name = type(phase).__name__
        name = str(name).strip()
        if not name:
            name = type(phase).__name__
        return name

    def _child_agent_name(self, agent_type: str) -> str:
        return f"{self._current_stage_name()}.{agent_type}"

    def init_context(self):
        phase = self.phases[self.curr_phase_idx]
        self.prompt_phase_messages = []
        self.phase_messages = self.prompt_phase_messages

        # Phase-local prompt context; child internals are still trajectory-only.
        self.prompt_messages = []
        self.steps_curr_phase = 0

        self.extra_template_vars["stage_index"] = self.curr_phase_idx + 1
        self.extra_template_vars["stage_total"] = len(self.phases)
        self.extra_template_vars["is_final_stage"] = (
            self.curr_phase_idx == len(self.phases) - 1
        )
        self.extra_template_vars["project_modifications"] = self._compute_project_modifications()

        phase.extra_template_vars = self.extra_template_vars
        self.add_message("system", phase.render_template(
            phase.config.system_template))
        self.add_message("user", phase.render_template(
            phase.config.instance_template))

        if phase.config.preflight_command:
            if self.container_id is None:
                print(
                    "Warning: preflight_command is set but container_id is None, skipping preflight command execution."
                )
            else:
                exit_code, output = self.exec_command(
                    phase.config.preflight_command)
                print(
                    f"Exec {phase.config.preflight_command}, exit_code: {exit_code}, output: {output}"
                )

        if self.root_backoff is not None:
            self.root_backoff.reset()
            self._record_root_checkpoint()

    def run(self, task: str, **kwargs) -> tuple[str, str]:
        self.extra_template_vars |= {"task": task, **kwargs}
        self.extra_template_vars.setdefault("previous_stage_output", "")
        self.extra_template_vars.setdefault("project_modifications", "")
        self.parked_stage_sessions = {}

        self._sanitize_future_git_metadata_or_raise()

        base_commit_command = "git -C /testbed log -1 --format=%H"
        base_rc, git_output = self.exec_command(base_commit_command)
        if base_rc != 0:
            raise TerminatingException(
                "Internal infrastructure error: failed to capture base commit.\n"
                f"{git_output.decode('utf-8', errors='replace')}"
            )
        self.base_commit = git_output.decode("utf-8", errors="replace").strip()

        try:
            self.initial_snapshot = capture_snapshot(self.exec_command, repo_path="/testbed")
        except GitSnapshotError:
            # Keep backward compatibility if snapshot infra is unavailable.
            self.initial_snapshot = None

        try:
            self.init_context()
        except TerminatingException as e:
            return type(e).__name__, str(e)

        while True:
            self.steps += 1
            self.steps_curr_phase += 1
            stage_advanced = False
            try:
                self.step()
            except StageSubmitted as e:
                self._park_current_stage_for_queries()
                self.extra_template_vars["previous_stage_output"] = e.payload
                self.curr_phase_idx += 1
                if self.curr_phase_idx >= len(self.phases):
                    raise TerminatingException(
                        "Internal infrastructure error: stage submit advanced beyond configured phases."
                    )
                self.control_state = RootControlState.IDLE
                self.modify_session = None
                try:
                    self.init_context()
                except TerminatingException as init_e:
                    return type(init_e).__name__, str(init_e)
                stage_advanced = True
            except NonTerminatingException as e:
                self.add_message("user", str(e))
            except GlobalBudgetExceeded as e:
                snap = snapshot_global_budget()
                message = (
                    f"{e}\n"
                    "Terminating case due to global budget policy.\n"
                    f"budget_snapshot: used_steps={snap.used_steps}, step_limit={snap.step_limit}, "
                    f"used_cost={snap.used_cost:.6f}, cost_limit={snap.cost_limit:.6f}, "
                    f"used_llm_calls={snap.used_llm_calls}"
                )
                self.add_message("user", message)
                return type(e).__name__, message
            except Submitted as e:
                # Align with mini-swe-agent semantics:
                # Submitted is a successful termination signal and should bypass backoff.
                self.add_message("user", str(e))
                return type(e).__name__, str(e)
            except TerminatingException as e:
                self.add_message("user", str(e))
                if self._should_bypass_terminating_backoff(e):
                    return TerminatingException.__name__, str(e)
                try:
                    if self._handle_root_terminating_exception_backoff(
                        exception_message=f"{type(e).__name__}: {e}"
                    ):
                        continue
                except TerminatingException as final_e:
                    return type(final_e).__name__, str(final_e)
                return type(e).__name__, str(e)

            if stage_advanced:
                continue

            try:
                self._record_root_checkpoint()
                self._maybe_root_periodic_backoff()
            except GlobalBudgetExceeded as e:
                snap = snapshot_global_budget()
                message = (
                    f"{e}\n"
                    "Terminating case due to global budget policy.\n"
                    f"budget_snapshot: used_steps={snap.used_steps}, step_limit={snap.step_limit}, "
                    f"used_cost={snap.used_cost:.6f}, cost_limit={snap.cost_limit:.6f}, "
                    f"used_llm_calls={snap.used_llm_calls}"
                )
                self.add_message("user", message)
                return type(e).__name__, message
            except TerminatingException as e:
                self.add_message("user", str(e))
                return type(e).__name__, str(e)

    def query(self) -> dict:
        phase = self.phases[self.curr_phase_idx]
        # IMPORTANT: query uses prompt_messages only (no child-agent internals).
        root_trim_state = getattr(self, "_root_trim_state", None)
        sent_messages = prepare_messages_for_query(
            self.prompt_messages,
            state=root_trim_state,
        )
        try:
            response = phase.model.query(sent_messages)
        except GlobalBudgetExceeded:
            raise
        except Exception as e:
            partial = extract_assistant_content_from_exception(e)
            if partial:
                raw_limit = getattr(self, "_assistant_excerpt_chars_on_query_error", 8192)
                try:
                    limit = max(1, int(raw_limit))
                except Exception:
                    limit = 8192
                excerpt, was_truncated, original_len = truncate_assistant_excerpt(partial, limit)
                if was_truncated:
                    excerpt = (
                        f"{excerpt}\n\n"
                        f"{format_truncation_notice(limit=limit, original_len=original_len)}"
                    )
                self.add_message(
                    "assistant",
                    excerpt,
                    message_kind="assistant_partial_error",
                )
            raise TerminatingException(
                "Model query failed before assistant response was fully accepted.\n"
                f"{type(e).__name__}: {e}"
            ) from e
        update_trim_state_from_response(
            root_trim_state,
            response=response,
            sent_messages=sent_messages,
        )

        # rejection_reason = ""
        # while True:
        #     phase = self.phases[self.curr_phase_idx]
        #     print("Requesting model response...")
        #     response = phase.model.query(self.messages)
        #     print("Model response received.")

        #     text = response["content"].strip()
        #     res, rejection_reason = simple_check(self.phase_messages, text)
        #     print(f"Simple check result: {res}")
        #     if res:
        #         break

        #     if rejection_reason:
        #         # Find the last user message and modify it to include the feedback
        #         for i in reversed(range(len(self.messages))):
        #             if self.messages[i]["role"] == "user":
        #                 # Modify the user message to include the rejection reason
        #                 original_content = self.messages[i]["content"]
        #                 feedback_content = f"{original_content}\n\n[VALIDATION FEEDBACK]: The previous response was rejected because: {rejection_reason}"
        #                 self.messages[i]["content"] = feedback_content

        #                 # Also update phase_messages to keep them consistent
        #                 for j in reversed(range(len(self.phase_messages))):
        #                     if (self.phase_messages[j]["role"] == "user" and
        #                         self.phase_messages[j].get("step") == self.messages[i].get("step")):
        #                         self.phase_messages[j]["content"] = feedback_content
        #                         break
        #                 break

        self.add_message("assistant", **response)
        return response

    def get_observation(self, response: dict) -> dict:
        output = self.execute_action(self.parse_action(response))
        observation_kind = output.pop("_observation_kind", "message")
        phase = self.phases[self.curr_phase_idx]
        observation = phase.render_template(
            phase.config.action_observation_template, output=output
        )

        self.add_message("user", observation, message_kind=observation_kind)

        return output

    def _append_traj_message(
        self,
        *,
        role: str,
        content: str,
        agent_name: str,
        agent_local_step: int | None,
        message_kind: str,
        **kwargs: Any,
    ) -> None:
        self.traj_seq += 1
        self.traj_messages.append(
            {
                "role": role,
                "content": content,
                "step": self.steps,
                "traj_seq": self.traj_seq,
                "agent_name": agent_name,
                "agent_local_step": agent_local_step,
                "message_kind": message_kind,
                **kwargs,
            }
        )
        if self.traj_writer is not None:
            # Flush after every interaction.
            self.traj_writer.flush(self)

    def add_message(self, role: str, content: str, message_kind: str = "message", **kwargs: Any):
        # Root message: goes to BOTH prompt context and trajectory.
        prompt_entry = {
            "role": role,
            "content": content,
            "step": self.steps,
            "phase_step": self.steps_curr_phase,
            **kwargs,
        }
        self.prompt_messages.append(prompt_entry)
        self.prompt_phase_messages.append(prompt_entry)

        self._append_traj_message(
            role=role,
            content=content,
            agent_name=self._current_stage_name(),
            agent_local_step=self.steps,
            message_kind=message_kind,
            **kwargs,
        )

    def log_child_agent_message(
        self,
        *,
        depth: int,
        agent_id: str,
        parent_agent_id: str | None,
        agent_type: str,
        role: str,
        content: str,
        agent_local_step: int | None,
        message_kind: str = "message",
        **kwargs: Any,
    ) -> None:
        self._append_traj_message(
            role=role,
            content=content,
            agent_name=self._child_agent_name(agent_type),
            agent_local_step=agent_local_step,
            message_kind=message_kind,
            **kwargs,
        )

    def _allowed_review_decisions(self, attempts: int) -> tuple[str, ...]:
        if attempts >= 3:
            return _LATER_REVIEW_DECISIONS
        return _INITIAL_REVIEW_DECISIONS

    def _is_final_stage(self) -> bool:
        return self.curr_phase_idx == len(self.phases) - 1

    def _is_child_enabled_mode(self) -> bool:
        return self.mode in ("standard", "no_multi_stages")

    def _is_inter_stage_query_enabled_mode(self) -> bool:
        return self.mode in ("standard", "no_modify_agent")

    def _allowed_action_tags(self) -> tuple[str, ...]:
        if self.mode == "no_modify_agent":
            base_tags = (
                _DIRECT_EDIT_FINAL_ACTION_TAGS if self._is_final_stage() else _DIRECT_EDIT_NON_FINAL_ACTION_TAGS
            )
            if self.curr_phase_idx > 0:
                return (*base_tags, *_INTER_STAGE_QUERY_ACTION_TAGS)
            if self._is_final_stage():
                return _DIRECT_EDIT_FINAL_ACTION_TAGS
            return _DIRECT_EDIT_NON_FINAL_ACTION_TAGS
        if self._is_final_stage():
            base_tags = _CHILD_ENABLED_FINAL_ACTION_TAGS
        else:
            base_tags = _CHILD_ENABLED_NON_FINAL_ACTION_TAGS
        if self.mode == "standard" and self.curr_phase_idx > 0:
            return (*base_tags, *_INTER_STAGE_QUERY_ACTION_TAGS)
        return base_tags

    def _can_query_previous_stage(self) -> bool:
        if not self._is_inter_stage_query_enabled_mode():
            return False
        if self.curr_phase_idx <= 0:
            return False
        return (self.curr_phase_idx - 1) in self.parked_stage_sessions

    def _park_current_stage_for_queries(self) -> None:
        if not self._is_inter_stage_query_enabled_mode():
            return
        stage_index = self.curr_phase_idx
        phase = self.phases[stage_index]
        stage_model = getattr(phase, "model", None)
        if stage_model is None:
            return
        self.parked_stage_sessions[stage_index] = ParkedStageSession(
            stage_index=stage_index,
            stage_name=self._current_stage_name(),
            base_messages=[dict(m) for m in self.prompt_messages],
            model=stage_model,
            trim_state=clone_trim_state(getattr(self, "_root_trim_state", None)),
        )

    def _build_previous_stage_query_prompt(
        self,
        *,
        query_type: Literal["ask", "argue"],
        query_text: str,
        target_stage: ParkedStageSession,
    ) -> str:
        next_stage_name = self._current_stage_name()
        return (
            f"You are {target_stage.stage_name}. You already submitted your stage.\n"
            "You are now in post-submit query mode.\n"
            "You MUST respond with EXACTLY ONE <reply_query>...</reply_query> block.\n"
            "Do NOT use any other XML action tag.\n"
            "Explain why your prior actions/decisions were taken.\n"
            "If this is an argue request and you still think your approach was right, rebut with concrete reasoning.\n"
            "If you realize your prior work was wrong, you MUST explicitly admit it and explain why.\n"
            "No commands, no edits, and no delegation are allowed.\n\n"
            "<query_context>\n"
            f"<from_stage>{next_stage_name}</from_stage>\n"
            f"<query_type>{query_type}</query_type>\n"
            "</query_context>\n"
            "<query>\n"
            f"{query_text.strip()}\n"
            "</query>"
        )

    def _parse_reply_query_tag(self, text: str) -> str:
        _tag, body = extract_xml_tag_pair(
            text,
            ("reply_query",),
            missing_open_error="No <reply_query> opening tag found.",
            trailing_text_error="Extra content after </reply_query>.",
            empty_body_error="<reply_query> body is empty.",
        )
        return body

    def _build_previous_stage_query_format_feedback(
        self,
        *,
        bad_output: str,
        deterministic_reason: str,
    ) -> str:
        base_hint = (
            "Your previous response was rejected due to format.\n"
            "You are in post-submit previous-stage query mode.\n"
            "Respond with EXACTLY ONE <reply_query>...</reply_query> block.\n"
            "Do not use any other XML tags.\n"
            "Opening/closing tags must be on their own lines."
        )
        feedback = f"{base_hint}\nDeterministic parser reason: {deterministic_reason}"
        if self.format_judge is None:
            return feedback

        try:
            advice = self.format_judge.suggest(
                agent_kind="root",
                bad_output=bad_output,
                deterministic_reason=(
                    "previous-stage query mode parse error (reply_query only): "
                    f"{deterministic_reason}"
                ),
                base_hint=base_hint,
            )
        except Exception:
            advice = ""

        if not advice:
            return feedback
        preface = (
            "The following is an LLM judge analysis of why your previous response was rejected for formatting:"
        )
        return f"{feedback}\n{preface}\n{advice}"

    def _query_previous_stage(
        self,
        *,
        query_type: Literal["ask", "argue"],
        query_text: str,
    ) -> dict:
        target_idx = self.curr_phase_idx - 1
        session = self.parked_stage_sessions.get(target_idx)
        if session is None:
            return {
                "returncode": 1,
                "output": (
                    f"No queryable previous-stage session found for stage index={target_idx}. "
                    "Continue with normal stage workflow."
                ),
                "_observation_kind": "state_gate",
            }

        query_prompt = self._build_previous_stage_query_prompt(
            query_type=query_type,
            query_text=query_text,
            target_stage=session,
        )
        messages: list[dict[str, Any]] = [dict(m) for m in session.base_messages]
        messages.append({"role": "user", "content": query_prompt})
        last_error = "Unknown format error."

        for _attempt in range(1, _PREVIOUS_STAGE_QUERY_MAX_RETRIES + 1):
            sent_messages = prepare_messages_for_query(
                messages,
                state=session.trim_state,
            )
            try:
                response = session.model.query(sent_messages)
            except GlobalBudgetExceeded:
                raise
            except Exception as e:
                return {
                    "returncode": 1,
                    "output": (
                        f"Failed to query previous stage '{session.stage_name}'.\n"
                        f"{type(e).__name__}: {e}"
                    ),
                    "_observation_kind": "previous_stage_query_reply",
                }

            update_trim_state_from_response(
                session.trim_state,
                response=response,
                sent_messages=sent_messages,
            )
            content = extract_effective_response_text(response)
            messages.append({"role": "assistant", "content": content})
            try:
                reply = self._parse_reply_query_tag(content)
            except Exception as e:
                last_error = str(e)
                feedback = self._build_previous_stage_query_format_feedback(
                    bad_output=content,
                    deterministic_reason=last_error,
                )
                messages.append({"role": "user", "content": feedback})
                continue

            packet = (
                "<previous_stage_query_reply>\n"
                f"<target_stage>{session.stage_name}</target_stage>\n"
                f"<query_type>{query_type}</query_type>\n"
                "<query>\n"
                f"{query_text.strip()}\n"
                "</query>\n"
                "<reply_query>\n"
                f"{reply}\n"
                "</reply_query>\n"
                "</previous_stage_query_reply>"
            )
            return {
                "returncode": 0,
                "output": packet,
                "_observation_kind": "previous_stage_query_reply",
            }

        return {
            "returncode": 1,
            "output": (
                f"Previous-stage query failed after {_PREVIOUS_STAGE_QUERY_MAX_RETRIES} retries.\n"
                f"Last parser reason: {last_error}"
            ),
            "_observation_kind": "previous_stage_query_reply",
        }

    def _format_hint_for_stage(self) -> str:
        allowed = ", ".join(f"<{tag}>" for tag in self._allowed_action_tags())
        python_hint = (
            "Reply with EXACTLY ONE of the following tag pairs: "
            f"{allowed}. Opening/closing tags must be on their own lines, "
            "with no text after the closing tag."
        )
        python_hint += (
            "\n"
            "Think about why your previous response was rejected due to formatting, "
            "then respond again with a strictly format-compliant tag pair."
        )

        phase = self.phases[self.curr_phase_idx]
        yaml_hint = getattr(getattr(phase, "config", None), "format_error_template", "") or ""
        yaml_hint = str(yaml_hint).strip()
        if not yaml_hint:
            return python_hint
        return f"{python_hint}\n{yaml_hint}"

    def _build_format_error_feedback(self, *, bad_output: str, deterministic_reason: str) -> str:
        base_hint = self._format_hint_for_stage()
        if self.format_judge is None:
            return base_hint

        try:
            advice = self.format_judge.suggest(
                agent_kind="root",
                bad_output=bad_output,
                deterministic_reason=deterministic_reason,
                base_hint=base_hint,
            )
        except Exception:
            advice = ""

        if not advice:
            return base_hint
        preface = (
            "The following is an LLM judge analysis of why your previous response was rejected for formatting:"
        )
        return f"{base_hint}\n{preface}\n{advice}"

    def _state_help(self) -> str:
        """
        Human-readable explanation of the current control state and how to proceed.
        This is used both for blocked actions (state gate) and for non-blocking guidance.
        """
        if not self._is_child_enabled_mode():
            if self.control_state == RootControlState.IDLE:
                query_note = ""
                if self._is_inter_stage_query_enabled_mode() and self.curr_phase_idx > 0:
                    query_note = (
                        "\n- <ask_previous_stage>/<argue_previous_stage> are available to query the immediately previous stage."
                    )
                return (
                    "Current control state: IDLE\n"
                    "Meaning: direct-edit mode is active and no pending child workflow exists.\n"
                    "You can take normal root actions now (e.g. <exec_bash_cmd>, <submit_stage>/<submit>)."
                    f"{query_note}"
                )
            return (
                f"Current control state: {self.control_state}\n"
                "Meaning: child workflow is disabled in this mode, so this state is unexpected.\n"
                "To proceed: continue with root direct-edit actions."
            )

        if self.control_state == RootControlState.IDLE:
            query_note = ""
            if self.mode == "standard" and self.curr_phase_idx > 0:
                query_note = (
                    "\n- <ask_previous_stage>/<argue_previous_stage> are available in standard multi-stage mode "
                    "to query the immediately previous stage."
                )
            return (
                "Current control state: IDLE\n"
                "Meaning: no pending modify-child interaction is blocking you.\n"
                "You can take any normal root action now (e.g. <exec_bash_cmd>, <spawn_child_agent>, <submit_stage>/<submit>).\n"
                "Notes:\n"
                "- <reply_query> is only valid after you receive a <child_parent_interaction> packet.\n"
                "- <review_modify_result> is only valid after you receive a <child_review_packet>."
                f"{query_note}"
            )

        if self.control_state == RootControlState.WAITING_CHILD_REPLY:
            return (
                "Current control state: WAITING_CHILD_REPLY\n"
                "Meaning: the modify child asked for input (ask_parent/argue_parent) and is paused.\n"
                "To proceed: respond with exactly one <reply_query>...</reply_query> block addressing the child message."
            )

        if self.control_state == RootControlState.WAITING_REVIEW:
            session = self.modify_session
            attempts = getattr(session, "attempts", 0) if session is not None else 0
            allowed = self._allowed_review_decisions(attempts)
            allowed_csv = ", ".join(allowed)
            return (
                "Current control state: WAITING_REVIEW\n"
                "Meaning: a modify result is waiting for review.\n"
                "To proceed: respond with exactly one <review_modify_result>...</review_modify_result> block.\n"
                f"Allowed decisions at attempt={attempts}: {allowed_csv}\n"
                "Format:\n"
                "<review_modify_result>\n"
                "decision: accept|rework|discard\n"
                "reason: |\n"
                "  ...\n"
                "rework_task: |\n"
                "  ...   # required when decision=rework\n"
                "</review_modify_result>"
            )

        return (
            f"Current control state: {self.control_state}\n"
            "Meaning: unknown/unexpected state.\n"
            "To proceed: restart the session or inspect logs for earlier errors."
        )

    def _state_gate_feedback(self, *, attempted_action_type: str | None = None) -> str:
        header = "Action is currently blocked by control-state guard."
        attempted = f"Attempted action: {attempted_action_type}" if attempted_action_type else ""
        if attempted:
            return f"{header}\n{attempted}\n\n{self._state_help()}"
        return f"{header}\n\n{self._state_help()}"

    def _render_child_reply_request(self, event: ChildEvent) -> str:
        return (
            "<child_parent_interaction>\n"
            f"<event_type>{event.event_type}</event_type>\n"
            "<child_message>\n"
            f"{event.content}\n"
            "</child_message>\n"
            "<required_action>\n"
            "Respond with exactly one <reply_query> block. "
            "Give a concrete, reasoned response that can convince or guide the child agent.\n"
            "Format:\n"
            "<reply_query>\n"
            "...\n"
            "</reply_query>\n"
            "</required_action>\n"
            "</child_parent_interaction>"
        )

    def _render_child_review_packet(self, *, report: str, patch: str, attempts: int) -> str:
        allowed = self._allowed_review_decisions(attempts)
        allowed_csv = ",".join(allowed)
        rework_instruction = (
            "- If decision is rework, include rework_task with clear background/reason/goal/constraints.\n"
        )
        discard_instruction = ""
        if "discard" in allowed:
            discard_instruction = "- discard is allowed from this attempt onward.\n"

        return (
            "<child_review_packet>\n"
            f"<attempt>{attempts}</attempt>\n"
            f"<allowed_decisions>{allowed_csv}</allowed_decisions>\n"
            "<child_report>\n"
            f"{report}\n"
            "</child_report>\n"
            "<patch>\n"
            f"{patch}\n"
            "</patch>\n"
            "<required_action>\n"
            "Reply with exactly one <review_modify_result> block containing YAML keys:\n"
            "- decision: accept|rework"
            + ("|discard" if "discard" in allowed else "")
            + "\n"
            "- reason: |\n"
            "    ...\n"
            "- rework_task: |   # required only when decision=rework\n"
            "    ...\n"
            f"{rework_instruction}"
            f"{discard_instruction}"
            "</required_action>\n"
            "</child_review_packet>"
        )

    def _start_modify_session(self, *, agent_type: str, task: str) -> dict:
        try:
            baseline = capture_snapshot(self.exec_command, repo_path="/testbed")
        except GitSnapshotError as e:
            raise TerminatingException(
                "Internal infrastructure error: failed to capture pre-child snapshot.\n"
                f"{e}\n"
                "Modify-child flow cannot continue safely."
            )

        runner = self._build_modify_runner(agent_type=agent_type)
        session = ModifySession(
            runner=runner,
            agent_type=agent_type,
            baseline_snapshot=baseline,
        )
        self.modify_session = session

        self.log_child_agent_message(
            depth=1,
            agent_id="modify-1",
            parent_agent_id="root",
            agent_type=agent_type,
            role="assistant",
            content=(
                f"<spawn child_agent_id=modify-1 child_agent_type={agent_type} child_depth=1>\n"
                f"{task}\n"
                "</spawn>"
            ),
            agent_local_step=0,
            message_kind="spawn",
        )
        runner.start_session(
            packaged_task=task,
            depth=1,
            agent_id="modify-1",
            parent_agent_id="root",
            log_sink=self.log_child_agent_message,
        )
        return self._continue_modify_session()

    def _continue_modify_session(
        self,
        *,
        parent_message: str | None = None,
        parent_message_type: Literal["reply", "rework"] | None = None,
    ) -> dict:
        session = self.modify_session
        if session is None:
            return {
                "returncode": 1,
                "output": "No active modify session.",
                "_observation_kind": "child_review_packet",
            }

        try:
            event = session.runner.continue_until_event(
                parent_message=parent_message,
                parent_message_type=parent_message_type,
            )
        except GlobalBudgetExceeded:
            raise
        except Exception as e:
            self.modify_session = None
            self.control_state = RootControlState.IDLE
            raise TerminatingException(
                "Internal infrastructure error: modify session failed unexpectedly.\n"
                f"{type(e).__name__}: {e}\n"
                "Session was closed to avoid ambiguous state."
            )

        if event.event_type in ("ask_parent", "argue_parent"):
            self.control_state = RootControlState.WAITING_CHILD_REPLY
            return {
                "returncode": 0,
                "output": self._render_child_reply_request(event),
                "_observation_kind": "child_review_packet",
            }

        session.attempts += 1
        session.latest_report = event.content

        try:
            after = capture_snapshot(self.exec_command, repo_path="/testbed")
            patch = diff_snapshots(
                self.exec_command,
                before=session.baseline_snapshot,
                after=after,
                repo_path="/testbed",
            )
        except GitSnapshotError as e:
            self.modify_session = None
            self.control_state = RootControlState.IDLE
            raise TerminatingException(
                "Internal infrastructure error: child report received but snapshot diff failed.\n"
                f"{e}\n"
                "<child_report>\n"
                f"{event.content}\n"
                "</child_report>\n"
                "Session was closed to avoid ambiguous state."
            )

        session.latest_patch = patch
        self.control_state = RootControlState.WAITING_REVIEW

        self.log_child_agent_message(
            depth=1,
            agent_id="modify-1",
            parent_agent_id="root",
            agent_type=session.agent_type,
            role="assistant",
            content=(
                f"<return child_agent_id=modify-1 child_agent_type={session.agent_type} "
                f"child_depth=1 attempt={session.attempts}>\n"
                f"{event.content}\n"
                "</return>"
            ),
            agent_local_step=None,
            message_kind="return",
        )

        return {
            "returncode": 0,
            "output": self._render_child_review_packet(
                report=event.content,
                patch=patch,
                attempts=session.attempts,
            ),
            "_observation_kind": "child_review_packet",
        }

    def _discard_session_changes(self, session: ModifySession) -> dict:
        try:
            restore_snapshot(
                self.exec_command,
                session.baseline_snapshot,
                repo_path="/testbed",
            )
        except GitSnapshotError as e:
            return {
                "returncode": 1,
                "output": f"Discard failed while restoring baseline snapshot.\n{e}",
                "_observation_kind": "review_decision",
            }

        self.modify_session = None
        self.control_state = RootControlState.IDLE
        return {
            "returncode": 0,
            "output": "Discard completed. Child modifications were rolled back to the pre-spawn snapshot baseline.",
            "_observation_kind": "review_decision",
        }

    def parse_action(self, response: dict) -> dict:
        content = extract_effective_response_text(response)

        def _format_error(reason: str) -> FormatError:
            return FormatError(
                self._build_format_error_feedback(
                    bad_output=content,
                    deterministic_reason=reason,
                )
            )

        def extract_outer_tag(text: str) -> tuple[str, str]:
            return extract_xml_tag_pair(
                text,
                (
                    "exec_bash_cmd",
                    "spawn_child_agent",
                    "review_modify_result",
                    "reply_query",
                    "state_update_report",
                    "submit_stage",
                    "submit",
                    "ask_previous_stage",
                    "argue_previous_stage",
                ),
                missing_open_error="No action tag found",
                trailing_text_error="Extra content after the closing tag",
            )

        # Tag-based actions only (no fenced code block fallback).
        try:
            outer_lang, outer_body = extract_outer_tag(content)
        except Exception as e:
            raise _format_error(f"root parse error: {e}")

        lang = outer_lang
        body = outer_body
        if lang not in self._allowed_action_tags():
            allowed = ", ".join(self._allowed_action_tags())
            raise _format_error(
                f"root parse error: tag <{lang}> is not allowed in this stage. allowed={allowed}"
            )

        if lang == "exec_bash_cmd":
            return {"action_type": "bash", "action": body, **response}

        if lang == "submit":
            return {"action_type": "submit", "submit": body, **response}

        if lang == "submit_stage":
            if not body.strip():
                raise _format_error(
                    "root parse error: empty body for <submit_stage>."
                )
            return {"action_type": "submit_stage", "payload": body, **response}

        if lang == "reply_query":
            if not body.strip():
                raise _format_error(
                    "root parse error: empty body for <reply_query>."
                )
            return {"action_type": "reply_query", "message": body.strip(), **response}

        if lang in ("ask_previous_stage", "argue_previous_stage"):
            if not body.strip():
                raise _format_error(
                    f"root parse error: empty body for <{lang}>."
                )
            return {"action_type": lang, "query": body.strip(), **response}

        if lang == "state_update_report":
            if not body.strip():
                raise _format_error(
                    "root parse error: empty body for <state_update_report>."
                )
            return {"action_type": "state_update_report", "report": body.strip(), **response}

        def _parse_yaml_mapping(raw: str) -> dict[str, Any]:
            text = raw
            try:
                data = yaml.safe_load(text)
            except Exception:
                # Tolerate a common model mistake: an extra trailing ``` fence line.
                lines = text.splitlines()
                while lines and not lines[-1].strip():
                    lines.pop()
                while lines and lines[-1].rstrip() == "```" and lines[-1].lstrip() == "```":
                    lines.pop()
                    while lines and not lines[-1].strip():
                        lines.pop()
                cleaned = "\n".join(lines).strip()
                data = yaml.safe_load(cleaned)
            if not isinstance(data, dict):
                raise ValueError("yaml body is not a mapping")
            return data

        if lang == "review_modify_result":
            try:
                data = _parse_yaml_mapping(body)
            except Exception as e:
                raise _format_error(
                    f"root parse error: YAML parse error in <review_modify_result>: {e}"
                )

            decision = data.get("decision")
            reason = data.get("reason", "")
            rework_task = data.get("rework_task", "")
            if not isinstance(decision, str):
                raise _format_error(
                    "root parse error: <review_modify_result> requires string field 'decision'."
                )
            if reason is not None and not isinstance(reason, str):
                raise _format_error(
                    "root parse error: <review_modify_result> field 'reason' must be a string."
                )
            if rework_task is not None and not isinstance(rework_task, str):
                raise _format_error(
                    "root parse error: <review_modify_result> field 'rework_task' must be a string."
                )
            return {
                "action_type": "review_modify_result",
                "decision": decision.strip().lower(),
                "reason": (reason or "").strip(),
                "rework_task": (rework_task or "").strip(),
                **response,
            }

        # spawn_child_agent (modify spawn action)
        try:
            data = _parse_yaml_mapping(body)
        except Exception as e:
            raise _format_error(
                f"root parse error: YAML parse error in <spawn_child_agent>: {e}"
            )

        agent_type = data.get("agent_type")
        task = data.get("task")
        if not isinstance(task, str) or not task.strip():
            raise _format_error(
                "root parse error: <spawn_child_agent> requires non-empty string field 'task'."
            )

        if agent_type != "modify":
            raise _format_error(
                "root parse error: <spawn_child_agent> field 'agent_type' must be 'modify'."
            )

        return {"action_type": "modify", "agent_type": agent_type, "task": task, **response}

    def execute_action(self, action: dict) -> dict:
        phase = self.phases[self.curr_phase_idx]
        action_type = action.get("action_type", "bash")
        is_final_stage = self._is_final_stage()

        if action_type == "submit":
            if self.control_state != RootControlState.IDLE:
                return {
                    "returncode": 1,
                    "output": self._state_gate_feedback(attempted_action_type=action_type),
                    "_observation_kind": "state_gate",
                }
            if not is_final_stage:
                return {
                    "returncode": 1,
                    "output": (
                        "Current stage is not the final stage. "
                        "Use <submit_stage>...</submit_stage> to finish this stage."
                    ),
                    "_observation_kind": "state_gate",
                }
            self._finalize_and_submit()

        if action_type == "submit_stage":
            if self.control_state != RootControlState.IDLE:
                return {
                    "returncode": 1,
                    "output": self._state_gate_feedback(attempted_action_type=action_type),
                    "_observation_kind": "state_gate",
                }
            if is_final_stage:
                return {
                    "returncode": 1,
                    "output": (
                        "Current stage is the final stage. "
                        "Use <submit>...</submit> to finalize and submit patch."
                    ),
                    "_observation_kind": "state_gate",
                }
            raise StageSubmitted(action.get("payload", ""))

        if action_type == "modify":
            if not self._is_child_enabled_mode():
                return {
                    "returncode": 1,
                    "output": "Modify child workflow is disabled in mode=no_modify_agent.",
                    "_observation_kind": "state_gate",
                }
            if self.control_state != RootControlState.IDLE:
                return {
                    "returncode": 1,
                    "output": self._state_gate_feedback(attempted_action_type=action_type),
                    "_observation_kind": "state_gate",
                }
            return self._start_modify_session(agent_type=action["agent_type"], task=action["task"])

        if action_type == "reply_query":
            if not self._is_child_enabled_mode():
                return {
                    "returncode": 1,
                    "output": "Query reply is unavailable in mode=no_modify_agent.",
                    "_observation_kind": "state_gate",
                }
            if self.control_state != RootControlState.WAITING_CHILD_REPLY or self.modify_session is None:
                return {
                    "returncode": 1,
                    "output": self._state_gate_feedback(attempted_action_type=action_type),
                    "_observation_kind": "state_gate",
                }
            return self._continue_modify_session(
                parent_message=action["message"],
                parent_message_type="reply",
            )

        if action_type in ("ask_previous_stage", "argue_previous_stage"):
            if self.control_state != RootControlState.IDLE:
                return {
                    "returncode": 1,
                    "output": self._state_gate_feedback(attempted_action_type=action_type),
                    "_observation_kind": "state_gate",
                }
            if not self._can_query_previous_stage():
                return {
                    "returncode": 1,
                    "output": (
                        "ask/argue to previous stage is unavailable in the current context.\n"
                        "Requirements: mode in {standard, no_modify_agent}, current stage index > 0, and previous stage session archived."
                    ),
                    "_observation_kind": "state_gate",
                }
            query_type: Literal["ask", "argue"] = (
                "ask" if action_type == "ask_previous_stage" else "argue"
            )
            return self._query_previous_stage(
                query_type=query_type,
                query_text=action.get("query", ""),
            )

        if action_type == "review_modify_result":
            if not self._is_child_enabled_mode():
                return {
                    "returncode": 1,
                    "output": "Child review is unavailable in mode=no_modify_agent.",
                    "_observation_kind": "state_gate",
                }
            session = self.modify_session
            if self.control_state != RootControlState.WAITING_REVIEW or session is None:
                return {
                    "returncode": 1,
                    "output": self._state_gate_feedback(attempted_action_type=action_type),
                    "_observation_kind": "state_gate",
                }

            decision = action["decision"]
            allowed_decisions = self._allowed_review_decisions(session.attempts)
            if decision not in allowed_decisions:
                return {
                    "returncode": 1,
                    "output": (
                        f"Decision '{decision}' is not allowed at attempt={session.attempts}. "
                        f"Allowed: {', '.join(allowed_decisions)}"
                    ),
                    "_observation_kind": "review_decision",
                }

            if decision == "accept":
                self.modify_session = None
                self.control_state = RootControlState.IDLE
                state_report_reminder = (
                    "Per the task instructions, provide a state update report.\n"
                    "Format:\n"
                    "<state_update_report>\n"
                    "## Project Progress\n"
                    "...\n"
                    "## Current Project State\n"
                    "...\n"
                    "## Updated Understanding\n"
                    "...\n"
                    "## Next Goals\n"
                    "...\n"
                    "</state_update_report>"
                )
                return {
                    "returncode": 0,
                    "output": f"Accepted. Continue with your next action.\n\n{state_report_reminder}",
                    "_observation_kind": "review_decision",
                }

            if decision == "rework":
                rework_task = action.get("rework_task", "").strip()
                if not rework_task:
                    return {
                        "returncode": 1,
                        "output": "rework decision requires a non-empty rework_task field.",
                        "_observation_kind": "review_decision",
                    }
                return self._continue_modify_session(
                    parent_message=rework_task,
                    parent_message_type="rework",
                )

            # decision == "discard"
            return self._discard_session_changes(session)

        if action_type == "state_update_report":
            if not self._is_child_enabled_mode():
                return {
                    "returncode": 1,
                    "output": "state_update_report is unavailable in mode=no_modify_agent.",
                    "_observation_kind": "state_gate",
                }
            message = "State update report recorded. Continue with your next action."
            if self.control_state != RootControlState.IDLE:
                message = f"{message}\n\n{self._state_help()}"
            return {
                "returncode": 0,
                "output": message,
                "_observation_kind": "state_update_report",
            }

        if self.control_state != RootControlState.IDLE:
            return {
                "returncode": 1,
                "output": self._state_gate_feedback(attempted_action_type=action_type),
                "_observation_kind": "state_gate",
            }

        # default: root bash
        violation_reason = _root_write_violation_reason(
            command=action["action"],
            mode=self.mode,
        )
        if violation_reason is not None:
            return {
                "returncode": 1,
                "output": (
                    f"{_root_write_guard_prefix(mode=self.mode)}\n"
                    f"Blocked command reason: {violation_reason}\n"
                    f"Blocked command: {action['action']}"
                ),
                "_observation_kind": "state_guard",
            }

        try:
            output = self.env.execute(action["action"])
        except subprocess.TimeoutExpired as e:
            output = e.output.decode(
                "utf-8", errors="replace") if e.output else ""
            raise ExecutionTimeoutError(
                phase.render_template(
                    phase.config.timeout_template, action=action, output=output
                )
            )
        except TimeoutError:
            raise ExecutionTimeoutError(
                phase.render_template(
                    phase.config.timeout_template, action=action, output=""
                )
            )

        self.has_finished(output)

        return output

    def has_finished(self, output: dict[str, str]):
        """Raises Submitted exception with final output if the agent has finished its task."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() in [
            "MINI_SWE_AGENT_FINAL_OUTPUT",
            "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        ]:
            if self.curr_phase_idx != len(self.phases) - 1:
                raise NonTerminatingException(
                    "Detected final-output sentinel in a non-final stage. "
                    "Use <submit_stage>...</submit_stage> to end this stage."
                )
            self._finalize_and_submit()
