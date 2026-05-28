from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

if "docker" not in sys.modules:
    docker_stub = types.ModuleType("docker")
    docker_stub.from_env = lambda: None  # type: ignore[attr-defined]
    sys.modules["docker"] = docker_stub

if "minisweagent" not in sys.modules:
    minisweagent_mod = types.ModuleType("minisweagent")
    minisweagent_mod.__path__ = []  # type: ignore[attr-defined]

    class _Environment:
        pass

    minisweagent_mod.Environment = _Environment  # type: ignore[attr-defined]
    sys.modules["minisweagent"] = minisweagent_mod

    agents_mod = types.ModuleType("minisweagent.agents")
    default_mod = types.ModuleType("minisweagent.agents.default")

    class _DefaultAgent:
        pass

    class _FormatError(Exception):
        pass

    class _ExecutionTimeoutError(Exception):
        pass

    class _NonTerminatingException(Exception):
        pass

    class _TerminatingException(Exception):
        pass

    class _Submitted(_TerminatingException):
        pass

    default_mod.DefaultAgent = _DefaultAgent  # type: ignore[attr-defined]
    default_mod.FormatError = _FormatError  # type: ignore[attr-defined]
    default_mod.ExecutionTimeoutError = _ExecutionTimeoutError  # type: ignore[attr-defined]
    default_mod.NonTerminatingException = _NonTerminatingException  # type: ignore[attr-defined]
    default_mod.TerminatingException = _TerminatingException  # type: ignore[attr-defined]
    default_mod.Submitted = _Submitted  # type: ignore[attr-defined]
    sys.modules["minisweagent.agents"] = agents_mod
    sys.modules["minisweagent.agents.default"] = default_mod

    models_mod = types.ModuleType("minisweagent.models")
    models_mod.get_model = lambda config=None: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.models"] = models_mod

    litellm_mod = types.ModuleType("minisweagent.models.litellm_model")

    class _LitellmModel:
        pass

    litellm_mod.LitellmModel = _LitellmModel  # type: ignore[attr-defined]
    sys.modules["minisweagent.models.litellm_model"] = litellm_mod

    run_mod = types.ModuleType("minisweagent.run")
    run_mod.__path__ = []  # type: ignore[attr-defined]
    run_utils_mod = types.ModuleType("minisweagent.run.utils")
    run_utils_mod.__path__ = []  # type: ignore[attr-defined]
    save_mod = types.ModuleType("minisweagent.run.utils.save")
    save_mod.save_traj = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.run"] = run_mod
    sys.modules["minisweagent.run.utils"] = run_utils_mod
    sys.modules["minisweagent.run.utils.save"] = save_mod

from agent import (
    MyAgent,
    RootControlState,
    Submitted,
    TerminatingException,
    _EMPTY_PATCH_SUBMIT_BLOCK_MSG,
)
from subagents.global_budget import GlobalBudgetExceeded, configure_global_budget
from subagents.git_snapshot import GitSnapshotError
from subagents.modify_runner import ModifyRunner


class _ModifyEnv:
    def execute(self, command: str):
        return {"returncode": 0, "output": f"ok: {command}"}


class _BudgetFailModel:
    def query(self, _messages):
        raise GlobalBudgetExceeded("budget reached")


class _QueryFailure(Exception):
    def __init__(self, content: str):
        super().__init__("provider failed")
        self.response_object = {"choices": [{"message": {"content": content}}]}


class _FailWithAssistantContentModel:
    def __init__(self, content: str):
        self._content = content

    def query(self, _messages):
        raise _QueryFailure(self._content)


class GlobalBudgetTerminationFlowTests(unittest.TestCase):
    def test_root_run_git_sanitize_failure_raises_terminating_exception(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        agent.extra_template_vars = {}
        agent.steps = 0
        agent.steps_curr_phase = 0
        agent.curr_phase_idx = 0
        agent.phases = [object()]
        agent.control_state = RootControlState.IDLE
        agent.modify_session = None
        agent.base_commit = ""
        agent.initial_snapshot = None
        agent.root_backoff = None
        agent.traj_writer = None

        def _exec_command(command: str):
            if "git -C \"$repo\" init -q" in command:
                return 1, b"sanitize failed"
            return 0, b"deadbeef\n"

        agent.exec_command = _exec_command
        agent.init_context = lambda: None
        agent.step = lambda: None
        agent.add_message = lambda *_args, **_kwargs: None

        with self.assertRaises(TerminatingException) as ctx:
            agent.run("dummy task")
        self.assertIn("failed to sanitize future git metadata", str(ctx.exception))

    def test_git_sanitize_recreates_repo_and_keeps_gitignore(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        logged: list[tuple[str, str]] = []
        seen_sanitize_command: list[str] = []

        agent.extra_template_vars = {}
        agent.steps = 0
        agent.steps_curr_phase = 0
        agent.curr_phase_idx = 0
        agent.phases = [object()]
        agent.control_state = RootControlState.IDLE
        agent.modify_session = None
        agent.base_commit = ""
        agent.initial_snapshot = None
        agent.root_backoff = None
        agent.traj_writer = None

        def _exec_command(command: str):
            if "ARGUE_AGENT_SANITIZED_BASELINE" in command:
                seen_sanitize_command.append(command)
                return 0, b""
            if "git -C /testbed log -1 --format=%H" in command:
                return 0, b"deadbeef\n"
            return 0, b""

        agent.exec_command = _exec_command
        agent.init_context = lambda: None
        agent.step = lambda: (_ for _ in ()).throw(TerminatingException("done"))
        agent.add_message = lambda role, content, **kwargs: logged.append((role, content))

        status, result = agent.run("dummy task")

        self.assertEqual(status, TerminatingException.__name__)
        self.assertEqual(result, "done")
        self.assertEqual(len(seen_sanitize_command), 1)
        sanitize = seen_sanitize_command[0]
        self.assertIn("rm -rf \"$repo/.git\"", sanitize)
        self.assertNotIn(".gitignore", sanitize)
        self.assertIn("git -C \"$repo\" init -q", sanitize)
        self.assertIn("git -C \"$repo\" add -A", sanitize)
        self.assertIn("git -C \"$repo\" commit --allow-empty", sanitize)

    def test_root_run_budget_exceeded_terminates_without_backoff(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        logged: list[tuple[str, str]] = []
        backoff_called: list[bool] = []

        agent.extra_template_vars = {}
        agent.steps = 0
        agent.steps_curr_phase = 0
        agent.curr_phase_idx = 0
        agent.phases = [object()]
        agent.control_state = RootControlState.IDLE
        agent.modify_session = None
        agent.base_commit = ""
        agent.initial_snapshot = None
        agent.root_backoff = None
        agent.traj_writer = None

        agent.exec_command = lambda command: (0, b"deadbeef\n")
        agent.init_context = lambda: None
        agent.step = lambda: (_ for _ in ()).throw(GlobalBudgetExceeded("budget reached"))
        agent.add_message = lambda role, content, **kwargs: logged.append((role, content))
        agent._handle_root_terminating_exception_backoff = (
            lambda **kwargs: backoff_called.append(True) or True
        )

        status, result = agent.run("dummy task")

        self.assertEqual(status, "GlobalBudgetExceeded")
        self.assertIn("Terminating case due to global budget policy.", result)
        self.assertIn("budget_snapshot:", result)
        self.assertEqual(backoff_called, [])
        self.assertTrue(any("global budget policy" in content for _, content in logged))

    def test_modify_runner_budget_exception_propagates_directly(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        runner = ModifyRunner(env=_ModifyEnv(), model=_BudgetFailModel())
        runner.start_session(packaged_task="task", depth=1)

        handler_called: list[bool] = []
        runner._handle_terminating_exception_backoff = (
            lambda **kwargs: handler_called.append(True)
        )  # type: ignore[method-assign]

        with self.assertRaises(GlobalBudgetExceeded):
            runner.continue_until_event()
        self.assertEqual(handler_called, [])

    def test_root_run_submitted_bypasses_backoff(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        logged: list[tuple[str, str]] = []
        backoff_called: list[bool] = []

        agent.extra_template_vars = {}
        agent.steps = 0
        agent.steps_curr_phase = 0
        agent.curr_phase_idx = 0
        agent.phases = [object()]
        agent.control_state = RootControlState.IDLE
        agent.modify_session = None
        agent.base_commit = ""
        agent.initial_snapshot = None
        agent.root_backoff = None
        agent.traj_writer = None

        agent.exec_command = lambda command: (0, b"deadbeef\n")
        agent.init_context = lambda: None
        agent.step = lambda: (_ for _ in ()).throw(Submitted("patch-text"))
        agent.add_message = lambda role, content, **kwargs: logged.append((role, content))
        agent._handle_root_terminating_exception_backoff = (
            lambda **kwargs: backoff_called.append(True) or True
        )

        status, result = agent.run("dummy task")

        self.assertEqual(status, Submitted.__name__)
        self.assertEqual(result, "patch-text")
        self.assertEqual(backoff_called, [])
        self.assertTrue(any(content == "patch-text" for _, content in logged))

    def test_root_run_sentinel_completion_bypasses_backoff(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        logged: list[tuple[str, str]] = []
        backoff_called: list[bool] = []

        agent.extra_template_vars = {}
        agent.steps = 0
        agent.steps_curr_phase = 0
        agent.curr_phase_idx = 0
        agent.phases = [object()]  # final stage
        agent.control_state = RootControlState.IDLE
        agent.modify_session = None
        agent.base_commit = ""
        agent.initial_snapshot = None
        agent.root_backoff = None
        agent.traj_writer = None

        agent.exec_command = lambda command: (0, b"deadbeef\n")
        agent.init_context = lambda: None
        agent._finalize_and_submit = lambda: (_ for _ in ()).throw(Submitted("patch-from-sentinel"))
        agent.step = lambda: agent.has_finished({"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"})
        agent.add_message = lambda role, content, **kwargs: logged.append((role, content))
        agent._handle_root_terminating_exception_backoff = (
            lambda **kwargs: backoff_called.append(True) or True
        )

        status, result = agent.run("dummy task")

        self.assertEqual(status, Submitted.__name__)
        self.assertEqual(result, "patch-from-sentinel")
        self.assertEqual(backoff_called, [])
        self.assertTrue(any(content == "patch-from-sentinel" for _, content in logged))

    def test_root_run_post_backoff_terminating_exception_is_logged_to_messages(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        logged: list[tuple[str, str]] = []

        agent.extra_template_vars = {}
        agent.steps = 0
        agent.steps_curr_phase = 0
        agent.curr_phase_idx = 0
        agent.phases = [object()]
        agent.control_state = RootControlState.IDLE
        agent.modify_session = None
        agent.base_commit = ""
        agent.initial_snapshot = None
        agent.root_backoff = None
        agent.traj_writer = None

        agent.exec_command = lambda command: (0, b"deadbeef\n")
        agent.init_context = lambda: None
        agent.step = lambda: None
        agent._record_root_checkpoint = lambda: None
        agent._maybe_root_periodic_backoff = (
            lambda: (_ for _ in ()).throw(TerminatingException("post-backoff failure"))
        )
        agent.add_message = lambda role, content, **kwargs: logged.append((role, content))

        status, result = agent.run("dummy task")

        self.assertEqual(status, TerminatingException.__name__)
        self.assertIn("post-backoff failure", result)
        self.assertTrue(any(role == "user" and "post-backoff failure" in content for role, content in logged))

    def test_root_run_empty_patch_terminating_exception_bypasses_backoff(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        logged: list[tuple[str, str]] = []
        backoff_called: list[bool] = []

        agent.extra_template_vars = {}
        agent.steps = 0
        agent.steps_curr_phase = 0
        agent.curr_phase_idx = 0
        agent.phases = [object()]
        agent.control_state = RootControlState.IDLE
        agent.modify_session = None
        agent.base_commit = ""
        agent.initial_snapshot = None
        agent.root_backoff = object()
        agent.traj_writer = None

        agent.exec_command = lambda command: (0, b"deadbeef\n")
        agent.init_context = lambda: None
        agent.step = lambda: (_ for _ in ()).throw(TerminatingException(_EMPTY_PATCH_SUBMIT_BLOCK_MSG))
        agent.add_message = lambda role, content, **kwargs: logged.append((role, content))
        agent._handle_root_terminating_exception_backoff = (
            lambda **kwargs: backoff_called.append(True) or True
        )

        status, result = agent.run("dummy task")

        self.assertEqual(status, TerminatingException.__name__)
        self.assertIn("Submit blocked: patch is empty", result)
        self.assertEqual(backoff_called, [])
        self.assertTrue(any("Submit blocked: patch is empty" in content for _, content in logged))

    def test_root_run_non_empty_terminating_exception_still_uses_backoff(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        logged: list[tuple[str, str]] = []
        backoff_called: list[bool] = []

        agent.extra_template_vars = {}
        agent.steps = 0
        agent.steps_curr_phase = 0
        agent.curr_phase_idx = 0
        agent.phases = [object()]
        agent.control_state = RootControlState.IDLE
        agent.modify_session = None
        agent.base_commit = ""
        agent.initial_snapshot = None
        agent.root_backoff = object()
        agent.traj_writer = None

        agent.exec_command = lambda command: (0, b"deadbeef\n")
        agent.init_context = lambda: None
        agent.step = lambda: (_ for _ in ()).throw(TerminatingException("boom"))
        agent.add_message = lambda role, content, **kwargs: logged.append((role, content))
        agent._handle_root_terminating_exception_backoff = (
            lambda **kwargs: backoff_called.append(True) or False
        )

        status, result = agent.run("dummy task")

        self.assertEqual(status, TerminatingException.__name__)
        self.assertEqual(result, "boom")
        self.assertEqual(backoff_called, [True])
        self.assertTrue(any(content == "boom" for _, content in logged))

    def test_finalize_empty_diff_uses_constant_message(self) -> None:
        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        agent.container_id = "dummy"
        agent.allow_empty_submission = False
        agent.traj_writer = None
        agent._build_submission_patch_text = lambda: ""

        with self.assertRaises(TerminatingException) as ctx:
            agent._finalize_and_submit()
        self.assertEqual(str(ctx.exception), _EMPTY_PATCH_SUBMIT_BLOCK_MSG)

    def test_build_submission_patch_text_prefers_snapshot_diff(self) -> None:
        agent = MyAgent.__new__(MyAgent)
        agent.initial_snapshot = SimpleNamespace(tree="base-tree")
        agent.base_commit = "base-commit"
        agent.exec_command = lambda command: self.fail(f"unexpected exec_command: {command}")

        with (
            mock.patch("agent.capture_snapshot", return_value=SimpleNamespace(tree="current-tree")) as capture_mock,
            mock.patch("agent.diff_snapshots", return_value="snapshot patch\n") as diff_mock,
        ):
            diff_text = agent._build_submission_patch_text()

        self.assertEqual(diff_text, "snapshot patch\n")
        capture_mock.assert_called_once_with(agent.exec_command, repo_path="/testbed")
        diff_mock.assert_called_once_with(
            agent.exec_command,
            before=agent.initial_snapshot,
            after=SimpleNamespace(tree="current-tree"),
            repo_path="/testbed",
        )

    def test_build_submission_patch_text_falls_back_to_base_commit_diff(self) -> None:
        agent = MyAgent.__new__(MyAgent)
        agent.initial_snapshot = SimpleNamespace(tree="base-tree")
        agent.base_commit = "baseline-commit"

        seen_commands: list[str] = []

        def _exec_command(command: str):
            seen_commands.append(command)
            if command == "git -C /testbed diff --no-color baseline-commit":
                return 0, b"fallback patch\n"
            return 1, b"unexpected command"

        agent.exec_command = _exec_command

        with mock.patch("agent.capture_snapshot", side_effect=GitSnapshotError("snapshot failed")):
            diff_text = agent._build_submission_patch_text()

        self.assertEqual(diff_text, "fallback patch\n")
        self.assertEqual(seen_commands, ["git -C /testbed diff --no-color baseline-commit"])

    def test_build_submission_patch_text_fallback_failure_raises_terminating_exception(self) -> None:
        agent = MyAgent.__new__(MyAgent)
        agent.initial_snapshot = SimpleNamespace(tree="base-tree")
        agent.base_commit = "baseline-commit"

        def _exec_command(command: str):
            self.assertEqual(command, "git -C /testbed diff --no-color baseline-commit")
            return 1, b"fatal: bad base\n"

        agent.exec_command = _exec_command

        with (
            mock.patch("agent.capture_snapshot", side_effect=GitSnapshotError("snapshot failed")),
            self.assertRaises(TerminatingException) as ctx,
        ):
            agent._build_submission_patch_text()

        self.assertIn("Submit patch generation failed from initial baseline.", str(ctx.exception))
        self.assertIn("Snapshot diff error: snapshot failed", str(ctx.exception))
        self.assertIn("Fallback git diff against base commit failed", str(ctx.exception))

    def test_build_submission_patch_text_without_initial_baseline_raises_terminating_exception(self) -> None:
        agent = MyAgent.__new__(MyAgent)
        agent.initial_snapshot = None
        agent.base_commit = ""
        agent.exec_command = lambda command: self.fail(f"unexpected exec_command: {command}")

        with self.assertRaises(TerminatingException) as ctx:
            agent._build_submission_patch_text()

        self.assertIn("No initial snapshot or base commit is available.", str(ctx.exception))

    def test_root_query_failure_is_wrapped_for_terminating_backoff(self) -> None:
        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        captured: list[dict[str, str]] = []

        long_content = "A" * 9000
        phase = SimpleNamespace(model=_FailWithAssistantContentModel(long_content))
        agent.curr_phase_idx = 0
        agent.phases = [phase]
        agent.prompt_messages = [{"role": "user", "content": "x"}]
        agent._assistant_excerpt_chars_on_query_error = 128

        def _capture_add_message(role, content, message_kind="message", **kwargs):
            _ = kwargs
            captured.append({"role": role, "content": content, "message_kind": message_kind})

        agent.add_message = _capture_add_message

        with self.assertRaises(TerminatingException) as ctx:
            agent.query()

        self.assertIn("Model query failed before assistant response was fully accepted", str(ctx.exception))
        self.assertTrue(captured)
        self.assertEqual(captured[-1]["role"], "assistant")
        self.assertEqual(captured[-1]["message_kind"], "assistant_partial_error")
        self.assertIn("truncated for backoff", captured[-1]["content"])
        self.assertLessEqual(len(captured[-1]["content"]), 400)


if __name__ == "__main__":
    unittest.main()
