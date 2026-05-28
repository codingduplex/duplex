from __future__ import annotations

import sys
import types
import unittest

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

if "minisweagent.agents" not in sys.modules:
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

if "minisweagent.models" not in sys.modules:
    models_mod = types.ModuleType("minisweagent.models")
    models_mod.get_model = lambda config=None: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.models"] = models_mod

if "minisweagent.models.litellm_model" not in sys.modules:
    litellm_mod = types.ModuleType("minisweagent.models.litellm_model")

    class _LitellmModel:
        pass

    litellm_mod.LitellmModel = _LitellmModel  # type: ignore[attr-defined]
    sys.modules["minisweagent.models.litellm_model"] = litellm_mod

if "minisweagent.run" not in sys.modules:
    run_mod = types.ModuleType("minisweagent.run")
    run_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run"] = run_mod

if "minisweagent.run.utils" not in sys.modules:
    run_utils_mod = types.ModuleType("minisweagent.run.utils")
    run_utils_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils"] = run_utils_mod

if "minisweagent.run.utils.save" not in sys.modules:
    save_mod = types.ModuleType("minisweagent.run.utils.save")
    save_mod.save_traj = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils.save"] = save_mod

import agent as agent_module
from agent import MyAgent
from subagents.git_snapshot import GitSnapshot, GitSnapshotError


class ProjectModificationsNameStatusTests(unittest.TestCase):
    def _build_agent_stub(self, *, curr_phase_idx: int, initial_snapshot: object, base_commit: str) -> MyAgent:
        stub = MyAgent.__new__(MyAgent)
        stub.curr_phase_idx = curr_phase_idx
        stub.initial_snapshot = initial_snapshot
        stub.base_commit = base_commit
        return stub

    def test_stage1_returns_empty(self) -> None:
        agent = self._build_agent_stub(
            curr_phase_idx=0,
            initial_snapshot=GitSnapshot(tree="a" * 40),
            base_commit="base123",
        )
        agent.exec_command = lambda _command: (0, b"should-not-be-used")
        self.assertEqual(agent._compute_project_modifications(), "")

    def test_snapshot_path_uses_name_status_output(self) -> None:
        agent = self._build_agent_stub(
            curr_phase_idx=1,
            initial_snapshot=GitSnapshot(tree="1" * 40),
            base_commit="base123",
        )
        command_calls: list[str] = []

        def _exec(command: str):
            command_calls.append(command)
            return (0, b"")

        agent.exec_command = _exec

        orig_capture = agent_module.capture_snapshot
        orig_list = agent_module.list_snapshot_changes_name_status
        try:
            agent_module.capture_snapshot = (
                lambda exec_command, repo_path="/testbed": GitSnapshot(tree="2" * 40)
            )
            agent_module.list_snapshot_changes_name_status = (
                lambda exec_command, before, after, repo_path="/testbed": "M\tfoo.py\nA\tbar.py\n"
            )

            out = agent._compute_project_modifications()
        finally:
            agent_module.capture_snapshot = orig_capture
            agent_module.list_snapshot_changes_name_status = orig_list

        self.assertEqual(out, "M\tfoo.py\nA\tbar.py\n")
        self.assertNotIn("diff --git", out)
        self.assertEqual(command_calls, [])

    def test_snapshot_failure_falls_back_to_base_commit_name_status(self) -> None:
        agent = self._build_agent_stub(
            curr_phase_idx=1,
            initial_snapshot=GitSnapshot(tree="1" * 40),
            base_commit="base123",
        )
        command_calls: list[str] = []

        def _exec(command: str):
            command_calls.append(command)
            return (0, b"M\tpkg/core.py\n")

        agent.exec_command = _exec

        orig_capture = agent_module.capture_snapshot
        try:
            def _raise_snapshot(*_args, **_kwargs):
                raise GitSnapshotError("snapshot diff failed")

            agent_module.capture_snapshot = _raise_snapshot
            out = agent._compute_project_modifications()
        finally:
            agent_module.capture_snapshot = orig_capture

        self.assertEqual(out, "M\tpkg/core.py\n")
        self.assertEqual(len(command_calls), 1)
        self.assertIn("git -C /testbed diff --name-status --find-renames=50% --no-color base123", command_calls[0])

    def test_fallback_failure_preserves_existing_error_prefix(self) -> None:
        agent = self._build_agent_stub(
            curr_phase_idx=2,
            initial_snapshot=GitSnapshot(tree="1" * 40),
            base_commit="base123",
        )

        agent.exec_command = lambda _command: (1, b"fatal: fallback diff failed")

        orig_capture = agent_module.capture_snapshot
        try:
            def _raise_snapshot(*_args, **_kwargs):
                raise GitSnapshotError("snapshot failed")

            agent_module.capture_snapshot = _raise_snapshot
            out = agent._compute_project_modifications()
        finally:
            agent_module.capture_snapshot = orig_capture

        self.assertTrue(
            out.startswith("[project_modifications unavailable: fallback git diff failed]\nrc=1\n")
        )
        self.assertIn("fatal: fallback diff failed", out)


if __name__ == "__main__":
    unittest.main()
