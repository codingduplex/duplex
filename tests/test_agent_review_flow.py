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

    class _Environment:  # pragma: no cover - test stub
        pass

    minisweagent_mod.Environment = _Environment  # type: ignore[attr-defined]
    sys.modules["minisweagent"] = minisweagent_mod

    agents_mod = types.ModuleType("minisweagent.agents")
    default_mod = types.ModuleType("minisweagent.agents.default")

    class _DefaultAgent:  # pragma: no cover - test stub
        pass

    class _LimitsExceeded(Exception):
        pass

    class _FormatError(Exception):
        pass

    class _ExecutionTimeoutError(Exception):
        pass

    class _NonTerminatingException(Exception):
        pass

    class _TerminatingException(Exception):
        pass

    class _Submitted(Exception):
        pass

    default_mod.DefaultAgent = _DefaultAgent  # type: ignore[attr-defined]
    default_mod.LimitsExceeded = _LimitsExceeded  # type: ignore[attr-defined]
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

    class _LitellmModel:  # pragma: no cover - test stub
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

import agent as agent_module
from agent import GitSnapshot, ModifySession, MyAgent, RootControlState


class _DummyPhase:
    def name(self) -> str:
        return "Root"


class _DummyRunner:
    pass


def _build_agent_stub() -> MyAgent:
    agent = MyAgent.__new__(MyAgent)
    agent.phases = [_DummyPhase()]
    agent.curr_phase_idx = 0
    agent.control_state = RootControlState.IDLE
    agent.modify_session = None
    agent.mode = "standard"
    agent.allow_empty_submission = True
    agent.steps = 1
    agent.steps_curr_phase = 1
    return agent


class AgentReviewFlowTests(unittest.TestCase):
    def test_discard_blocked_before_third_attempt(self) -> None:
        agent = _build_agent_stub()
        agent.control_state = RootControlState.WAITING_REVIEW
        agent.modify_session = ModifySession(
            runner=_DummyRunner(),  # type: ignore[arg-type]
            agent_type="modify",
            baseline_snapshot=GitSnapshot(tree="abc123"),
            attempts=2,
            latest_report="report",
            latest_patch="diff --git a/a b/a\n",
        )

        out = agent.execute_action(
            {"action_type": "review_modify_result", "decision": "discard", "reason": "", "rework_task": ""}
        )
        self.assertEqual(out["returncode"], 1)
        self.assertIn("not allowed", out["output"])
        self.assertEqual(agent.control_state, RootControlState.WAITING_REVIEW)

    def test_accept_is_non_blocking_and_state_report_optional(self) -> None:
        agent = _build_agent_stub()
        agent.control_state = RootControlState.WAITING_REVIEW
        agent.modify_session = ModifySession(
            runner=_DummyRunner(),  # type: ignore[arg-type]
            agent_type="modify",
            baseline_snapshot=GitSnapshot(tree="abc123"),
            attempts=1,
            latest_report="report",
            latest_patch="",
        )

        accept_out = agent.execute_action(
            {"action_type": "review_modify_result", "decision": "accept", "reason": "", "rework_task": ""}
        )
        self.assertEqual(accept_out["returncode"], 0)
        self.assertEqual(agent.control_state, RootControlState.IDLE)
        self.assertIsNone(agent.modify_session)
        self.assertIn("task instructions", accept_out["output"])
        self.assertIn("<state_update_report>", accept_out["output"])

        report_out = agent.execute_action(
            {"action_type": "state_update_report", "report": "## Project Progress\nok"}
        )
        self.assertEqual(report_out["returncode"], 0)
        self.assertEqual(agent.control_state, RootControlState.IDLE)

    def test_state_update_report_allowed_while_waiting_review(self) -> None:
        agent = _build_agent_stub()
        agent.control_state = RootControlState.WAITING_REVIEW
        agent.modify_session = ModifySession(
            runner=_DummyRunner(),  # type: ignore[arg-type]
            agent_type="modify",
            baseline_snapshot=GitSnapshot(tree="abc123"),
            attempts=1,
            latest_report="report",
            latest_patch="diff --git a/a b/a\n",
        )

        report_out = agent.execute_action(
            {"action_type": "state_update_report", "report": "## Project Progress\nok"}
        )
        self.assertEqual(report_out["returncode"], 0)
        self.assertEqual(agent.control_state, RootControlState.WAITING_REVIEW)
        self.assertIn("waiting for review", report_out["output"])

    def test_discard_restores_baseline_snapshot(self) -> None:
        agent = _build_agent_stub()
        agent.control_state = RootControlState.WAITING_REVIEW
        agent.exec_command = lambda command: (0, b"")  # type: ignore[attr-defined]
        agent.modify_session = ModifySession(
            runner=_DummyRunner(),  # type: ignore[arg-type]
            agent_type="modify",
            baseline_snapshot=GitSnapshot(tree="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"),
            attempts=3,
            latest_report="report",
            latest_patch="diff --git a/a b/a\n",
        )

        called: list[dict[str, str]] = []
        original_restore = agent_module.restore_snapshot

        def _fake_restore(exec_command, target, *, repo_path="/testbed"):
            _ = exec_command
            called.append({"tree": target.tree, "repo_path": repo_path})

        agent_module.restore_snapshot = _fake_restore  # type: ignore[assignment]
        try:
            out = agent.execute_action(
                {
                    "action_type": "review_modify_result",
                    "decision": "discard",
                    "reason": "",
                    "rework_task": "",
                }
            )
        finally:
            agent_module.restore_snapshot = original_restore  # type: ignore[assignment]

        self.assertEqual(out["returncode"], 0)
        self.assertEqual(agent.control_state, RootControlState.IDLE)
        self.assertIsNone(agent.modify_session)
        self.assertEqual(len(called), 1)
        self.assertEqual(called[0]["tree"], "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef")
        self.assertEqual(called[0]["repo_path"], "/testbed")


if __name__ == "__main__":
    unittest.main()
