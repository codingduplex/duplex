from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace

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

from agent import MyAgent, TerminatingException
from subagents.backoff_runtime import BackoffCheckpoint, BackoffController, BackoffDecision
from subagents.git_snapshot import GitSnapshot, GitSnapshotError


class _FixedEvaluator:
    def __init__(self, decision: BackoffDecision):
        self.decision = decision

    def evaluate(self, *, log_messages, candidate_steps):
        _ = log_messages
        _ = candidate_steps
        return self.decision


class _ExplodingEvaluator:
    def evaluate(self, *, log_messages, candidate_steps):
        _ = log_messages
        _ = candidate_steps
        raise AssertionError("evaluator should not be called when terminating backoff check is disabled")


class TerminatingExceptionForcedRollbackTests(unittest.TestCase):
    def _build_agent_stub(self) -> MyAgent:
        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        agent.traj_messages = []
        agent.traj_seq = 0
        agent.traj_writer = None
        agent.steps_curr_phase = 2
        agent.prompt_phase_messages = [{"role": "user", "content": "x", "phase_step": 2}]
        agent.backoff_config = SimpleNamespace(
            root=SimpleNamespace(rollback_on_terminating_exception_min_steps=1)
        )
        agent.add_message = lambda *args, **kwargs: None
        return agent

    def _build_root_backoff(self, evaluator: _FixedEvaluator) -> BackoffController:
        controller = BackoffController(
            name="root",
            evaluator=evaluator,
            check_interval_steps=5,
            window_steps=15,
            rollback_on_terminating_exception_min_steps=1,
        )
        for step in range(0, 3):
            controller.record_checkpoint(
                BackoffCheckpoint(
                    step=step,
                    snapshot=GitSnapshot(tree=f"{step:040x}"),
                    message_count=1,
                )
            )
        return controller

    def test_te_keep_is_forced_to_minimum_rollback(self) -> None:
        agent = self._build_agent_stub()
        evaluator = _FixedEvaluator(
            BackoffDecision(decision="keep", rollback_to_step=None, reason="keep", raw_output="raw")
        )
        agent.root_backoff = self._build_root_backoff(evaluator)

        applied: list[int] = []
        agent._apply_root_rollback = lambda *, target_step: applied.append(target_step)  # type: ignore[method-assign]
        injected: list[dict[str, str]] = []

        def _capture_add_message(role, content, message_kind="message", **kwargs):
            _ = kwargs
            injected.append({"role": role, "content": content, "message_kind": message_kind})

        agent.add_message = _capture_add_message

        ok = agent._handle_root_terminating_exception_backoff(exception_message="TerminatingException: boom")

        self.assertTrue(ok)
        self.assertEqual(applied, [1])
        self.assertTrue(injected)
        self.assertEqual(injected[-1]["role"], "user")
        self.assertEqual(injected[-1]["message_kind"], "backoff_advice")
        self.assertIn("Do NOT:", injected[-1]["content"])
        self.assertIn("Recommended:", injected[-1]["content"])
        self.assertIn("Mandatory next-step constraint:", injected[-1]["content"])
        self.assertTrue(agent.traj_messages)
        self.assertEqual(agent.traj_messages[-1]["message_kind"], "backoff_llm_output")
        self.assertIn("<backoff_llm_output", agent.traj_messages[-1]["content"])

    def test_te_disabled_check_skips_evaluator_and_keeps_forced_rollback(self) -> None:
        agent = self._build_agent_stub()
        agent.enable_terminating_exception_backoff_check = False
        agent.root_backoff = self._build_root_backoff(_ExplodingEvaluator())

        applied: list[int] = []
        agent._apply_root_rollback = lambda *, target_step: applied.append(target_step)  # type: ignore[method-assign]
        injected: list[dict[str, str]] = []

        def _capture_add_message(role, content, message_kind="message", **kwargs):
            _ = kwargs
            injected.append({"role": role, "content": content, "message_kind": message_kind})

        agent.add_message = _capture_add_message

        ok = agent._handle_root_terminating_exception_backoff(exception_message="TerminatingException: boom")

        self.assertTrue(ok)
        self.assertEqual(applied, [1])
        self.assertTrue(injected)
        self.assertEqual(injected[-1]["message_kind"], "backoff_advice")
        self.assertIn("Do NOT:", injected[-1]["content"])
        self.assertIn("Recommended:", injected[-1]["content"])
        self.assertTrue(agent.traj_messages)
        self.assertEqual(agent.traj_messages[-1]["message_kind"], "backoff_llm_output")
        self.assertIn("synthetic keep decision", agent.traj_messages[-1]["content"])

    def test_te_rollback_failure_raises_terminating_exception(self) -> None:
        agent = self._build_agent_stub()
        evaluator = _FixedEvaluator(
            BackoffDecision(decision="keep", rollback_to_step=None, reason="keep", raw_output="raw")
        )
        agent.root_backoff = self._build_root_backoff(evaluator)

        def _raise(*, target_step: int) -> None:
            _ = target_step
            raise TerminatingException("rollback failed")

        agent._apply_root_rollback = _raise  # type: ignore[method-assign]

        with self.assertRaises(TerminatingException):
            agent._handle_root_terminating_exception_backoff(
                exception_message="TerminatingException: boom"
            )

    def test_te_git_snapshot_rollback_failure_is_wrapped_and_logged(self) -> None:
        agent = self._build_agent_stub()
        evaluator = _FixedEvaluator(
            BackoffDecision(decision="keep", rollback_to_step=None, reason="keep", raw_output="raw")
        )
        agent.root_backoff = self._build_root_backoff(evaluator)

        def _raise_snapshot_error(*, target_step: int) -> None:
            _ = target_step
            raise GitSnapshotError("reverse_apply_patch failed (rc=1).")

        agent._apply_root_rollback = _raise_snapshot_error  # type: ignore[method-assign]

        with self.assertRaises(TerminatingException) as ctx:
            agent._handle_root_terminating_exception_backoff(
                exception_message="TerminatingException: boom"
            )

        text = str(ctx.exception)
        self.assertIn("root rollback application failed", text)
        self.assertIn("GitSnapshotError", text)
        self.assertTrue(agent.traj_messages)
        self.assertEqual(agent.traj_messages[-1]["message_kind"], "backoff_llm_output")
        self.assertIn("status=\"failure\"", agent.traj_messages[-1]["content"])


if __name__ == "__main__":
    unittest.main()
