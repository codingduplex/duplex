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

from agent import MyAgent, RootControlState
from subagents.backoff_runtime import BackoffCheckpoint
from subagents.git_snapshot import GitSnapshot
from subagents.modify_runner import ModifyRunnerState


class _FakeRunner:
    def __init__(self) -> None:
        self.state = None
        self.log_sink = None

    def import_state(self, state, *, log_sink):
        self.state = state
        self.log_sink = log_sink


class RootBackoffChildAlignmentTests(unittest.TestCase):
    def _build_agent_stub(self) -> MyAgent:
        agent = MyAgent.__new__(MyAgent)
        agent.mode = "standard"
        agent.steps = 99
        agent.steps_curr_phase = 42
        agent.prompt_messages = [{"role": "system", "content": "x"}] * 10
        agent.prompt_phase_messages = [{"role": "system", "content": "x"}] * 10
        agent.phase_messages = agent.prompt_phase_messages
        agent.modify_session = object()
        agent.control_state = RootControlState.IDLE
        agent.log_child_agent_message = lambda **kwargs: None
        return agent

    def test_restore_checkpoint_with_child_session(self) -> None:
        agent = self._build_agent_stub()
        built: list[_FakeRunner] = []

        def _build_runner(*, agent_type: str):
            self.assertEqual(agent_type, "modify")
            r = _FakeRunner()
            built.append(r)
            return r

        agent._build_modify_runner = _build_runner  # type: ignore[attr-defined]

        runner_state = ModifyRunnerState(
            messages=[{"role": "system", "content": "s"}],
            backoff_messages=[{"role": "system", "content": "s", "step": 1}],
            step_count=3,
            started=True,
            depth=1,
            agent_id="modify-1",
            parent_agent_id="root",
            turn_index=2,
            turn_floor_step=4,
            checkpoints=[],
        )

        checkpoint = BackoffCheckpoint(
            step=5,
            snapshot=GitSnapshot(tree="a" * 40),
            message_count=4,
            metadata={
                "global_step": 7,
                "phase_step": 5,
                "control_state": RootControlState.WAITING_REVIEW.value,
                "modify_session_state": {
                    "agent_type": "modify",
                    "baseline_snapshot_tree": "b" * 40,
                    "attempts": 2,
                    "latest_report": "r",
                    "latest_patch": "p",
                    "runner_state": runner_state,
                },
            },
        )

        agent._restore_root_state_from_checkpoint(checkpoint)
        self.assertEqual(agent.steps, 7)
        self.assertEqual(agent.steps_curr_phase, 5)
        self.assertEqual(agent.control_state, RootControlState.WAITING_REVIEW)
        self.assertIsNotNone(agent.modify_session)
        self.assertEqual(len(built), 1)
        self.assertIs(built[0].state, runner_state)

    def test_restore_checkpoint_without_child_session_closes_session(self) -> None:
        agent = self._build_agent_stub()
        checkpoint = BackoffCheckpoint(
            step=3,
            snapshot=GitSnapshot(tree="c" * 40),
            message_count=2,
            metadata={
                "global_step": 3,
                "phase_step": 3,
                "control_state": RootControlState.WAITING_REVIEW.value,
                "modify_session_state": None,
            },
        )
        agent._restore_root_state_from_checkpoint(checkpoint)
        self.assertEqual(agent.steps, 3)
        self.assertEqual(agent.steps_curr_phase, 3)
        self.assertIsNone(agent.modify_session)
        self.assertEqual(agent.control_state, RootControlState.IDLE)


if __name__ == "__main__":
    unittest.main()
