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

from agent import MyAgent


class _DummyPhase:
    def __init__(self, name: str) -> None:
        self._name = name
        self.config = SimpleNamespace()

    def name(self) -> str:
        return self._name


def _build_agent_stub(*, stage_names: list[str], curr_phase_idx: int = 0) -> MyAgent:
    agent = MyAgent.__new__(MyAgent)
    agent.phases = [_DummyPhase(n) for n in stage_names]
    agent.curr_phase_idx = curr_phase_idx
    agent.mode = "standard"
    agent.steps = 7
    agent.steps_curr_phase = 3
    agent.traj_seq = 0
    agent.traj_messages = []
    agent.prompt_messages = []
    agent.prompt_phase_messages = []
    agent.traj_writer = None
    return agent


class AgentTrajectoryMetadataTests(unittest.TestCase):
    def test_root_message_uses_stage_name_and_excludes_legacy_fields(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1Repro", "Stage2Fix"], curr_phase_idx=1)

        agent.add_message("assistant", "hello")
        message = agent.traj_messages[-1]

        self.assertEqual(message["agent_name"], "Stage2Fix")
        self.assertEqual(message["agent_local_step"], 7)
        self.assertEqual(message["message_kind"], "message")
        self.assertEqual(message["step"], 7)

        for legacy_key in (
            "agent_depth",
            "agent_id",
            "parent_agent_id",
            "agent_type",
            "phase_step",
        ):
            self.assertNotIn(legacy_key, message)

    def test_child_message_uses_stage_dot_modify_name(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1Repro", "Stage2Fix"], curr_phase_idx=1)

        agent.log_child_agent_message(
            depth=1,
            agent_id="modify-1",
            parent_agent_id="root",
            agent_type="modify",
            role="assistant",
            content="# Task Report",
            agent_local_step=2,
            message_kind="report",
        )
        message = agent.traj_messages[-1]

        self.assertEqual(message["agent_name"], "Stage2Fix.modify")
        self.assertEqual(message["agent_local_step"], 2)
        self.assertEqual(message["message_kind"], "report")

    def test_child_message_preserves_extra_metadata(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1Repro", "Stage2Fix"], curr_phase_idx=1)

        agent.log_child_agent_message(
            depth=1,
            agent_id="modify-1",
            parent_agent_id="root",
            agent_type="modify",
            role="assistant",
            content="raw child response",
            agent_local_step=2,
            message_kind="message",
            extra={"response": {"usage": {"cost": 0.123}}},
        )
        message = agent.traj_messages[-1]

        self.assertEqual(message["extra"]["response"]["usage"]["cost"], 0.123)

    def test_stage_switch_changes_root_agent_name(self) -> None:
        agent = _build_agent_stub(
            stage_names=["Stage1Repro", "Stage2Fix", "Stage3Cleanup"],
            curr_phase_idx=0,
        )

        agent.add_message("assistant", "stage-1")
        self.assertEqual(agent.traj_messages[-1]["agent_name"], "Stage1Repro")

        agent.curr_phase_idx = 2
        agent.steps = 11
        agent.add_message("assistant", "stage-3")
        self.assertEqual(agent.traj_messages[-1]["agent_name"], "Stage3Cleanup")


if __name__ == "__main__":
    unittest.main()
