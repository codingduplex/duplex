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

from agent import FormatError, MyAgent, RootControlState


class _DummyPhase:
    def __init__(self):
        self.config = SimpleNamespace(format_error_template="YAML_HINT")

    @staticmethod
    def name() -> str:
        return "SingleStageMerged"


class _DummyEnv:
    @staticmethod
    def execute(_command: str):
        return {"returncode": 0, "output": "ok"}


def _build_agent_stub() -> MyAgent:
    agent = MyAgent.__new__(MyAgent)
    agent.mode = "no_multi_stages"
    agent.phases = [_DummyPhase()]
    agent.curr_phase_idx = 0
    agent.control_state = RootControlState.IDLE
    agent.modify_session = None
    agent.format_judge = None
    agent.allow_empty_submission = True
    agent.steps = 1
    agent.steps_curr_phase = 1
    agent.env = _DummyEnv()
    return agent


class NoMultiStageRuntimeTests(unittest.TestCase):
    def test_parse_rejects_submit_stage_in_single_stage_mode(self) -> None:
        agent = _build_agent_stub()
        response = {"content": "THOUGHT: done\n<submit_stage>\nx\n</submit_stage>"}
        with self.assertRaises(FormatError):
            agent.parse_action(response)

    def test_parse_accepts_submit_in_single_stage_mode(self) -> None:
        agent = _build_agent_stub()
        response = {"content": "THOUGHT: done\n<submit>\nfinal\n</submit>"}
        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "submit")

    def test_parse_accepts_spawn_child_agent(self) -> None:
        agent = _build_agent_stub()
        response = {
            "content": (
                "THOUGHT: delegate\n"
                "<spawn_child_agent>\n"
                "agent_type: modify\n"
                "task: |\n"
                "  do edit\n"
                "</spawn_child_agent>"
            )
        }
        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "modify")

    def test_state_update_report_is_still_available(self) -> None:
        agent = _build_agent_stub()
        out = agent.execute_action(
            {"action_type": "state_update_report", "report": "## Project Progress\nok"}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertEqual(out["_observation_kind"], "state_update_report")


if __name__ == "__main__":
    unittest.main()
