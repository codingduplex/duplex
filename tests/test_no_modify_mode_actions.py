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

from agent import FormatError, MyAgent, RootControlState, StageSubmitted


class _CountingEnv:
    def __init__(self) -> None:
        self.commands: list[str] = []

    def execute(self, command: str):
        self.commands.append(command)
        return {"returncode": 0, "output": "ok"}


class _DummyPhase:
    def __init__(self, name: str):
        self._name = name
        self.config = SimpleNamespace(format_error_template="YAML_HINT", timeout_template="")

    def name(self) -> str:
        return self._name

    def render_template(self, template: str, **kwargs):
        _ = kwargs
        return template


def _build_agent_stub(*, curr_phase_idx: int) -> tuple[MyAgent, _CountingEnv]:
    env = _CountingEnv()
    agent = MyAgent.__new__(MyAgent)
    agent.mode = "no_modify_agent"
    agent.phases = [_DummyPhase("S1"), _DummyPhase("S2"), _DummyPhase("S3")]
    agent.curr_phase_idx = curr_phase_idx
    agent.control_state = RootControlState.IDLE
    agent.modify_session = None
    agent.format_judge = None
    agent.allow_empty_submission = True
    agent.steps = 1
    agent.steps_curr_phase = 1
    agent.env = env
    return agent, env


class NoModifyModeActionTests(unittest.TestCase):
    def test_parse_rejects_spawn_child_tag(self) -> None:
        agent, _ = _build_agent_stub(curr_phase_idx=0)
        response = {
            "content": "THOUGHT: edit\n<spawn_child_agent>\nagent_type: modify\ntask: |\n  x\n</spawn_child_agent>"
        }
        with self.assertRaises(FormatError):
            agent.parse_action(response)

    def test_parse_accepts_ask_previous_stage_after_stage1(self) -> None:
        agent, _ = _build_agent_stub(curr_phase_idx=1)
        response = {
            "content": "THOUGHT: ask stage1\n<ask_previous_stage>\nWhy did you choose this path?\n</ask_previous_stage>"
        }
        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "ask_previous_stage")
        self.assertIn("choose this path", action["query"])

    def test_parse_accepts_argue_previous_stage_after_stage1(self) -> None:
        agent, _ = _build_agent_stub(curr_phase_idx=2)
        response = {
            "content": "THOUGHT: argue stage2\n<argue_previous_stage>\nI think this is wrong.\n</argue_previous_stage>"
        }
        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "argue_previous_stage")
        self.assertIn("this is wrong", action["query"])

    def test_parse_rejects_ask_previous_stage_in_stage1(self) -> None:
        agent, _ = _build_agent_stub(curr_phase_idx=0)
        response = {
            "content": "THOUGHT: ask\n<ask_previous_stage>\nNeed clarification.\n</ask_previous_stage>"
        }
        with self.assertRaises(FormatError):
            agent.parse_action(response)

    def test_exec_bash_is_allowed(self) -> None:
        agent, env = _build_agent_stub(curr_phase_idx=0)
        out = agent.execute_action({"action_type": "bash", "action": "echo ok"})
        self.assertEqual(out["returncode"], 0)
        self.assertEqual(env.commands, ["echo ok"])

    def test_no_modify_mode_allows_sed_in_place(self) -> None:
        agent, env = _build_agent_stub(curr_phase_idx=1)
        command = "sed -i 's/a/b/g' /testbed/a.py"
        out = agent.execute_action({"action_type": "bash", "action": command})
        self.assertEqual(out["returncode"], 0)
        self.assertEqual(env.commands, [command])

    def test_stage1_submit_stage_is_allowed(self) -> None:
        agent, _ = _build_agent_stub(curr_phase_idx=0)
        with self.assertRaises(StageSubmitted):
            agent.execute_action({"action_type": "submit_stage", "payload": "handoff"})

    def test_stage3_submit_is_allowed(self) -> None:
        agent, _ = _build_agent_stub(curr_phase_idx=2)
        called = {"finalize": False}

        class _SubmitMarker(Exception):
            pass

        def _fake_finalize() -> None:
            called["finalize"] = True
            raise _SubmitMarker()

        agent._finalize_and_submit = _fake_finalize  # type: ignore[method-assign]
        with self.assertRaises(_SubmitMarker):
            agent.execute_action({"action_type": "submit", "submit": "done"})
        self.assertTrue(called["finalize"])


if __name__ == "__main__":
    unittest.main()
