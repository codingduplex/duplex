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

from agent import MyAgent, RootControlState


class _CountingEnv:
    def __init__(self):
        self.commands: list[str] = []

    def execute(self, command: str):
        self.commands.append(command)
        return {"returncode": 0, "output": "ok"}


class _DummyPhase:
    def __init__(self):
        self.config = SimpleNamespace(timeout_template="")

    def render_template(self, template: str, **kwargs):
        _ = kwargs
        return template

    def name(self) -> str:
        return "Stage"


def _build_agent_stub(env: _CountingEnv) -> MyAgent:
    agent = MyAgent.__new__(MyAgent)
    agent.curr_phase_idx = 0
    agent.phases = [_DummyPhase()]
    agent.control_state = RootControlState.IDLE
    agent.modify_session = None
    agent.mode = "standard"
    agent.allow_empty_submission = True
    agent.env = env
    return agent


class RootWriteGuardTests(unittest.TestCase):
    def test_root_blocks_sed_in_place(self) -> None:
        env = _CountingEnv()
        agent = _build_agent_stub(env)

        out = agent.execute_action({"action_type": "bash", "action": "sed -i 's/a/b/g' /testbed/a.py"})

        self.assertEqual(out["returncode"], 1)
        self.assertEqual(out["_observation_kind"], "state_guard")
        self.assertIn("Root cannot modify files directly", out["output"])
        self.assertIn("Blocked command reason", out["output"])
        self.assertEqual(env.commands, [])

    def test_root_allows_heredoc_write_command(self) -> None:
        env = _CountingEnv()
        agent = _build_agent_stub(env)
        command = "cat > /testbed/generated_edit_script.py << 'EOF'\nprint('ok')\nEOF"

        out = agent.execute_action({"action_type": "bash", "action": command})

        self.assertEqual(out["returncode"], 0)
        self.assertEqual(out["output"], "ok")
        self.assertEqual(env.commands, [command])


if __name__ == "__main__":
    unittest.main()
