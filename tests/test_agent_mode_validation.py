from __future__ import annotations

import sys
import types
import unittest
from dataclasses import dataclass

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

if "minisweagent.models" not in sys.modules:
    models_mod = types.ModuleType("minisweagent.models")
    models_mod.get_model = lambda config=None: object()  # type: ignore[attr-defined]
    sys.modules["minisweagent.models"] = models_mod

if "minisweagent.models.litellm_model" not in sys.modules:
    litellm_mod = types.ModuleType("minisweagent.models.litellm_model")

    class _LitellmModel:
        def __init__(self, *args, **kwargs):
            _ = args
            _ = kwargs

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

from agent import MyAgent


class _DummyEnv:
    def execute(self, _command: str):
        return {"returncode": 0, "output": "ok"}


@dataclass
class _DummyPhaseConfig:
    pass


class _DummyPhase:
    CONFIG_PATH = None

    def __init__(self, *_args, **_kwargs):
        pass

    @staticmethod
    def name() -> str:
        return "Dummy"


class AgentModeValidationTests(unittest.TestCase):
    def _build_config(self, *, agent_block: dict) -> dict:
        return {
            "model": {
                "model_name": "dummy-model",
                "model_kwargs": {
                    "api_base": "",
                    "max_output_tokens": 1024,
                    "temperature": 0.0,
                },
            },
            "agent": agent_block,
        }

    def test_invalid_mode_raises_value_error(self) -> None:
        cfg = self._build_config(agent_block={"mode": "invalid", "step_limit": 10, "cost_limit": 1.0})
        with self.assertRaises(ValueError):
            MyAgent(
                case_id="case-1",
                global_config=cfg,
                model_api_key="k1",
                env=_DummyEnv(),
                phases=[(_DummyPhase, _DummyPhaseConfig)],
            )

    def test_legacy_enable_modify_agent_field_raises_value_error(self) -> None:
        cfg = self._build_config(
            agent_block={
                "mode": "standard",
                "enable_modify_agent": True,
                "step_limit": 10,
                "cost_limit": 1.0,
            }
        )
        with self.assertRaises(ValueError):
            MyAgent(
                case_id="case-1",
                global_config=cfg,
                model_api_key="k1",
                env=_DummyEnv(),
                phases=[(_DummyPhase, _DummyPhaseConfig)],
            )


if __name__ == "__main__":
    unittest.main()
