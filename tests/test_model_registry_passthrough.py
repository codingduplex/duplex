from __future__ import annotations

import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path

if "docker" not in sys.modules:
    docker_stub = types.ModuleType("docker")
    docker_stub.from_env = lambda: None  # type: ignore[attr-defined]
    sys.modules["docker"] = docker_stub

if "datasets" not in sys.modules:
    datasets_mod = types.ModuleType("datasets")
    datasets_mod.load_dataset = lambda *args, **kwargs: {"train": []}  # type: ignore[attr-defined]
    sys.modules["datasets"] = datasets_mod

if "minisweagent" not in sys.modules:
    minisweagent_mod = types.ModuleType("minisweagent")
    minisweagent_mod.__path__ = []  # type: ignore[attr-defined]

    class _Environment:
        pass

    minisweagent_mod.Environment = _Environment  # type: ignore[attr-defined]
    sys.modules["minisweagent"] = minisweagent_mod

if "minisweagent.agents" not in sys.modules:
    agents_mod = types.ModuleType("minisweagent.agents")
    sys.modules["minisweagent.agents"] = agents_mod

if "minisweagent.agents.default" not in sys.modules:
    default_mod = types.ModuleType("minisweagent.agents.default")

    class _DefaultAgent:
        pass

    class _AgentConfig:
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
    default_mod.AgentConfig = _AgentConfig  # type: ignore[attr-defined]
    default_mod.LimitsExceeded = _LimitsExceeded  # type: ignore[attr-defined]
    default_mod.FormatError = _FormatError  # type: ignore[attr-defined]
    default_mod.ExecutionTimeoutError = _ExecutionTimeoutError  # type: ignore[attr-defined]
    default_mod.NonTerminatingException = _NonTerminatingException  # type: ignore[attr-defined]
    default_mod.TerminatingException = _TerminatingException  # type: ignore[attr-defined]
    default_mod.Submitted = _Submitted  # type: ignore[attr-defined]
    sys.modules["minisweagent.agents.default"] = default_mod
else:
    default_mod = sys.modules["minisweagent.agents.default"]
    if not hasattr(default_mod, "AgentConfig"):
        class _AgentConfig:
            pass
        default_mod.AgentConfig = _AgentConfig  # type: ignore[attr-defined]
    if not hasattr(default_mod, "LimitsExceeded"):
        class _LimitsExceeded(Exception):
            pass
        default_mod.LimitsExceeded = _LimitsExceeded  # type: ignore[attr-defined]
    if not hasattr(default_mod, "DefaultAgent"):
        class _DefaultAgent:
            pass
        default_mod.DefaultAgent = _DefaultAgent  # type: ignore[attr-defined]

if "minisweagent.models" not in sys.modules:
    models_mod = types.ModuleType("minisweagent.models")
    models_mod.get_model = lambda config=None: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.models"] = models_mod

if "minisweagent.models.litellm_model" not in sys.modules:
    litellm_mod = types.ModuleType("minisweagent.models.litellm_model")

    class _LitellmModel:
        def __init__(self, *args, **kwargs):
            _ = args
            _ = kwargs

        def query(self, _messages, **_kwargs):
            return {"content": "ok"}

    litellm_mod.LitellmModel = _LitellmModel  # type: ignore[attr-defined]
    sys.modules["minisweagent.models.litellm_model"] = litellm_mod

if "minisweagent.run" not in sys.modules:
    run_mod = types.ModuleType("minisweagent.run")
    run_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run"] = run_mod

if "minisweagent.run.extra" not in sys.modules:
    run_extra_mod = types.ModuleType("minisweagent.run.extra")
    run_extra_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.extra"] = run_extra_mod

if "minisweagent.run.extra.swebench" not in sys.modules:
    swebench_mod = types.ModuleType("minisweagent.run.extra.swebench")
    swebench_mod.get_sb_environment = lambda *_args, **_kwargs: object()  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.extra.swebench"] = swebench_mod

if "minisweagent.run.utils" not in sys.modules:
    run_utils_mod = types.ModuleType("minisweagent.run.utils")
    run_utils_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils"] = run_utils_mod

if "minisweagent.run.utils.save" not in sys.modules:
    save_mod = types.ModuleType("minisweagent.run.utils.save")
    save_mod.save_traj = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils.save"] = save_mod

import agent
import main
import model_runtime
from subagents import prompt_loader
from subagents.backoff_loader import load_backoff_config


class _DummyTrajectoryWriter:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def flush(self, *_args, **_kwargs) -> None:
        return None


class _DummyAgent:
    def __init__(self, *_args, traj_writer=None, **_kwargs):
        self.traj_writer = traj_writer

    @staticmethod
    def run(_task):
        return "Submitted", "patch"


class MainModelRegistryPassthroughTests(unittest.TestCase):
    def test_main_resolves_and_passes_registry_path(self) -> None:
        captured_registry: list[str | None] = []
        captured_kwargs: list[dict[str, object]] = []

        class _DummyBuiltModel:
            def query(self, _messages, **_kwargs):
                return {"content": "ok"}

        originals = {
            "load_dataset": main.load_dataset,
            "get_sb_environment": main.get_sb_environment,
            "build_litellm_model_from_active_config": main.build_litellm_model_from_active_config,
            "FormatJudge": main.FormatJudge,
            "load_backoff_config": main.load_backoff_config,
            "MyAgent": main.MyAgent,
            "TrajectoryWriter": main.TrajectoryWriter,
            "meta_agent_config": main.meta_agent_config,
        }

        def _fake_load_dataset(*_args, **_kwargs):
            return {
                "train": [
                    {
                        "instance_id": "case-1",
                        "problem_statement": "dummy-task",
                    }
                ]
            }

        try:
            main.load_dataset = _fake_load_dataset  # type: ignore[assignment]
            main.get_sb_environment = lambda *_args, **_kwargs: object()  # type: ignore[assignment]
            def _capture_model(meta_agent_config, api_key, **kwargs):
                resolved = model_runtime.resolve_active_model_config(meta_agent_config)
                captured_registry.append(resolved.litellm_model_registry)
                captured_kwargs.append({"api_key": api_key, **kwargs})
                return _DummyBuiltModel()

            main.build_litellm_model_from_active_config = _capture_model  # type: ignore[assignment]
            main.FormatJudge = lambda model: object()  # type: ignore[assignment]
            main.load_backoff_config = lambda *_args, **_kwargs: None  # type: ignore[assignment]
            main.MyAgent = _DummyAgent  # type: ignore[assignment]
            main.TrajectoryWriter = _DummyTrajectoryWriter  # type: ignore[assignment]
            main.meta_agent_config = {
                "model_lb": {"keys": ["k1"]},
                "agent": {"step_limit": 100, "cost_limit": 1.0},
                "model": {
                    "model_name": "dummy-model",
                    "litellm_model_registry": "configs/litellm_model_registry.json",
                    "model_kwargs": {
                        "api_base": "",
                        "max_output_tokens": 1024,
                        "temperature": 0.0,
                        "top_p": 0.8,
                        "top_k": 20,
                        "repetition_penalty": 1.05,
                    },
                },
            }

            main.run_swebench_single("case-1", "/tmp/dummy.parquet")
        finally:
            main.load_dataset = originals["load_dataset"]  # type: ignore[assignment]
            main.get_sb_environment = originals["get_sb_environment"]  # type: ignore[assignment]
            main.build_litellm_model_from_active_config = originals["build_litellm_model_from_active_config"]  # type: ignore[assignment]
            main.FormatJudge = originals["FormatJudge"]  # type: ignore[assignment]
            main.load_backoff_config = originals["load_backoff_config"]  # type: ignore[assignment]
            main.MyAgent = originals["MyAgent"]  # type: ignore[assignment]
            main.TrajectoryWriter = originals["TrajectoryWriter"]  # type: ignore[assignment]
            main.meta_agent_config = originals["meta_agent_config"]  # type: ignore[assignment]

        self.assertTrue(captured_registry)
        expected_registry = str((Path(main.__file__).resolve().parent / "configs" / "litellm_model_registry.json").resolve())
        self.assertEqual(captured_registry[0], expected_registry)
        self.assertEqual(captured_kwargs[0].get("api_key"), "k1")


class _DummyEnv:
    def execute(self, _command: str):
        return {"returncode": 0, "output": "ok"}


@dataclass
class _DummyPhaseConfig:
    pass


class _DummyPhase:
    CONFIG_PATH = None

    def __init__(self, *_args, **_kwargs):
        self.config = types.SimpleNamespace(timeout_template="")

    @staticmethod
    def name() -> str:
        return "DummyStage"


class AgentModelRegistryPassthroughTests(unittest.TestCase):
    def test_agent_passes_registry_to_phase_backoff_and_modify_models(self) -> None:
        captured_registry: list[str | None] = []
        captured_model_names: list[str] = []

        class _DummyBuiltModel:
            def query(self, _messages, **_kwargs):
                return {"content": "ok"}

        originals = {
            "get_model": agent.get_model,
            "build_litellm_model_from_active_config": agent.build_litellm_model_from_active_config,
        }

        try:
            agent.get_model = lambda config=None: object()  # type: ignore[assignment]
            def _capture_model(meta_agent_config, api_key, **kwargs):
                resolved = model_runtime.resolve_active_model_config(
                    meta_agent_config,
                    sampling_overrides=kwargs.get("sampling_overrides"),
                    model_name_override=kwargs.get("model_name_override"),
                    source=str(kwargs.get("source", "meta_agent_config['model']['model_kwargs']")),
                )
                _ = api_key
                captured_registry.append(resolved.litellm_model_registry)
                captured_model_names.append(resolved.model_name)
                return _DummyBuiltModel()

            agent.build_litellm_model_from_active_config = _capture_model  # type: ignore[assignment]

            global_config = {
                "model": {
                    "model_name": "dummy-model",
                    "litellm_model_registry": "configs/litellm_model_registry.json",
                    "model_kwargs": {
                        "api_base": "",
                        "max_output_tokens": 1024,
                        "temperature": 0.0,
                        "top_p": 0.8,
                        "top_k": 20,
                        "repetition_penalty": 1.05,
                    },
                },
                "agent": {
                    "mode": "standard",
                    "step_limit": 10,
                    "cost_limit": 1.0,
                },
            }
            backoff_cfg = load_backoff_config(
                Path(agent.__file__).resolve().parent / "configs" / "backoff.yaml"
            )

            my_agent = agent.MyAgent(
                case_id="case-1",
                global_config=global_config,
                model_api_key="k1",
                env=_DummyEnv(),
                phases=[(_DummyPhase, _DummyPhaseConfig)],
                backoff_config=backoff_cfg,
            )
            my_agent._build_modify_runner(agent_type="modify")
        finally:
            agent.get_model = originals["get_model"]  # type: ignore[assignment]
            agent.build_litellm_model_from_active_config = originals["build_litellm_model_from_active_config"]  # type: ignore[assignment]

        expected_registry = str((Path(agent.__file__).resolve().parent / "configs" / "litellm_model_registry.json").resolve())
        self.assertGreaterEqual(len(captured_registry), 3)
        self.assertTrue(all(v == expected_registry for v in captured_registry))
        self.assertIn("dummy-model", captured_model_names)

    def test_agent_build_modify_runner_uses_reasoning_prompt_variant_in_standard_mode(self) -> None:
        originals = {
            "build_litellm_model_from_active_config": agent.build_litellm_model_from_active_config,
        }

        class _DummyBuiltModel:
            def query(self, _messages, **_kwargs):
                return {"content": "ok"}

        try:
            agent.build_litellm_model_from_active_config = lambda *_args, **_kwargs: _DummyBuiltModel()  # type: ignore[assignment]

            my_agent = agent.MyAgent.__new__(agent.MyAgent)
            my_agent.env = _DummyEnv()
            my_agent.format_judge = None
            my_agent.exec_command = lambda command: (0, command.encode("utf-8"))
            my_agent._backoff_evaluator = None
            my_agent._assistant_excerpt_chars_on_query_error = 8192
            my_agent.backoff_config = None
            my_agent.enable_periodic_backoff_check = True
            my_agent.enable_terminating_exception_backoff_check = True
            my_agent.global_config = {
                "model": {
                    "model_name": "dummy-model",
                    "model_kwargs": {
                        "api_base": "https://example.invalid/v1",
                    },
                },
                "agent": {
                    "mode": "standard",
                    "use_reasoning_standard_prompts": True,
                },
            }
            my_agent.model_api_key = "k1"
            my_agent.mode = "standard"
            my_agent.use_reasoning_standard_prompts = True

            runner = my_agent._build_modify_runner(agent_type="modify")
        finally:
            agent.build_litellm_model_from_active_config = originals["build_litellm_model_from_active_config"]  # type: ignore[assignment]

        self.assertNotIn("THOUGHT:", runner.spec.system_template)
        self.assertNotIn("Include a THOUGHT", runner.spec.system_template)


class PromptLoaderVariantTests(unittest.TestCase):
    def test_load_modify_reasoning_prompt_variant(self) -> None:
        spec = prompt_loader.load_prompt_spec("modify", variant="reasoning")

        self.assertNotIn("THOUGHT:", spec.system_template)
        self.assertNotIn("Include a THOUGHT", spec.system_template)
        self.assertIn("reason privately", spec.instance_template)


if __name__ == "__main__":
    unittest.main()
