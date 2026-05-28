from __future__ import annotations

import sys
import types
import unittest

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
    if not hasattr(default_mod, "DefaultAgent"):
        class _DefaultAgent:
            pass
        default_mod.DefaultAgent = _DefaultAgent  # type: ignore[attr-defined]

if "minisweagent.models" not in sys.modules:
    models_mod = types.ModuleType("minisweagent.models")
    models_mod.get_model = lambda config=None: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.models"] = models_mod
else:
    models_mod = sys.modules["minisweagent.models"]
    if not hasattr(models_mod, "get_model"):
        models_mod.get_model = lambda config=None: None  # type: ignore[attr-defined]

if "minisweagent.models.litellm_model" not in sys.modules:
    litellm_mod = types.ModuleType("minisweagent.models.litellm_model")

    class _LitellmModel:
        def __init__(self, *args, **kwargs) -> None:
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
else:
    swebench_mod = sys.modules["minisweagent.run.extra.swebench"]
    if not hasattr(swebench_mod, "get_sb_environment"):
        swebench_mod.get_sb_environment = lambda *_args, **_kwargs: object()  # type: ignore[attr-defined]

if "minisweagent.run.utils" not in sys.modules:
    run_utils_mod = types.ModuleType("minisweagent.run.utils")
    run_utils_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils"] = run_utils_mod

if "minisweagent.run.utils.save" not in sys.modules:
    save_mod = types.ModuleType("minisweagent.run.utils.save")
    save_mod.save_traj = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils.save"] = save_mod

import main


class _DummyWriter:
    instances: list["_DummyWriter"] = []

    def __init__(self, *_args, **_kwargs) -> None:
        self.flush_calls: list[dict[str, str | None]] = []
        _DummyWriter.instances.append(self)

    def flush(self, _agent, *, exit_status=None, result=None, extra_info=None) -> None:
        _ = extra_info
        self.flush_calls.append({"exit_status": exit_status, "result": result})


class _DummyModel:
    def __init__(self, *args, **kwargs) -> None:
        _ = args
        _ = kwargs


class _DummyAgent:
    def __init__(self, *_args, traj_writer=None, **_kwargs) -> None:
        self.traj_writer = traj_writer

    def run(self, _task):
        raise RuntimeError("boom")


class MainTrajectoryFlushOnExceptionTests(unittest.TestCase):
    def test_run_swebench_single_flushes_final_status_on_exception(self) -> None:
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
        _DummyWriter.instances.clear()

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
            main.build_litellm_model_from_active_config = lambda *_args, **_kwargs: _DummyModel()  # type: ignore[assignment]
            main.FormatJudge = lambda model: object()  # type: ignore[assignment]
            main.load_backoff_config = lambda *_args, **_kwargs: object()  # type: ignore[assignment]
            main.MyAgent = _DummyAgent  # type: ignore[assignment]
            main.TrajectoryWriter = _DummyWriter  # type: ignore[assignment]
            main.meta_agent_config = {
                "model_lb": {"keys": ["k"]},
                "agent": {"step_limit": 250, "cost_limit": 3.0},
                "model": {"model_name": "x", "model_kwargs": {"temperature": 0.0}},
            }

            with self.assertRaises(RuntimeError):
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

        self.assertTrue(_DummyWriter.instances)
        writer = _DummyWriter.instances[-1]
        self.assertTrue(writer.flush_calls)
        last = writer.flush_calls[-1]
        self.assertEqual(last["exit_status"], "RuntimeError")
        self.assertIsInstance(last["result"], str)
        self.assertIn("RuntimeError: boom", last["result"])


if __name__ == "__main__":
    unittest.main()
