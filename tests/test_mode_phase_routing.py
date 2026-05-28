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

if "minisweagent.run" not in sys.modules:
    run_mod = types.ModuleType("minisweagent.run")
    run_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run"] = run_mod

if "minisweagent.run.extra" not in sys.modules:
    extra_mod = types.ModuleType("minisweagent.run.extra")
    extra_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.extra"] = extra_mod

if "minisweagent.run.extra.swebench" not in sys.modules:
    sb_mod = types.ModuleType("minisweagent.run.extra.swebench")
    sb_mod.get_sb_environment = lambda *args, **kwargs: object()  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.extra.swebench"] = sb_mod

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

if "minisweagent.agents" not in sys.modules:
    agents_mod = types.ModuleType("minisweagent.agents")
    default_mod = types.ModuleType("minisweagent.agents.default")

    class _DefaultAgent:
        pass

    class _AgentConfig:
        pass

    class _FormatError(Exception):
        pass

    class _ExecutionTimeoutError(Exception):
        pass

    class _LimitsExceeded(Exception):
        pass

    class _NonTerminatingException(Exception):
        pass

    class _TerminatingException(Exception):
        pass

    class _Submitted(_TerminatingException):
        pass

    default_mod.DefaultAgent = _DefaultAgent  # type: ignore[attr-defined]
    default_mod.AgentConfig = _AgentConfig  # type: ignore[attr-defined]
    default_mod.FormatError = _FormatError  # type: ignore[attr-defined]
    default_mod.ExecutionTimeoutError = _ExecutionTimeoutError  # type: ignore[attr-defined]
    default_mod.LimitsExceeded = _LimitsExceeded  # type: ignore[attr-defined]
    default_mod.NonTerminatingException = _NonTerminatingException  # type: ignore[attr-defined]
    default_mod.TerminatingException = _TerminatingException  # type: ignore[attr-defined]
    default_mod.Submitted = _Submitted  # type: ignore[attr-defined]
    sys.modules["minisweagent.agents"] = agents_mod
    sys.modules["minisweagent.agents.default"] = default_mod

default_mod = sys.modules.get("minisweagent.agents.default")
if default_mod is not None:
    if not hasattr(default_mod, "AgentConfig"):
        class _AgentConfig:
            pass
        default_mod.AgentConfig = _AgentConfig  # type: ignore[attr-defined]
    if not hasattr(default_mod, "LimitsExceeded"):
        class _LimitsExceeded(Exception):
            pass
        default_mod.LimitsExceeded = _LimitsExceeded  # type: ignore[attr-defined]
    if not hasattr(default_mod, "ExecutionTimeoutError"):
        class _ExecutionTimeoutError(Exception):
            pass
        default_mod.ExecutionTimeoutError = _ExecutionTimeoutError  # type: ignore[attr-defined]
    if not hasattr(default_mod, "FormatError"):
        class _FormatError(Exception):
            pass
        default_mod.FormatError = _FormatError  # type: ignore[attr-defined]
    if not hasattr(default_mod, "Submitted"):
        class _Submitted(Exception):
            pass
        default_mod.Submitted = _Submitted  # type: ignore[attr-defined]

if "minisweagent.run.utils" not in sys.modules:
    run_utils_mod = types.ModuleType("minisweagent.run.utils")
    run_utils_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils"] = run_utils_mod

if "minisweagent.run.utils.save" not in sys.modules:
    save_mod = types.ModuleType("minisweagent.run.utils.save")
    save_mod.save_traj = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils.save"] = save_mod

import main


class ModePhaseRoutingTests(unittest.TestCase):
    def test_standard_mode_uses_three_stage_pipeline(self) -> None:
        phases = main.build_phases_by_mode("standard")
        self.assertEqual([p[0].__name__ for p in phases], ["Stage1Repro", "Stage2Fix", "Stage3Cleanup"])

    def test_standard_mode_can_use_reasoning_prompt_variants(self) -> None:
        phases = main.build_phases_by_mode("standard", use_reasoning_standard_prompts=True)
        self.assertEqual(
            [p[0].__name__ for p in phases],
            ["Stage1ReproReasoning", "Stage2FixReasoning", "Stage3CleanupReasoning"],
        )

    def test_no_modify_mode_uses_three_no_modify_stages(self) -> None:
        phases = main.build_phases_by_mode("no_modify_agent")
        self.assertEqual(
            [p[0].__name__ for p in phases],
            ["Stage1ReproNoModify", "Stage2FixNoModify", "Stage3CleanupNoModify"],
        )

    def test_non_standard_modes_ignore_reasoning_prompt_flag(self) -> None:
        phases = main.build_phases_by_mode("no_modify_agent", use_reasoning_standard_prompts=True)
        self.assertEqual(
            [p[0].__name__ for p in phases],
            ["Stage1ReproNoModify", "Stage2FixNoModify", "Stage3CleanupNoModify"],
        )

    def test_no_multi_mode_uses_single_merged_stage(self) -> None:
        phases = main.build_phases_by_mode("no_multi_stages")
        self.assertEqual(len(phases), 1)
        self.assertEqual(phases[0][0].__name__, "SingleStageMerged")

    def test_invalid_mode_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            main.build_phases_by_mode("invalid")


if __name__ == "__main__":
    unittest.main()
