from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path


if "minisweagent" not in sys.modules:
    minisweagent_mod = types.ModuleType("minisweagent")
    minisweagent_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent"] = minisweagent_mod
else:
    minisweagent_mod = sys.modules["minisweagent"]

if not hasattr(minisweagent_mod, "Environment"):
    class _Environment:
        pass

    minisweagent_mod.Environment = _Environment  # type: ignore[attr-defined]

if "minisweagent.models" not in sys.modules:
    models_mod = types.ModuleType("minisweagent.models")
    sys.modules["minisweagent.models"] = models_mod
else:
    models_mod = sys.modules["minisweagent.models"]

if not hasattr(models_mod, "get_model"):
    models_mod.get_model = lambda config=None: object()  # type: ignore[attr-defined]

if "minisweagent.models.litellm_model" not in sys.modules:
    litellm_model_mod = types.ModuleType("minisweagent.models.litellm_model")

    class _StubLitellmModel:
        def __init__(self, *args, **kwargs):
            _ = args
            _ = kwargs

        def query(self, _messages, **_kwargs):
            return {"content": "ok"}

    litellm_model_mod.LitellmModel = _StubLitellmModel  # type: ignore[attr-defined]
    sys.modules["minisweagent.models.litellm_model"] = litellm_model_mod

if "litellm" not in sys.modules:
    litellm_mod = types.ModuleType("litellm")

    class _AuthenticationError(Exception):
        pass

    class _PermissionDeniedError(Exception):
        pass

    class _BadRequestError(Exception):
        pass

    class _UnsupportedParamsError(Exception):
        pass

    class _NotFoundError(Exception):
        pass

    litellm_mod.exceptions = types.SimpleNamespace(
        AuthenticationError=_AuthenticationError,
        PermissionDeniedError=_PermissionDeniedError,
        BadRequestError=_BadRequestError,
        UnsupportedParamsError=_UnsupportedParamsError,
        NotFoundError=_NotFoundError,
    )
    sys.modules["litellm"] = litellm_mod


import go
import model_runtime


class _CapturingModel:
    last_init: dict | None = None

    def __init__(self, **kwargs):
        type(self).last_init = dict(kwargs)

    def query(self, _messages, **_kwargs):
        return {"content": "ok"}


class _ProbeModel:
    def __init__(self):
        self.calls: list[tuple[list[dict[str, str]], dict]] = []

    def query(self, messages, **kwargs):
        self.calls.append((messages, dict(kwargs)))
        return {"content": "ok"}


class ModelRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._litellm_mod = sys.modules["litellm"]
        self._saved_get_model_info = getattr(self._litellm_mod, "get_model_info", None)
        self._saved_model_cost = getattr(self._litellm_mod, "model_cost", None)
        self._saved_model_cost_map = getattr(self._litellm_mod, "model_cost_map", None)
        for attr_name in ("get_model_info", "model_cost", "model_cost_map"):
            if hasattr(self._litellm_mod, attr_name):
                delattr(self._litellm_mod, attr_name)

    def tearDown(self) -> None:
        for attr_name in ("get_model_info", "model_cost", "model_cost_map"):
            if hasattr(self._litellm_mod, attr_name):
                delattr(self._litellm_mod, attr_name)
        if self._saved_get_model_info is not None:
            self._litellm_mod.get_model_info = self._saved_get_model_info
        if self._saved_model_cost is not None:
            self._litellm_mod.model_cost = self._saved_model_cost
        if self._saved_model_cost_map is not None:
            self._litellm_mod.model_cost_map = self._saved_model_cost_map

    def test_resolve_active_model_config_resolves_registry_and_merges_sampling(self) -> None:
        cfg = {
            "model": {
                "model_name": "dummy-model",
                "litellm_model_registry": "configs/litellm_model_registry.json",
                "model_kwargs": {
                    "api_base": "https://example.invalid/v1",
                    "max_output_tokens": 1024,
                    "temperature": 0.7,
                    "top_p": 0.8,
                },
            }
        }

        resolved = model_runtime.resolve_active_model_config(
            cfg,
            sampling_overrides={"temperature": 0.2},
        )

        expected_registry = str(
            (Path(model_runtime.__file__).resolve().parent / "configs" / "litellm_model_registry.json").resolve()
        )
        self.assertEqual(resolved.model_name, "dummy-model")
        self.assertEqual(resolved.litellm_model_registry, expected_registry)
        self.assertEqual(resolved.model_kwargs["temperature"], 0.2)
        self.assertEqual(resolved.model_kwargs["top_p"], 0.8)

    def test_build_litellm_model_from_active_config_passes_api_key_and_cost_tracking(self) -> None:
        cfg = {
            "model": {
                "model_name": "dummy-model",
                "model_kwargs": {"temperature": 0.7},
            }
        }

        model_runtime.build_litellm_model_from_active_config(
            cfg,
            "k1",
            cost_tracking="ignore_errors",
            model_class=_CapturingModel,
        )

        self.assertIsNotNone(_CapturingModel.last_init)
        self.assertEqual(_CapturingModel.last_init["model_name"], "dummy-model")
        self.assertEqual(_CapturingModel.last_init["model_kwargs"]["api_key"], "k1")
        self.assertEqual(_CapturingModel.last_init["cost_tracking"], "ignore_errors")

    def test_resolve_model_max_input_tokens_reads_registry_value(self) -> None:
        resolved = model_runtime.resolve_model_max_input_tokens(
            model_name="dashscope/deepseek-v3.2",
            litellm_model_registry="configs/litellm_model_registry.json",
            model_kwargs=None,
        )
        self.assertEqual(resolved, 98304)

    def test_resolve_model_max_input_tokens_returns_none_for_missing_model(self) -> None:
        resolved = model_runtime.resolve_model_max_input_tokens(
            model_name="missing/model",
            litellm_model_registry="configs/litellm_model_registry.json",
            model_kwargs=None,
        )
        self.assertIsNone(resolved)

    def test_resolve_model_max_input_tokens_reads_glm5_value(self) -> None:
        resolved = model_runtime.resolve_model_max_input_tokens(
            model_name="dashscope/glm-5",
            litellm_model_registry="configs/litellm_model_registry.json",
            model_kwargs=None,
        )
        self.assertEqual(resolved, 202752)

    def test_resolve_model_max_input_tokens_reads_minimax_m25_value(self) -> None:
        resolved = model_runtime.resolve_model_max_input_tokens(
            model_name="dashscope/MiniMax-M2.5",
            litellm_model_registry="configs/litellm_model_registry.json",
            model_kwargs=None,
        )
        self.assertEqual(resolved, 196601)

    def test_resolve_model_max_input_tokens_falls_back_to_litellm_builtin_metadata(self) -> None:
        self._litellm_mod.get_model_info = lambda model: {"max_input_tokens": 131072}

        resolved = model_runtime.resolve_model_max_input_tokens(
            model_name="openrouter/openai/gpt-oss-120b",
            litellm_model_registry=None,
            model_kwargs=None,
        )

        self.assertEqual(resolved, 131072)

    def test_resolve_model_max_input_tokens_prefers_registry_over_litellm_builtin_metadata(self) -> None:
        self._litellm_mod.get_model_info = lambda model: {"max_input_tokens": 1}

        resolved = model_runtime.resolve_model_max_input_tokens(
            model_name="dashscope/deepseek-v3.2",
            litellm_model_registry="configs/litellm_model_registry.json",
            model_kwargs={"max_input_tokens": 2},
        )

        self.assertEqual(resolved, 98304)

    def test_resolve_model_max_input_tokens_falls_back_to_model_kwargs(self) -> None:
        resolved = model_runtime.resolve_model_max_input_tokens(
            model_name="missing/model",
            litellm_model_registry=None,
            model_kwargs={"max_input_tokens": 128000},
        )
        self.assertEqual(resolved, 128000)

    def test_resolve_model_max_input_tokens_uses_custom_model_max_tokens_when_needed(self) -> None:
        resolved = model_runtime.resolve_model_max_input_tokens(
            model_name="missing/model",
            litellm_model_registry=None,
            model_kwargs={"custom_model_max_tokens": 200000},
        )
        self.assertEqual(resolved, 200000)


class GoKeyCheckTests(unittest.TestCase):
    def test_check_key_uses_runtime_builder_and_minimal_query(self) -> None:
        originals = {
            "build_litellm_model_from_active_config": go.build_litellm_model_from_active_config,
        }
        probe = _ProbeModel()

        try:
            def _build_model(meta_agent_config, api_key, **kwargs):
                _ = meta_agent_config
                self.assertEqual(api_key, "k1")
                self.assertEqual(kwargs["cost_tracking"], "ignore_errors")
                return probe

            go.build_litellm_model_from_active_config = _build_model  # type: ignore[assignment]

            ok, status, detail = go._check_key("k1")
        finally:
            go.build_litellm_model_from_active_config = originals["build_litellm_model_from_active_config"]  # type: ignore[assignment]

        self.assertTrue(ok)
        self.assertEqual(status, go.KEY_STATUS_VALID)
        self.assertEqual(detail, "ok")
        self.assertEqual(
            probe.calls,
            [([{"role": "user", "content": "Reply with OK"}], {"timeout": 20})],
        )

    def test_check_key_classifies_invalid_and_config_incompatible_errors(self) -> None:
        originals = {
            "build_litellm_model_from_active_config": go.build_litellm_model_from_active_config,
        }

        class _AuthProbe:
            def query(self, _messages, **_kwargs):
                raise go.litellm.exceptions.AuthenticationError("bad key")

        class _BadRequestProbe:
            def query(self, _messages, **_kwargs):
                raise go.litellm.exceptions.BadRequestError("bad config")

        try:
            go.build_litellm_model_from_active_config = lambda *_args, **_kwargs: _AuthProbe()  # type: ignore[assignment]
            ok, status, _detail = go._check_key("k1")
            self.assertFalse(ok)
            self.assertEqual(status, go.KEY_STATUS_INVALID)

            go.build_litellm_model_from_active_config = lambda *_args, **_kwargs: _BadRequestProbe()  # type: ignore[assignment]
            ok, status, _detail = go._check_key("k1")
            self.assertFalse(ok)
            self.assertEqual(status, go.KEY_STATUS_CONFIG_INCOMPATIBLE)
        finally:
            go.build_litellm_model_from_active_config = originals["build_litellm_model_from_active_config"]  # type: ignore[assignment]

    def test_collect_valid_keys_raises_specific_error_for_config_incompatible_model(self) -> None:
        originals = {
            "_keys_to_check": go._keys_to_check,
            "_check_key": go._check_key,
            "meta_agent_config": go.meta_agent_config,
        }

        try:
            go._keys_to_check = lambda: ["k1"]  # type: ignore[assignment]
            go._check_key = lambda _key: (False, go.KEY_STATUS_CONFIG_INCOMPATIBLE, "bad config")  # type: ignore[assignment]
            go.meta_agent_config = {
                "model": {
                    "model_name": "openrouter/openai/gpt-5-mini",
                    "model_kwargs": {"api_base": "https://openrouter.ai/api/v1"},
                }
            }

            with self.assertRaises(RuntimeError) as ctx:
                go._collect_valid_keys()
        finally:
            go._keys_to_check = originals["_keys_to_check"]  # type: ignore[assignment]
            go._check_key = originals["_check_key"]  # type: ignore[assignment]
            go.meta_agent_config = originals["meta_agent_config"]  # type: ignore[assignment]

        self.assertIn("config.py model block is incompatible", str(ctx.exception))
        self.assertIn("openrouter/openai/gpt-5-mini", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
