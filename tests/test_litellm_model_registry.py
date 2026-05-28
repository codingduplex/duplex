from __future__ import annotations

import json
import unittest
from pathlib import Path


class LiteLLMModelRegistryTests(unittest.TestCase):
    def test_registry_contains_deepseek_v32_pricing(self) -> None:
        registry_path = Path(__file__).resolve().parents[1] / "configs" / "litellm_model_registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

        self.assertIn("dashscope/deepseek-v3.2", registry)
        cfg = registry["dashscope/deepseek-v3.2"]
        self.assertEqual(cfg.get("litellm_provider"), "dashscope")
        self.assertEqual(cfg.get("max_input_tokens"), 98304)
        self.assertEqual(cfg.get("max_output_tokens"), 65536)
        self.assertAlmostEqual(float(cfg.get("input_cost_per_token")), 2.0 / 1_000_000)
        self.assertAlmostEqual(float(cfg.get("output_cost_per_token")), 3.0 / 1_000_000)

    def test_registry_contains_qwen35_flash_pricing(self) -> None:
        registry_path = Path(__file__).resolve().parents[1] / "configs" / "litellm_model_registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

        self.assertIn("dashscope/qwen3.5-flash", registry)
        cfg = registry["dashscope/qwen3.5-flash"]
        self.assertEqual(cfg.get("litellm_provider"), "dashscope")
        self.assertEqual(cfg.get("max_input_tokens"), 983616)
        self.assertEqual(cfg.get("max_output_tokens"), 65536)
        self.assertAlmostEqual(float(cfg.get("input_cost_per_token")), 0.10 / 1_000_000)
        self.assertAlmostEqual(float(cfg.get("output_cost_per_token")), 0.40 / 1_000_000)

    def test_registry_contains_qwen3_coder_next_tiered_pricing(self) -> None:
        registry_path = Path(__file__).resolve().parents[1] / "configs" / "litellm_model_registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

        self.assertIn("dashscope/qwen3-coder-next", registry)
        next_cfg = registry["dashscope/qwen3-coder-next"]

        self.assertEqual(next_cfg.get("max_input_tokens"), 204800)
        self.assertEqual(next_cfg.get("max_output_tokens"), 65536)
        tiers = next_cfg.get("tiered_pricing")
        self.assertIsInstance(tiers, list)
        self.assertEqual(len(tiers), 3)

        self.assertAlmostEqual(float(tiers[0]["input_cost_per_token"]), 0.3 / 1_000_000)
        self.assertAlmostEqual(float(tiers[0]["output_cost_per_token"]), 1.5 / 1_000_000)
        self.assertEqual(tiers[0]["range"], [0, 32000.0])

        self.assertAlmostEqual(float(tiers[1]["input_cost_per_token"]), 0.5 / 1_000_000)
        self.assertAlmostEqual(float(tiers[1]["output_cost_per_token"]), 2.5 / 1_000_000)
        self.assertEqual(tiers[1]["range"], [32000.0, 128000.0])

        self.assertAlmostEqual(float(tiers[2]["input_cost_per_token"]), 0.8 / 1_000_000)
        self.assertAlmostEqual(float(tiers[2]["output_cost_per_token"]), 4.0 / 1_000_000)
        self.assertEqual(tiers[2]["range"], [128000.0, 256000.0])

    def test_registry_contains_glm5_tiered_pricing(self) -> None:
        registry_path = Path(__file__).resolve().parents[1] / "configs" / "litellm_model_registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

        self.assertIn("dashscope/glm-5", registry)
        cfg = registry["dashscope/glm-5"]
        self.assertEqual(cfg.get("litellm_provider"), "dashscope")
        self.assertEqual(cfg.get("max_input_tokens"), 202752)
        self.assertEqual(cfg.get("max_output_tokens"), 16384)
        tiers = cfg.get("tiered_pricing")
        self.assertIsInstance(tiers, list)
        self.assertEqual(len(tiers), 2)

        self.assertAlmostEqual(float(tiers[0]["input_cost_per_token"]), 4.0 / 7.0 / 1_000_000)
        self.assertAlmostEqual(float(tiers[0]["output_cost_per_token"]), 18.0 / 7.0 / 1_000_000)
        self.assertEqual(tiers[0]["range"], [0, 32000.0])

        self.assertAlmostEqual(float(tiers[1]["input_cost_per_token"]), 6.0 / 7.0 / 1_000_000)
        self.assertAlmostEqual(float(tiers[1]["output_cost_per_token"]), 22.0 / 7.0 / 1_000_000)
        self.assertEqual(tiers[1]["range"], [32000.0, 202752.0])

    def test_registry_contains_minimax_m25_pricing(self) -> None:
        registry_path = Path(__file__).resolve().parents[1] / "configs" / "litellm_model_registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

        self.assertIn("dashscope/MiniMax-M2.5", registry)
        cfg = registry["dashscope/MiniMax-M2.5"]
        self.assertEqual(cfg.get("litellm_provider"), "dashscope")
        self.assertEqual(cfg.get("max_input_tokens"), 196601)
        self.assertEqual(cfg.get("max_output_tokens"), 32768)
        self.assertAlmostEqual(float(cfg.get("input_cost_per_token")), 2.1 / 7.0 / 1_000_000)
        self.assertAlmostEqual(float(cfg.get("output_cost_per_token")), 8.4 / 7.0 / 1_000_000)

    def test_registry_contains_openrouter_gemini_31_flash_lite_preview(self) -> None:
        registry_path = Path(__file__).resolve().parents[1] / "configs" / "litellm_model_registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

        self.assertIn("openrouter/google/gemini-3.1-flash-lite-preview", registry)
        cfg = registry["openrouter/google/gemini-3.1-flash-lite-preview"]
        self.assertEqual(cfg.get("litellm_provider"), "vertex_ai-language-models")
        self.assertEqual(cfg.get("max_input_tokens"), 1048576)
        self.assertEqual(cfg.get("max_output_tokens"), 65536)
        self.assertEqual(cfg.get("supports_prompt_caching"), True)
        self.assertEqual(cfg.get("supports_reasoning"), True)
        self.assertAlmostEqual(float(cfg.get("input_cost_per_token")), 2.5e-07)
        self.assertAlmostEqual(float(cfg.get("output_cost_per_token")), 1.5e-06)

    def test_registry_contains_openrouter_stepfun_step_35_flash_free(self) -> None:
        registry_path = Path(__file__).resolve().parents[1] / "configs" / "litellm_model_registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

        self.assertIn("openrouter/stepfun/step-3.5-flash:free", registry)
        cfg = registry["openrouter/stepfun/step-3.5-flash:free"]
        self.assertEqual(cfg.get("litellm_provider"), "openrouter")
        self.assertEqual(cfg.get("max_input_tokens"), 256000)
        self.assertEqual(cfg.get("max_output_tokens"), 256000)
        self.assertAlmostEqual(float(cfg.get("input_cost_per_token")), 0.0)
        self.assertAlmostEqual(float(cfg.get("output_cost_per_token")), 0.0)


if __name__ == "__main__":
    unittest.main()
