from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from model_sampling import (
    build_model_kwargs_with_sampling,
    extract_sampling_overrides,
    load_sampling_overrides_from_yaml,
    sampling_overrides_from_values,
)


class ModelSamplingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base_model_kwargs = {
            "api_base": "",
            "custom_model_max_tokens": 1000000,
            "max_input_tokens": 997952,
            "max_output_tokens": 65536,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "repetition_penalty": 1.05,
        }

    def test_extract_sampling_overrides_ignores_empty_values(self) -> None:
        raw = {
            "model": {
                "sampling": {
                    "temperature": None,
                    "top_p": "",
                    "top_k": "   ",
                    "repetition_penalty": None,
                }
            }
        }
        overrides = extract_sampling_overrides(raw, source="configs/stage1_repro.yaml")
        self.assertEqual(overrides, {})

    def test_build_model_kwargs_with_partial_override(self) -> None:
        raw = {
            "model": {
                "sampling": {
                    "temperature": 0.2,
                    "top_p": None,
                    "top_k": "",
                    "repetition_penalty": 1.1,
                }
            }
        }
        overrides = extract_sampling_overrides(raw, source="configs/stage2_fix.yaml")
        merged = build_model_kwargs_with_sampling(
            self.base_model_kwargs,
            overrides,
            source="meta_agent_config['model']['model_kwargs']",
        )

        self.assertEqual(merged["temperature"], 0.2)
        self.assertEqual(merged["repetition_penalty"], 1.1)
        self.assertEqual(merged["top_p"], 0.8)
        self.assertEqual(merged["top_k"], 20)

    def test_build_model_kwargs_allows_missing_sampling_defaults(self) -> None:
        base_without_sampling = {
            "api_base": "",
            "custom_model_max_tokens": 1000000,
            "max_input_tokens": 997952,
            "max_output_tokens": 65536,
        }
        merged = build_model_kwargs_with_sampling(
            base_without_sampling,
            {},
            source="meta_agent_config['model']['model_kwargs']",
        )
        self.assertNotIn("temperature", merged)
        self.assertNotIn("top_p", merged)
        self.assertNotIn("top_k", merged)
        self.assertNotIn("repetition_penalty", merged)

    def test_build_model_kwargs_keeps_only_override_when_base_missing(self) -> None:
        base_without_sampling = {
            "api_base": "",
            "custom_model_max_tokens": 1000000,
            "max_input_tokens": 997952,
            "max_output_tokens": 65536,
        }
        overrides = {"temperature": 0.3}
        merged = build_model_kwargs_with_sampling(
            base_without_sampling,
            overrides,
            source="meta_agent_config['model']['model_kwargs']",
        )
        self.assertEqual(merged["temperature"], 0.3)
        self.assertNotIn("top_p", merged)
        self.assertNotIn("top_k", merged)
        self.assertNotIn("repetition_penalty", merged)

    def test_extract_sampling_overrides_rejects_non_numeric_string(self) -> None:
        raw = {
            "model": {
                "sampling": {
                    "temperature": "warm",
                }
            }
        }
        with self.assertRaises(ValueError) as ctx:
            extract_sampling_overrides(raw, source="configs/stage3_cleanup.yaml")
        self.assertIn("configs/stage3_cleanup.yaml.model.sampling.temperature", str(ctx.exception))

    def test_build_model_kwargs_rejects_invalid_explicit_base_sampling_value(self) -> None:
        invalid_base = dict(self.base_model_kwargs)
        invalid_base["temperature"] = "warm"
        with self.assertRaises(ValueError) as ctx:
            build_model_kwargs_with_sampling(
                invalid_base,
                {},
                source="meta_agent_config['model']['model_kwargs']",
            )
        self.assertIn("meta_agent_config['model']['model_kwargs'].temperature", str(ctx.exception))

    def test_extract_sampling_overrides_rejects_fractional_top_k(self) -> None:
        raw = {
            "model": {
                "sampling": {
                    "top_k": 2.5,
                }
            }
        }
        with self.assertRaises(ValueError) as ctx:
            extract_sampling_overrides(raw, source="configs/modify.yaml")
        self.assertIn("configs/modify.yaml.model.sampling.top_k", str(ctx.exception))

    def test_sampling_overrides_from_values_parses_numeric_strings(self) -> None:
        overrides = sampling_overrides_from_values(
            temperature="0.33",
            top_p="0.9",
            top_k="42",
            repetition_penalty="1.2",
            source="configs/modify.yaml:model.sampling",
        )
        self.assertEqual(overrides["temperature"], 0.33)
        self.assertEqual(overrides["top_p"], 0.9)
        self.assertEqual(overrides["top_k"], 42)
        self.assertEqual(overrides["repetition_penalty"], 1.2)

    def test_load_sampling_overrides_from_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            yaml_path = Path(td) / "sampling.yaml"
            yaml_path.write_text(
                """
model:
  sampling:
    temperature: 0.15
    top_p:
    top_k: 15
    repetition_penalty: ""
""".strip()
                + "\n",
                encoding="utf-8",
            )
            overrides = load_sampling_overrides_from_yaml(
                yaml_path,
                source_label="tmp/sampling.yaml",
            )

        self.assertEqual(overrides, {"temperature": 0.15, "top_k": 15})

    def test_format_judge_yaml_uses_same_fallback_path(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "format_judge.yaml"
        overrides = load_sampling_overrides_from_yaml(
            cfg_path,
            source_label="configs/format_judge.yaml",
        )
        merged = build_model_kwargs_with_sampling(
            self.base_model_kwargs,
            overrides,
            source="meta_agent_config['format_judge']['model_kwargs']",
        )

        self.assertEqual(overrides, {})
        self.assertEqual(merged["temperature"], self.base_model_kwargs["temperature"])
        self.assertEqual(merged["top_p"], self.base_model_kwargs["top_p"])
        self.assertEqual(merged["top_k"], self.base_model_kwargs["top_k"])
        self.assertEqual(
            merged["repetition_penalty"],
            self.base_model_kwargs["repetition_penalty"],
        )

    def test_format_judge_partial_model_kwargs_uses_main_model_defaults(self) -> None:
        format_judge_model_kwargs = {
            "max_output_tokens": 1024,
            "temperature": 0.2,
        }
        combined_base = {**self.base_model_kwargs, **format_judge_model_kwargs}

        merged = build_model_kwargs_with_sampling(
            combined_base,
            {},
            source="meta_agent_config['format_judge']['model_kwargs']",
        )

        self.assertEqual(merged["temperature"], 0.2)
        self.assertEqual(merged["top_p"], self.base_model_kwargs["top_p"])
        self.assertEqual(merged["top_k"], self.base_model_kwargs["top_k"])
        self.assertEqual(
            merged["repetition_penalty"],
            self.base_model_kwargs["repetition_penalty"],
        )


if __name__ == "__main__":
    unittest.main()
