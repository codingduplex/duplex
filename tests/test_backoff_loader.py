from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from subagents.backoff_loader import load_backoff_config


class BackoffLoaderTests(unittest.TestCase):
    def test_empty_model_name_reuses_primary_model(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argue-backoff-loader-") as tmp:
            path = Path(tmp) / "backoff.yaml"
            path.write_text(
                textwrap.dedent(
                    """
                    model:
                      model_name:
                      max_retries: 3
                      assistant_excerpt_chars_on_query_error: 9000
                    prompt:
                      system_template: |
                        You are a strict backoff evaluator.
                      user_template: |
                        ## Log
                        {{ interaction_log }}
                        ## Steps
                        {{ candidate_steps }}
                    root:
                      enabled: true
                      check_interval_steps: 5
                      window_steps: 15
                      rollback_on_terminating_exception_min_steps: 1
                      rollback_failure_policy: terminate_immediately
                    modify:
                      enabled: true
                      check_interval_steps: 5
                      window_steps: 15
                      rollback_on_terminating_exception_min_steps: 1
                      rollback_failure_policy: terminate_immediately
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )

            cfg = load_backoff_config(path)
            self.assertEqual(cfg.model.model_name, "")
            self.assertEqual(cfg.model.assistant_excerpt_chars_on_query_error, 9000)
            self.assertIn("strict backoff evaluator", cfg.prompt.system_template)
            self.assertIn("interaction_log", cfg.prompt.user_template)

    def test_default_assistant_excerpt_limit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argue-backoff-loader-") as tmp:
            path = Path(tmp) / "backoff.yaml"
            path.write_text(
                textwrap.dedent(
                    """
                    model:
                      model_name:
                      max_retries: 3
                    prompt:
                      system_template: |
                        You are a strict backoff evaluator.
                      user_template: |
                        {{ interaction_log }}
                    root:
                      enabled: true
                      check_interval_steps: 5
                      window_steps: 15
                      rollback_on_terminating_exception_min_steps: 1
                      rollback_failure_policy: terminate_immediately
                    modify:
                      enabled: true
                      check_interval_steps: 5
                      window_steps: 15
                      rollback_on_terminating_exception_min_steps: 1
                      rollback_failure_policy: terminate_immediately
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )

            cfg = load_backoff_config(path)
            self.assertEqual(cfg.model.assistant_excerpt_chars_on_query_error, 8192)

    def test_invalid_assistant_excerpt_limit_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="argue-backoff-loader-") as tmp:
            path = Path(tmp) / "backoff.yaml"
            path.write_text(
                textwrap.dedent(
                    """
                    model:
                      model_name:
                      max_retries: 3
                      assistant_excerpt_chars_on_query_error: 0
                    prompt:
                      system_template: |
                        You are a strict backoff evaluator.
                      user_template: |
                        {{ interaction_log }}
                    root:
                      enabled: true
                      check_interval_steps: 5
                      window_steps: 15
                      rollback_on_terminating_exception_min_steps: 1
                      rollback_failure_policy: terminate_immediately
                    modify:
                      enabled: true
                      check_interval_steps: 5
                      window_steps: 15
                      rollback_on_terminating_exception_min_steps: 1
                      rollback_failure_policy: terminate_immediately
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError) as ctx:
                load_backoff_config(path)
            self.assertIn("assistant_excerpt_chars_on_query_error", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
