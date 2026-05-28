from __future__ import annotations

import unittest

from subagents.backoff_runtime import BackoffEvaluator
from subagents.format_judge import FormatJudge
from subagents.global_budget import GlobalBudgetExceeded


class _BudgetErrorModel:
    def __init__(self):
        self.calls = 0

    def query(self, _messages):
        self.calls += 1
        raise GlobalBudgetExceeded("budget reached")


class GlobalBudgetPassthroughTests(unittest.TestCase):
    def test_format_judge_does_not_swallow_budget_exception(self) -> None:
        judge = FormatJudge(model=_BudgetErrorModel())
        with self.assertRaises(GlobalBudgetExceeded):
            judge.suggest(
                agent_kind="modify",
                bad_output="bad",
                deterministic_reason="parse error",
                base_hint="hint",
            )

    def test_backoff_evaluator_does_not_retry_budget_exception(self) -> None:
        model = _BudgetErrorModel()
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=3,
        )
        with self.assertRaises(GlobalBudgetExceeded):
            evaluator.evaluate(
                log_messages=[{"role": "assistant", "content": "x", "step": 1}],
                candidate_steps=[0, 1],
            )
        self.assertEqual(model.calls, 1)


if __name__ == "__main__":
    unittest.main()
