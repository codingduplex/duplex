from __future__ import annotations

import unittest

from subagents.backoff_runtime import (
    BackoffCheckpoint,
    BackoffController,
    BackoffDecision,
)
from subagents.git_snapshot import GitSnapshot


class _FixedEvaluator:
    def __init__(self, decision: BackoffDecision):
        self.decision = decision
        self.calls = []

    def evaluate(self, *, log_messages, candidate_steps):
        self.calls.append({"log_messages": list(log_messages), "candidate_steps": list(candidate_steps)})
        return self.decision


class RootBackoffControllerTests(unittest.TestCase):
    def _build_controller(self, evaluator) -> BackoffController:
        return BackoffController(
            name="root",
            evaluator=evaluator,
            check_interval_steps=5,
            window_steps=15,
            rollback_on_terminating_exception_min_steps=1,
        )

    def test_periodic_interval_every_five_steps(self) -> None:
        c = self._build_controller(evaluator=None)
        self.assertFalse(c.should_run_periodic(1))
        self.assertFalse(c.should_run_periodic(4))
        self.assertTrue(c.should_run_periodic(5))
        self.assertTrue(c.should_run_periodic(10))

    def test_windowed_messages_and_keep(self) -> None:
        evaluator = _FixedEvaluator(
            BackoffDecision(decision="keep", rollback_to_step=None, reason="ok", raw_output="raw")
        )
        c = self._build_controller(evaluator=evaluator)
        for i in range(0, 7):
            c.record_checkpoint(
                BackoffCheckpoint(step=i, snapshot=GitSnapshot(tree=f"{'a'*39}{i}"), message_count=0)
            )
        messages = [{"role": "user", "content": f"m{i}", "phase_step": i} for i in range(0, 30)]
        d = c.decide(
            messages=messages,
            current_step=20,
            step_field="phase_step",
            min_step=0,
            max_step=6,
            force_min_rollback_steps=0,
        )
        self.assertEqual(d.decision, "keep")
        self.assertEqual(evaluator.calls[0]["candidate_steps"], [0, 1, 2, 3, 4, 5, 6])
        # window=15 => step range [6..20]
        sliced_steps = [m["phase_step"] for m in evaluator.calls[0]["log_messages"]]
        self.assertEqual(min(sliced_steps), 6)
        self.assertEqual(max(sliced_steps), 20)

    def test_forced_min_rollback_adjusts_keep(self) -> None:
        evaluator = _FixedEvaluator(
            BackoffDecision(decision="keep", rollback_to_step=None, reason="keep", raw_output="raw")
        )
        c = self._build_controller(evaluator=evaluator)
        for i in range(0, 6):
            c.record_checkpoint(
                BackoffCheckpoint(step=i, snapshot=GitSnapshot(tree=f"{'b'*39}{i}"), message_count=0)
            )
        d = c.decide(
            messages=[{"role": "user", "content": "x", "phase_step": 5}],
            current_step=5,
            step_field="phase_step",
            min_step=0,
            max_step=4,
            force_min_rollback_steps=1,
        )
        self.assertEqual(d.decision, "rollback")
        self.assertEqual(d.rollback_to_step, 4)
        self.assertTrue(d.forced)
        self.assertTrue(d.advice_should_not.strip())
        self.assertTrue(d.advice_should_do.strip())

    def test_use_evaluator_false_returns_synthetic_keep(self) -> None:
        class _ExplodingEvaluator:
            def evaluate(self, *, log_messages, candidate_steps):
                _ = log_messages
                _ = candidate_steps
                raise AssertionError("evaluator should not be called when use_evaluator=False")

        c = self._build_controller(evaluator=_ExplodingEvaluator())
        for i in range(0, 3):
            c.record_checkpoint(
                BackoffCheckpoint(step=i, snapshot=GitSnapshot(tree=f"{'c'*39}{i}"), message_count=0)
            )
        d = c.decide(
            messages=[{"role": "user", "content": "x", "phase_step": 2}],
            current_step=2,
            step_field="phase_step",
            min_step=0,
            max_step=2,
            force_min_rollback_steps=0,
            use_evaluator=False,
            synthetic_keep_reason="disabled by config",
            synthetic_raw_output="<backoff_judgement>\ndecision: keep\n</backoff_judgement>",
        )
        self.assertEqual(d.decision, "keep")
        self.assertIsNone(d.rollback_to_step)
        self.assertEqual(d.reason, "disabled by config")
        self.assertIn("<backoff_judgement>", d.raw_output)

    def test_use_evaluator_false_still_applies_forced_min_rollback(self) -> None:
        class _ExplodingEvaluator:
            def evaluate(self, *, log_messages, candidate_steps):
                _ = log_messages
                _ = candidate_steps
                raise AssertionError("evaluator should not be called when use_evaluator=False")

        c = self._build_controller(evaluator=_ExplodingEvaluator())
        for i in range(0, 6):
            c.record_checkpoint(
                BackoffCheckpoint(step=i, snapshot=GitSnapshot(tree=f"{'d'*39}{i}"), message_count=0)
            )
        d = c.decide(
            messages=[{"role": "user", "content": "x", "phase_step": 5}],
            current_step=5,
            step_field="phase_step",
            min_step=0,
            max_step=4,
            force_min_rollback_steps=1,
            use_evaluator=False,
            synthetic_keep_reason="disabled by config",
        )
        self.assertEqual(d.decision, "rollback")
        self.assertEqual(d.rollback_to_step, 4)
        self.assertTrue(d.forced)


if __name__ == "__main__":
    unittest.main()
